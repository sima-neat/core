#include "RunCore.h"
#include "GraphTransportLifecycle.h"
#include "RunInternal.h"

#include "ExecutionGraphPlan.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/BuildTiming.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorTransfer.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <mutex>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace simaai::neat::graph {
bool graph_debug_enabled();
bool graph_sched_debug_enabled();
void graph_debug_sample(const char* tag, const Sample& sample);
void graph_sched_record(NodeId node_id, const std::string& label, const Sample& sample);
std::size_t identity_map_capacity();
bool has_input_appsrc(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
bool has_output_appsink(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
bool has_internal_source(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
bool is_encoded_sample(const Sample& sample);
} // namespace simaai::neat::graph

namespace simaai::neat::runtime {
namespace {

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

std::string make_run_uuid() {
  std::array<unsigned char, 16> bytes{};
  std::random_device rd;
  for (unsigned char& b : bytes) {
    b = static_cast<unsigned char>(rd());
  }
  bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0FU) | 0x40U);
  bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3FU) | 0x80U);

  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (i == 4U || i == 6U || i == 8U || i == 10U) {
      oss << '-';
    }
    oss << std::setw(2) << static_cast<unsigned int>(bytes[i]);
  }
  return oss.str();
}

bool graph_debug_enabled_for_core() {
  return pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false);
}

bool graph_serial_pipeline_build_enabled_for_core() {
  return pipeline_internal::env_bool("SIMA_GRAPH_SERIAL_PIPELINE_BUILD", false);
}

std::mutex& graph_pipeline_build_mu_for_core() {
  static std::mutex mu;
  return mu;
}

const char* graph_backpressure_timeout_explanation() {
  return " This can happen because of graph backpressure: downstream stages, appsinks, or the "
         "application are not draining outputs as fast as inputs are pushed, so an internal "
         "edge/pipeline queue filled before the timeout. Drain outputs concurrently, reduce the "
         "push rate, increase RunOptions::queue_depth for ingress/internal queues, configure the "
         "terminal Output with OutputOptions::EveryFrame(...) for bounded lossless buffering, or "
         "remove/relax slow downstream stages.";
}

using SampleIdentity = PipelineSegmentRuntime::GraphTransport::SampleIdentity;

bool is_internal_stream_id(const std::string& id) {
  return !id.empty() && id.find("neatprocess") != std::string::npos;
}

SampleIdentity capture_sample_identity(const Sample& sample) {
  SampleIdentity id;
  id.frame_id = sample.frame_id;
  id.pts_ns = sample.pts_ns;
  id.dts_ns = sample.dts_ns;
  id.duration_ns = sample.duration_ns;
  id.input_seq = sample.input_seq;
  id.orig_input_seq = sample.orig_input_seq;
  id.stream_id = sample.stream_id;
  id.stream_label = sample.stream_label;
  id.port_name = sample.port_name;
  return id;
}

bool has_sample_identity(const SampleIdentity& id) {
  return id.frame_id >= 0 || id.pts_ns >= 0 || id.dts_ns >= 0 || id.duration_ns >= 0 ||
         id.input_seq >= 0 || id.orig_input_seq >= 0 || !id.stream_id.empty() ||
         !id.stream_label.empty() || !id.port_name.empty();
}

const char* identity_seq_key_name(IdentitySeqKey::Kind kind) {
  switch (kind) {
  case IdentitySeqKey::Kind::Input:
    return "input_seq";
  case IdentitySeqKey::Kind::Orig:
    return "orig_input_seq";
  }
  return "seq";
}

bool public_stream_id_for_identity_key(const std::string& stream_id) {
  return !stream_id.empty() && !is_internal_stream_id(stream_id);
}

std::size_t effective_identity_map_capacity(const PipelineSegmentRuntime& pipe) {
  const std::size_t base = simaai::neat::graph::identity_map_capacity();
  if (base == 0) {
    return 0;
  }
  const int per_input_edge =
      std::max(0, pipeline_internal::env_int("SIMA_GRAPH_IDENTITY_MAP_PER_INPUT_EDGE", 128));
  if (per_input_edge <= 0 || pipe.seg.input_edges.size() <= 1U) {
    return base;
  }
  const std::size_t fan_in_floor =
      pipe.seg.input_edges.size() * static_cast<std::size_t>(per_input_edge);
  return std::max(base, fan_in_floor);
}

void restore_sample_identity_if_needed(Sample& sample, const SampleIdentity& id,
                                       bool prefer_mapped) {
  if (id.frame_id >= 0) {
    sample.frame_id = id.frame_id;
  }
  if (id.pts_ns >= 0) {
    sample.pts_ns = id.pts_ns;
  }
  if (id.dts_ns >= 0) {
    sample.dts_ns = id.dts_ns;
  }
  if (id.duration_ns >= 0) {
    sample.duration_ns = id.duration_ns;
  }
  if (sample.orig_input_seq < 0 && id.orig_input_seq >= 0) {
    sample.orig_input_seq = id.orig_input_seq;
  }
  if (!id.stream_id.empty() &&
      (prefer_mapped || sample.stream_id.empty() || is_internal_stream_id(sample.stream_id))) {
    sample.stream_id = id.stream_id;
  }
  if (sample.stream_label.empty() && !id.stream_label.empty()) {
    sample.stream_label = id.stream_label;
  }
  if (sample.port_name.empty() && !id.port_name.empty()) {
    sample.port_name = id.port_name;
  }
}

struct MaterializedSegmentNodes {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;
  pipeline_internal::InputMemoryTarget input_allocation =
      pipeline_internal::InputMemoryTarget::Unspecified;
  bool injected_input = false;
  bool injected_output = false;
};

MaterializedSegmentNodes materialize_segment_nodes(const PipelineSegmentPlan& segment) {
  MaterializedSegmentNodes out;
  out.nodes = segment.nodes;
  out.input_allocation = segment.stream_options.input_memory_target;

  if (!segment.boundary.source_like && segment.input_edges.empty() &&
      simaai::neat::graph::has_internal_source(segment.nodes) &&
      !simaai::neat::graph::has_input_appsrc(segment.nodes)) {
    throw std::runtime_error(
        "RunCore::start_pipeline_segment: pipeline segment has internal source but is not "
        "source_like. Refusing to inject Input into a source pipeline.");
  }

  if (segment.boundary.needs_input && !segment.boundary.source_like &&
      !simaai::neat::graph::has_input_appsrc(segment.nodes)) {
    auto ingress = injected_boundary_ingress(segment);
    out.nodes.insert(out.nodes.begin(), simaai::neat::nodes::Input(std::move(ingress.options)));
    out.input_allocation = ingress.allocation;
    out.injected_input = true;
  }

  if (segment.boundary.needs_output && !simaai::neat::graph::has_output_appsink(segment.nodes)) {
    out.nodes.push_back(simaai::neat::nodes::Output());
    out.injected_output = true;
  }

  return out;
}

bool input_options_request_encoded_system_memory(const InputOptions& opt) {
  if (opt.payload_type != PayloadType::Encoded) {
    return false;
  }
  const bool system_memory = pipeline_internal::legacy_input_memory_target(opt) ==
                             pipeline_internal::InputMemoryTarget::SystemMemory;
  if (!system_memory) {
    return false;
  }
  /*
   * Non-blocking encoded inputs are preview/egress style graph boundaries.
   * They should not retain upstream GstSample holders because those holders may
   * still pin decoder/EV74-visible memory on a sibling branch.  Blocking encoded
   * inputs are the decode path and keep the holder optimization.
   */
  return !opt.block;
}

const InputOptions* first_input_options(const PipelineSegmentRuntime& pipe) {
  for (const auto& node : pipe.nodes) {
    const auto* input = dynamic_cast<const simaai::neat::Input*>(node.get());
    if (input) {
      return &input->options();
    }
  }
  return nullptr;
}

bool tensor_storage_is_cpu_backed(const Tensor& tensor) {
  if (!tensor.storage) {
    return false;
  }
  return tensor.storage->kind == StorageKind::CpuOwned ||
         tensor.storage->kind == StorageKind::CpuExternal;
}

void copy_encoded_pipeline_input_to_cpu_if_needed(const PipelineSegmentRuntime& pipe,
                                                  Sample& sample) {
  const InputOptions* input = first_input_options(pipe);
  if (!input || !input_options_request_encoded_system_memory(*input)) {
    return;
  }
  if (!simaai::neat::graph::is_encoded_sample(sample) || sample.tensors.empty()) {
    return;
  }

  Tensor& tensor = sample.tensors.front();
  if (tensor_storage_is_cpu_backed(tensor)) {
    return;
  }

  Tensor cpu = pipeline_internal::transfer_to_cpu(tensor);
  cpu.device = {DeviceType::CPU, 0};
  cpu.read_only = true;
  if (!cpu.semantic.encoded.has_value()) {
    cpu.semantic.encoded = tensor.semantic.encoded;
  }
  sample.tensors.front() = std::move(cpu);
  sample.owned = true;

  if (pipeline_internal::env_bool("SIMA_GRAPH_ENCODED_EGRESS_COPY_DEBUG", false)) {
    std::fprintf(stderr,
                 "[GRAPH] encoded_egress_cpu_copy seg=%zu stream_id=%s frame_id=%lld "
                 "input_seq=%lld bytes=%zu\n",
                 static_cast<std::size_t>(pipe.seg.id), sample.stream_id.c_str(),
                 static_cast<long long>(sample.frame_id), static_cast<long long>(sample.input_seq),
                 sample.tensors.front().storage ? sample.tensors.front().storage->size_bytes : 0U);
  }
}

PullError pull_error_from_neat_error(const NeatError& error) {
  PullError detail;
  detail.code = error.report().error_code.empty() ? std::string(error_codes::kInternalPluginFailure)
                                                  : error.report().error_code;
  detail.message = error.what();
  detail.report = error.report();
  return detail;
}

} // namespace

void initialize_run_identity(RunCore& core) {
  core.created_at = std::chrono::steady_clock::now();
  core.created_wall_at = std::chrono::system_clock::now();
  core.run_id = make_run_uuid();
}

std::shared_ptr<RunCore> RunCore::create_graph_compat() {
  auto core = std::make_shared<RunCore>();
  initialize_run_identity(*core);
  core->graph_execution_ = std::make_unique<ExecutionGraphRuntime>();
  return core;
}

ExecutionGraphRuntime& RunCore::graph_execution() {
  if (!graph_execution_) {
    throw std::runtime_error("RunCore::graph_execution: graph runtime is not initialized");
  }
  return *graph_execution_;
}

const ExecutionGraphRuntime& RunCore::graph_execution() const {
  if (!graph_execution_) {
    throw std::runtime_error("RunCore::graph_execution: graph runtime is not initialized");
  }
  return *graph_execution_;
}

bool RunCore::graph_stop_requested() const {
  return stop_requested.load(std::memory_order_relaxed);
}

void RunCore::graph_signal_stop() {
  const bool already_stopping = stop_requested.exchange(true, std::memory_order_relaxed);
  if (!already_stopping && graph_debug_enabled_for_core()) {
    std::fprintf(stderr, "[GRAPH] signal_stop\n");
  }

  if (!graph_execution_)
    return;

  for (auto& link : graph_execution_->realtime_links) {
    if (link) {
      link->close();
    }
  }
  for (auto& stage : graph_execution_->stages) {
    if (stage) {
      if (!already_stopping && stage->exec) {
        try {
          stage->exec->request_stop();
        } catch (const std::exception& e) {
          if (graph_debug_enabled_for_core()) {
            std::fprintf(stderr, "[GRAPH] stage_request_stop_error node=%zu err=%s\n",
                         static_cast<std::size_t>(stage->node_id), e.what());
          }
        }
      }
      stage->inbox.close();
    }
  }
  for (auto& sink : graph_execution_->sinks) {
    if (sink.second)
      sink.second->close();
  }
  for (auto& pipe : graph_execution_->pipelines) {
    if (!pipe)
      continue;
    if (pipe->transport.input_queue)
      pipe->transport.input_queue->close();
    notify_graph_transport_external_state(pipe->transport);
  }
}

void RunCore::graph_request_stop(const std::string& err) {
  PullError detail;
  pipeline_internal::error_util::set_pull_error(&detail, error_codes::kRuntimeElementFailed,
                                                err.empty() ? "A graph stage failed." : err);
  graph_request_stop(std::move(detail));
}

void RunCore::set_terminal_error(PullError detail) {
  std::lock_guard<std::mutex> lock(error_mu);
  const bool typed_upgrade =
      detail.report.has_value() &&
      (!terminal_error_detail.has_value() || !terminal_error_detail->report.has_value());
  if (error.empty() || typed_upgrade) {
    if (detail.code.empty()) {
      detail.code = error_codes::kRuntimeElementFailed;
    }
    detail.message = pipeline_internal::error_util::decorate_error(detail.code, detail.message);
    if (detail.report.has_value()) {
      if (detail.report->error_code.empty()) {
        detail.report->error_code = detail.code;
      }
      if (detail.report->repro_note.empty()) {
        detail.report->repro_note = detail.message;
      }
    }
    error = detail.message;
    terminal_error_detail = std::move(detail);
  }
}

void RunCore::set_terminal_error(const NeatError& err) {
  set_terminal_error(pull_error_from_neat_error(err));
}

void RunCore::graph_request_stop(PullError detail) {
  if (graph_debug_enabled_for_core()) {
    std::fprintf(stderr, "[GRAPH] request_stop err=%s\n",
                 detail.message.empty() ? "<empty>" : detail.message.c_str());
  }
  set_terminal_error(std::move(detail));
  graph_signal_stop();
}

void RunCore::graph_request_stop(const NeatError& err) {
  set_terminal_error(err);
  graph_signal_stop();
}

void RunCore::graph_request_stop_from_pipeline(const std::shared_ptr<RunCore>& pipeline_core,
                                               bool has_pull_worker) {
  // An appsrc flow failure can precede the terminal GStreamer bus message. Give the child
  // InputStream worker a bounded window to replace its reportless push placeholder with the
  // normalized, report-bearing bus error before stopping the parent graph.
  constexpr auto kErrorSettleTimeout = std::chrono::milliseconds(250);
  const std::optional<PullError> detail =
      pipeline_core ? pipeline_core->wait_for_report_bearing_error(kErrorSettleTimeout)
                    : std::nullopt;
  if (detail.has_value() && detail->report.has_value()) {
    // The pull worker forwards the child's queued output before reporting unexpected EOS.
    if (has_pull_worker && detail->code == error_codes::kUnexpectedEos)
      return;
    graph_request_stop(*detail);
    return;
  }
  graph_request_stop("GraphRun: pipeline push failed");
}

void RunCore::graph_target_producer_completed(const DownstreamTarget& target) {
  if (!graph_execution_) {
    return;
  }
  auto& execution = *graph_execution_;
  const auto decrement_to_zero = [](std::atomic<std::size_t>& remaining) {
    std::size_t expected = remaining.load(std::memory_order_acquire);
    while (expected != 0U &&
           !remaining.compare_exchange_weak(expected, expected - 1U, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
    }
    return expected == 1U;
  };

  switch (target.kind) {
  case DownstreamTarget::Kind::StageGroup: {
    if (target.index >= execution.stage_groups.size()) {
      return;
    }
    auto& group = execution.stage_groups[target.index];
    if (!decrement_to_zero(group.producers_remaining)) {
      return;
    }
    for (const std::size_t stage_index : group.instances) {
      if (stage_index < execution.stages.size() && execution.stages[stage_index]) {
        execution.stages[stage_index]->inbox.close();
      }
    }
    return;
  }
  case DownstreamTarget::Kind::PipelineInput: {
    if (target.index >= execution.pipelines.size() || !execution.pipelines[target.index]) {
      return;
    }
    auto& transport = execution.pipelines[target.index]->transport;
    if (decrement_to_zero(transport.producers_remaining) && transport.input_queue) {
      transport.input_queue->close();
    }
    return;
  }
  case DownstreamTarget::Kind::GraphSink: {
    const auto sink = execution.sinks.find(static_cast<simaai::neat::graph::NodeId>(target.index));
    if (sink != execution.sinks.end() && sink->second) {
      sink->second->producer_done();
    }
    return;
  }
  case DownstreamTarget::Kind::RealtimeLatestLink:
    if (target.index < execution.realtime_links.size() && execution.realtime_links[target.index]) {
      execution.realtime_links[target.index]->producer_done();
    }
    return;
  }
}

void RunCore::graph_producer_completed(simaai::neat::graph::NodeId producer_node) {
  if (!graph_execution_) {
    return;
  }
  auto& execution = *graph_execution_;
  bool has_downstream = false;
  for (const auto& [key, targets] : execution.adjacency) {
    (void)key;
    for (const auto& target : targets) {
      if (target.edge_index == invalid_edge_index() ||
          target.edge_index >= execution.plan.edges.size() ||
          execution.plan.edges[target.edge_index].from != producer_node) {
        continue;
      }
      has_downstream = true;
      graph_target_producer_completed(target);
    }
  }

  if (has_downstream) {
    return;
  }
  const auto sink = execution.sinks.find(producer_node);
  if (sink != execution.sinks.end() && sink->second) {
    sink->second->producer_done();
  }
}

void RunCore::graph_mark_downstream_close_provenance(simaai::neat::graph::NodeId producer_node,
                                                     const PullError* source_close_detail) {
  if (!graph_execution_) {
    return;
  }
  auto& execution = *graph_execution_;
  std::unordered_set<simaai::neat::graph::NodeId> visited_producers;
  std::unordered_set<simaai::neat::graph::NodeId> downstream_sinks;
  std::function<void(simaai::neat::graph::NodeId)> visit_producer;
  std::function<void(const DownstreamTarget&)> visit_target;

  visit_target = [&](const DownstreamTarget& target) {
    switch (target.kind) {
    case DownstreamTarget::Kind::GraphSink:
      downstream_sinks.insert(static_cast<simaai::neat::graph::NodeId>(target.index));
      return;
    case DownstreamTarget::Kind::StageGroup:
      if (target.index < execution.stage_groups.size()) {
        visit_producer(execution.stage_groups[target.index].node_id);
      }
      return;
    case DownstreamTarget::Kind::PipelineInput:
      if (target.index < execution.pipelines.size() && execution.pipelines[target.index] &&
          !execution.pipelines[target.index]->seg.node_ids.empty()) {
        visit_producer(execution.pipelines[target.index]->seg.node_ids.back());
      }
      return;
    case DownstreamTarget::Kind::RealtimeLatestLink:
      if (target.index < execution.realtime_links.size() &&
          execution.realtime_links[target.index]) {
        visit_target(execution.realtime_links[target.index]->downstream());
      }
      return;
    }
  };

  visit_producer = [&](simaai::neat::graph::NodeId producer) {
    if (!visited_producers.insert(producer).second) {
      return;
    }
    bool has_downstream = false;
    for (const auto& [key, targets] : execution.adjacency) {
      (void)key;
      for (const auto& target : targets) {
        if (target.edge_index == invalid_edge_index() ||
            target.edge_index >= execution.plan.edges.size() ||
            execution.plan.edges[target.edge_index].from != producer) {
          continue;
        }
        has_downstream = true;
        visit_target(target);
      }
    }
    if (!has_downstream && execution.sinks.find(producer) != execution.sinks.end()) {
      downstream_sinks.insert(producer);
    }
  };
  visit_producer(producer_node);

  std::lock_guard<std::mutex> lock(execution.close_provenance_mu);
  if (source_close_detail) {
    for (const auto sink : downstream_sinks) {
      execution.source_close_details_by_sink.try_emplace(sink, *source_close_detail);
    }
    return;
  }
  execution.application_closed_sinks.insert(downstream_sinks.begin(), downstream_sinks.end());
}

void RunCore::graph_encoded_output_completed(PipelineSegmentRuntime& pipe, std::size_t branch,
                                             const PullError* reason) {
  const auto& output = pipe.seg.fused_realtime_ingress->branches[branch].encoded_output;
  if (!output)
    return;
  // A branch can close ahead of its segment. Retire this producer once even
  // when a second camera also feeds the same output.
  {
    std::lock_guard lock(pipe.transport.mu);
    auto& closed = pipe.transport.closed_encoded_branches;
    if (std::find(closed.begin(), closed.end(), branch) != closed.end())
      return;
    closed.push_back(branch);
  }
  if (reason)
    graph_mark_downstream_close_provenance(output->sink_node, reason);
  const auto sink = graph_execution_->sinks.find(output->sink_node);
  if (sink != graph_execution_->sinks.end() && sink->second)
    sink->second->producer_done();
}

void RunCore::graph_pipeline_completed(std::size_t pipeline_index,
                                       std::optional<PullError> close_detail) {
  if (!graph_execution_ || pipeline_index >= graph_execution_->pipelines.size() ||
      !graph_execution_->pipelines[pipeline_index]) {
    return;
  }
  auto& pipe = *graph_execution_->pipelines[pipeline_index];
  if (pipe.transport.completion_started.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  if (close_detail.has_value()) {
    if (close_detail->code.empty()) {
      close_detail->code = error_codes::kSourceEnded;
    }
    if (close_detail->message.empty()) {
      close_detail->message = "Run::pull: input source reached end of stream";
    }
    close_detail->message =
        pipeline_internal::error_util::decorate_error(close_detail->code, close_detail->message);
    if (!pipe.seg.node_ids.empty()) {
      graph_mark_downstream_close_provenance(pipe.seg.node_ids.back(), &*close_detail);
    }
  }

  // Encoded Outputs fused into a source segment bypass the ordinary edge router, but the source
  // still owns their producer lifetime.
  if (pipe.seg.fused_realtime_ingress.has_value()) {
    for (std::size_t branch = 0; branch < pipe.seg.fused_realtime_ingress->branches.size();
         ++branch)
      graph_encoded_output_completed(pipe, branch, close_detail ? &*close_detail : nullptr);
  }

  if (!pipe.seg.node_ids.empty()) {
    graph_producer_completed(pipe.seg.node_ids.back());
  }
  // Forward downstream closure before publishing completion, but never call downstream code
  // with the waiter mutex held. The mutex also pairs publication with lazy-build waiters.
  publish_graph_transport_completion(pipe.transport);
}

void RunCore::graph_stage_worker_completed(std::size_t group_index) {
  if (!graph_execution_ || group_index >= graph_execution_->stage_groups.size()) {
    return;
  }
  auto& group = graph_execution_->stage_groups[group_index];
  std::size_t expected = group.workers_remaining.load(std::memory_order_acquire);
  while (expected != 0U &&
         !group.workers_remaining.compare_exchange_weak(
             expected, expected - 1U, std::memory_order_acq_rel, std::memory_order_acquire)) {
  }
  if (expected != 1U || group.completion_forwarded.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  graph_producer_completed(group.node_id);
}

void RunCore::graph_realtime_link_completed(std::size_t link_index) {
  if (!graph_execution_ || link_index >= graph_execution_->realtime_links.size() ||
      !graph_execution_->realtime_links[link_index]) {
    return;
  }
  graph_target_producer_completed(graph_execution_->realtime_links[link_index]->downstream());
}

bool RunCore::graph_begin_public_push() {
  if (!graph_execution_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(graph_execution_->public_ingress_mu);
  if (graph_execution_->public_ingress_closed) {
    return false;
  }
  ++graph_execution_->public_pushes_inflight;
  return true;
}

void RunCore::graph_end_public_push() {
  if (!graph_execution_) {
    return;
  }
  bool forward_completion = false;
  {
    std::lock_guard<std::mutex> lock(graph_execution_->public_ingress_mu);
    if (graph_execution_->public_pushes_inflight > 0U) {
      --graph_execution_->public_pushes_inflight;
    }
    if (graph_execution_->public_pushes_inflight == 0U) {
      graph_execution_->public_ingress_cv.notify_all();
      if (graph_execution_->public_ingress_closed &&
          !graph_execution_->public_ingress_completion_forwarded) {
        graph_execution_->public_ingress_completion_forwarded = true;
        forward_completion = true;
      }
    }
  }
  if (forward_completion) {
    graph_forward_public_input_completion();
  }
}

bool RunCore::graph_public_input_closed() const {
  if (!graph_execution_) {
    return true;
  }
  std::lock_guard<std::mutex> lock(graph_execution_->public_ingress_mu);
  return graph_execution_->public_ingress_closed;
}

void RunCore::graph_close_public_input() {
  if (!graph_execution_) {
    return;
  }
  auto& execution = *graph_execution_;
  {
    std::lock_guard<std::mutex> lock(execution.public_ingress_mu);
    if (execution.public_ingress_closed) {
      return;
    }
    execution.public_ingress_closed = true;
  }
  // Wake public pushes waiting for another thread's lazy pipeline build. A thread actively inside
  // GStreamer construction cannot be interrupted safely, so close_input() bounds its own wait and
  // lets the last push forward producer completion after that build returns.
  for (const auto& pipeline : execution.pipelines) {
    if (pipeline) {
      notify_graph_transport_external_state(pipeline->transport);
    }
  }

  constexpr auto kInflightCloseWait = std::chrono::milliseconds(250);
  bool forward_completion = false;
  {
    std::unique_lock<std::mutex> lock(execution.public_ingress_mu);
    execution.public_ingress_cv.wait_for(lock, kInflightCloseWait,
                                         [&] { return execution.public_pushes_inflight == 0U; });
    if (execution.public_pushes_inflight == 0U && !execution.public_ingress_completion_forwarded) {
      execution.public_ingress_completion_forwarded = true;
      forward_completion = true;
    }
  }
  if (forward_completion) {
    graph_forward_public_input_completion();
  }
}

void RunCore::graph_forward_public_input_completion() {
  if (!graph_execution_) {
    return;
  }
  auto& execution = *graph_execution_;

  std::unordered_set<simaai::neat::graph::NodeId> completed_direct_sources;
  for (const auto& endpoint : execution.public_ingress_endpoints) {
    const auto stage = execution.node_to_stage_group.find(endpoint.node);
    if (stage != execution.node_to_stage_group.end()) {
      graph_mark_downstream_close_provenance(execution.stage_groups[stage->second].node_id,
                                             nullptr);
      graph_target_producer_completed(DownstreamTarget{
          DownstreamTarget::Kind::StageGroup, stage->second, endpoint.port, invalid_edge_index()});
      continue;
    }

    const auto pipeline = execution.node_to_pipeline.find(endpoint.node);
    if (pipeline == execution.node_to_pipeline.end() ||
        pipeline->second >= execution.pipelines.size() || !execution.pipelines[pipeline->second]) {
      continue;
    }
    const auto& runtime = *execution.pipelines[pipeline->second];
    if (!runtime.seg.node_ids.empty()) {
      graph_mark_downstream_close_provenance(runtime.seg.node_ids.back(), nullptr);
    }
    if (runtime.seg.boundary.direct_graph_source && !runtime.transport.input_queue) {
      if (completed_direct_sources.insert(endpoint.node).second) {
        graph_producer_completed(endpoint.node);
      }
      continue;
    }
    graph_target_producer_completed(DownstreamTarget{DownstreamTarget::Kind::PipelineInput,
                                                     pipeline->second, endpoint.port,
                                                     invalid_edge_index()});
  }
}

std::optional<PullError> RunCore::graph_last_error_detail() const {
  std::lock_guard<std::mutex> lock(error_mu);
  return terminal_error_detail;
}

std::optional<PullError> RunCore::graph_close_detail(simaai::neat::graph::NodeId sink_node) const {
  if (!graph_execution_) {
    return std::nullopt;
  }
  {
    std::lock_guard<std::mutex> lock(graph_execution_->close_provenance_mu);
    if (graph_execution_->application_closed_sinks.find(sink_node) !=
        graph_execution_->application_closed_sinks.end()) {
      return std::nullopt;
    }
    const auto source_detail = graph_execution_->source_close_details_by_sink.find(sink_node);
    if (source_detail != graph_execution_->source_close_details_by_sink.end()) {
      return source_detail->second;
    }
  }
  return std::nullopt;
}

bool RunCore::graph_sink_drained(simaai::neat::graph::NodeId node_id) const {
  if (!graph_execution_) {
    return false;
  }
  const auto sink = graph_execution_->sinks.find(node_id);
  return sink != graph_execution_->sinks.end() && sink->second && sink->second->drained();
}

bool RunCore::ensure_graph_pipeline_built(std::size_t index, const Sample& sample, std::string* err,
                                          bool allow_startup_preflight,
                                          bool cancel_on_public_input_close,
                                          PullError* current_failure) {
  if (current_failure) {
    *current_failure = {};
  }
  const auto ensure_start_ns = std::chrono::steady_clock::now();
  const auto total_start = pipeline_internal::build_timing_now();
  ExecutionGraphRuntime& execution = graph_execution();
  if (index >= execution.pipelines.size()) {
    if (err)
      *err = "GraphRun: pipeline index out of range";
    return false;
  }

  auto& pipe = *execution.pipelines[index];
  auto& tel = pipe.transport.telemetry;
  const auto public_close_cancelled = [&] {
    return cancel_on_public_input_close && graph_public_input_closed();
  };
  tel.ensure_build_calls.fetch_add(1, std::memory_order_relaxed);
  auto record_total = [&tel, ensure_start_ns]() {
    atomic_add_max(tel.ensure_build_total_ns, tel.ensure_build_total_max_ns,
                   elapsed_ns_since(ensure_start_ns));
  };
  if (pipe.transport.built.load(std::memory_order_acquire)) {
    record_total();
    return true;
  }
  if (graph_stop_requested()) {
    if (err)
      *err = "GraphRun: stopped";
    tel.ensure_build_failures.fetch_add(1, std::memory_order_relaxed);
    record_total();
    return false;
  }
  if (public_close_cancelled()) {
    if (err) {
      *err = "GraphRun: input closed";
    }
    record_total();
    return false;
  }
  if (pipe.seg.boundary.direct_graph_source) {
    {
      std::lock_guard<std::mutex> lock(pipe.transport.mu);
      pipe.transport.building = false;
      pipe.transport.built.store(true, std::memory_order_release);
    }
    pipe.transport.cv.notify_all();
    record_total();
    return true;
  }

  {
    std::unique_lock<std::mutex> lock(pipe.transport.mu);
    if (pipe.transport.built.load(std::memory_order_acquire)) {
      record_total();
      return true;
    }
    if (pipe.transport.building) {
      const auto wait_start = std::chrono::steady_clock::now();
      pipe.transport.cv.wait(lock, [&] {
        return pipe.transport.built.load(std::memory_order_acquire) || graph_stop_requested() ||
               public_close_cancelled();
      });
      atomic_add_max(tel.ensure_build_wait_ns, tel.ensure_build_wait_max_ns,
                     elapsed_ns_since(wait_start));
      if (pipe.transport.built.load(std::memory_order_acquire)) {
        record_total();
        return true;
      }
      if (err) {
        *err = public_close_cancelled() ? "GraphRun: input closed" : "GraphRun: stopped";
      }
      tel.ensure_build_failures.fetch_add(1, std::memory_order_relaxed);
      record_total();
      return false;
    }
    pipe.transport.building = true;
  }

  const auto canonicalize_start = pipeline_internal::build_timing_now();
  Sample build_sample =
      simaai::neat::pipeline_internal::canonicalize_tensor_transport_sample(sample);
  const auto canonicalize_us = pipeline_internal::build_timing_us(canonicalize_start);
  tel.ensure_build_canonicalize_ns.fetch_add(static_cast<std::uint64_t>(canonicalize_us) * 1000ULL,
                                             std::memory_order_relaxed);

  std::string build_error;
  try {
    if (graph_debug_enabled_for_core()) {
      std::fprintf(stderr, "[GRAPH] pipeline_build seg=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id));
    }
    std::unique_lock<std::mutex> serial_lock;
    if (graph_serial_pipeline_build_enabled_for_core()) {
      if (graph_debug_enabled_for_core()) {
        std::fprintf(stderr, "[GRAPH] pipeline_build_lock_wait seg=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id));
      }
      serial_lock = std::unique_lock<std::mutex>(graph_pipeline_build_mu_for_core());
      if (graph_debug_enabled_for_core()) {
        std::fprintf(stderr, "[GRAPH] pipeline_build_lock_acquired seg=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id));
      }
    }

    RunCoreStartOptions start_opt;
    start_opt.run_options = pipe.run_options;
    start_opt.graph_options = graph_options;
    start_opt.mode = RunMode::Async;
    start_opt.seed = std::move(build_sample);
    start_opt.last_pipeline = &pipe.last_pipeline;
    start_opt.owner = &pipe;
    start_opt.allow_startup_preflight = allow_startup_preflight;
    start_opt.push_sample_policy = PushSamplePolicy::PreserveSample;
    const auto segment_start = pipeline_internal::build_timing_now();
    auto run_core = RunCore::start_pipeline_segment(pipe.seg, std::move(start_opt));
    const auto segment_us = pipeline_internal::build_timing_us(segment_start);
    tel.ensure_build_segment_ns.fetch_add(static_cast<std::uint64_t>(segment_us) * 1000ULL,
                                          std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(pipe.transport.mu);
      pipe.run_core = std::move(run_core);
      pipe.transport.built.store(true, std::memory_order_release);
      pipe.transport.building = false;
    }
    if (graph_debug_enabled_for_core()) {
      std::fprintf(stderr, "[GRAPH] pipeline_built seg=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id));
    }
    pipeline_internal::emit_build_timing(
        "ensure_graph_pipeline_built",
        {{"canonicalize_sample", canonicalize_us},
         {"start_pipeline_segment", segment_us},
         {"total", pipeline_internal::build_timing_us(total_start)}},
        "seg=" + std::to_string(pipe.seg.id));
    pipe.transport.cv.notify_all();
    record_total();
    if (public_close_cancelled()) {
      if (err) {
        *err = "GraphRun: input closed";
      }
      return false;
    }
    return true;
  } catch (const NeatError& e) {
    PullError detail = pull_error_from_neat_error(e);
    if (current_failure) {
      *current_failure = detail;
    }
    if (!public_close_cancelled()) {
      set_terminal_error(std::move(detail));
    }
    build_error = e.what();
  } catch (const std::exception& e) {
    if (current_failure) {
      current_failure->message = e.what();
    }
    build_error = e.what();
  }
  {
    std::lock_guard<std::mutex> lock(pipe.transport.mu);
    pipe.transport.building = false;
  }
  pipe.transport.cv.notify_all();
  tel.ensure_build_failures.fetch_add(1, std::memory_order_relaxed);
  record_total();
  if (err)
    *err = std::move(build_error);
  return false;
}

// Only public input admission applies the Run overflow policy. Downstream queues keep their
// own link and Output policies after the graph has accepted a sample.
template <class Message>
static bool enqueue_graph_input(RunCore& core, graph::runtime::BlockingQueue<Message>& queue,
                                Message&& message, const EdgeRouterOptions& options) {
  if (!options.public_try_push_policy) {
    return queue.push_interruptible(std::move(message), options.push_timeout_ms, [&] {
      return core.graph_stop_requested() || core.graph_public_input_closed();
    });
  }
  const auto policy = *options.public_try_push_policy;
  using graph::runtime::QueueOffer;
  std::optional<Message> evicted;
  QueueOffer result;
  {
    auto& execution = core.graph_execution();
    std::lock_guard lock(execution.public_ingress_mu);
    if (execution.public_ingress_closed || core.graph_stop_requested()) {
      return false;
    }
    result =
        queue.offer(std::move(message), policy == OverflowPolicy::KeepLatest ? &evicted : nullptr);
  }
  if (result == QueueOffer::ReplacedOldest) {
    pipeline_internal::release_realtime_frame_credits_for_sample(evicted->sample,
                                                                 "async-input-drop-oldest");
  }
  if (result == QueueOffer::ReplacedOldest ||
      (result == QueueOffer::Full && policy == OverflowPolicy::DropIncoming)) {
    core.inputs_dropped.fetch_add(1, std::memory_order_relaxed);
  }
  return result == QueueOffer::Enqueued || result == QueueOffer::ReplacedOldest;
}

bool RunCore::graph_dispatch_to_stage_group(std::size_t group_index,
                                            simaai::neat::graph::PortId port, Sample&& sample,
                                            std::size_t edge_index,
                                            const EdgeRouterOptions& options,
                                            bool cancel_on_public_input_close) {
  ExecutionGraphRuntime& execution = graph_execution();
  if (group_index >= execution.stage_groups.size())
    return false;
  auto& group = execution.stage_groups[group_index];
  if (group.instances.empty())
    return false;

  std::size_t pick = 0;
  const std::size_t count = group.instances.size();
  if (count == 1) {
    pick = group.instances[0];
  } else if (group.options.key_by == StageKeyBy::StreamId && !sample.stream_id.empty()) {
    const std::size_t h = std::hash<std::string>{}(sample.stream_id);
    pick = group.instances[h % count];
  } else {
    const std::size_t rr_idx = group.rr.fetch_add(1);
    pick = group.instances[rr_idx % count];
  }

  if (simaai::neat::graph::graph_debug_enabled()) {
    simaai::neat::graph::graph_debug_sample("dispatch_to_stage", sample);
  }
  if (simaai::neat::graph::graph_sched_debug_enabled()) {
    const std::string& label = (group.node_id < execution.node_labels.size())
                                   ? execution.node_labels[group.node_id]
                                   : std::string();
    simaai::neat::graph::graph_sched_record(group.node_id, label, sample);
  }

  auto& stage = *execution.stages[pick];
  RuntimeStageQueueMsg next{.in_port = port, .sample = std::move(sample), .edge_index = edge_index};
  const auto cancelled = [&] {
    return graph_stop_requested() || (cancel_on_public_input_close && graph_public_input_closed());
  };
  const bool ok = cancel_on_public_input_close
                      ? enqueue_graph_input(*this, stage.inbox, std::move(next), options)
                      : stage.inbox.push(std::move(next), options.push_timeout_ms);
  if (!ok && options.request_stop_on_backpressure && !cancelled()) {
    std::ostringstream msg;
    msg << "GraphRun: stage inbox backpressure timeout (node="
        << static_cast<std::size_t>(group.node_id) << ", edge_queue=" << options.edge_queue
        << ", push_timeout_ms=" << options.push_timeout_ms << ")."
        << graph_backpressure_timeout_explanation();
    graph_request_stop(msg.str());
  }
  return ok;
}

bool RunCore::graph_dispatch_direct_input(const PipelineSegmentRuntime& pipe, graph::PortId port,
                                          Sample sample, const EdgeRouterOptions& options,
                                          bool cancel_on_public_input_close) {
  auto& execution = graph_execution();
  const auto node_id = pipe.seg.node_ids.front();
  EdgeRouter router(execution);
  auto* targets = router.targets(node_id, port);
  if (!targets && port == graph::kInvalidPort) {
    for (const std::size_t edge_index : pipe.seg.output_edges) {
      if (edge_index < execution.plan.edges.size()) {
        targets = router.targets(node_id, execution.plan.edges[edge_index].from_port);
        if (targets) {
          break;
        }
      }
    }
  }
  if (!targets) {
    graph_request_stop("GraphRun::push failed: direct graph source has no downstream target");
    return false;
  }

  EdgeRouterCallbacks callbacks;
  callbacks.dispatch_to_stage_group =
      [this, &options, cancel_on_public_input_close](std::size_t group,
                                                     simaai::neat::graph::PortId target_port,
                                                     Sample&& next, std::size_t edge_index) {
        return graph_dispatch_to_stage_group(group, target_port, std::move(next), edge_index,
                                             options, cancel_on_public_input_close);
      };
  callbacks.ensure_pipeline_built = [this, cancel_on_public_input_close](
                                        std::size_t index, const Sample& seed, std::string* err) {
    return ensure_graph_pipeline_built(index, seed, err, false, cancel_on_public_input_close);
  };
  callbacks.sanitize_pipeline_input = [this](std::size_t index, Sample& next) {
    graph_sanitize_pipeline_input(index, next);
  };
  callbacks.request_stop = [this](const std::string& err) { graph_request_stop(err); };
  callbacks.stop_requested = [this, cancel_on_public_input_close] {
    return graph_stop_requested() || (cancel_on_public_input_close && graph_public_input_closed());
  };

  EdgeRouterDispatchOptions dispatch_options;
  dispatch_options.sanitize_pipeline_input_before_enqueue = true;
  dispatch_options.sink_backpressure_context = static_cast<std::size_t>(node_id);
  return router.dispatch_to_targets(*targets, std::move(sample), options, callbacks,
                                    dispatch_options);
}

bool RunCore::graph_push(simaai::neat::graph::NodeId node_id, simaai::neat::graph::PortId port,
                         bool has_port, const Sample& sample, const EdgeRouterOptions& options) {
  ExecutionGraphRuntime& execution = graph_execution();
  auto it_pipe = execution.node_to_pipeline.find(node_id);
  if (it_pipe != execution.node_to_pipeline.end()) {
    auto& pipe = *execution.pipelines[it_pipe->second];
    if (pipe.seg.boundary.direct_graph_source && !pipe.transport.input_queue) {
      return graph_dispatch_direct_input(pipe, has_port ? port : graph::kInvalidPort, sample,
                                         options, true);
    }

    if (!pipe.transport.input_queue) {
      if (has_port) {
        std::fprintf(stderr,
                     "[GRAPH] GraphRun::push failed: input queue not found for node %zu port %zu "
                     "(check graph wiring)\n",
                     static_cast<std::size_t>(node_id), static_cast<std::size_t>(port));
      } else {
        std::fprintf(stderr,
                     "[GRAPH] GraphRun::push failed: input queue not found for node %zu (check "
                     "graph wiring)\n",
                     static_cast<std::size_t>(node_id));
      }
      return false;
    }

    std::string build_err;
    if (!ensure_graph_pipeline_built(it_pipe->second, sample, &build_err, false, true)) {
      if (graph_public_input_closed()) {
        return false;
      }
      graph_request_stop(build_err.empty() ? "GraphRun: pipeline build failed" : build_err);
      return false;
    }

    RuntimePipelineQueueMsg queued{.sample = sample};
    const auto cancelled = [this] { return graph_stop_requested() || graph_public_input_closed(); };
    const bool ok =
        enqueue_graph_input(*this, *pipe.transport.input_queue, std::move(queued), options);
    if (!ok && options.request_stop_on_backpressure && !cancelled()) {
      std::ostringstream msg;
      msg << "GraphRun::push timed out waiting for pipeline input queue (seg="
          << static_cast<std::size_t>(pipe.seg.id) << ", edge_queue=" << options.edge_queue
          << ", push_timeout_ms=" << options.push_timeout_ms << ")."
          << graph_backpressure_timeout_explanation();
      graph_request_stop(msg.str());
    }
    return ok;
  }

  auto it_stage = execution.node_to_stage_group.find(node_id);
  if (it_stage != execution.node_to_stage_group.end()) {
    simaai::neat::graph::PortId in_port = port;
    if (!has_port) {
      in_port = simaai::neat::graph::kInvalidPort;
      const auto& group = execution.stage_groups[it_stage->second];
      if (!group.instances.empty()) {
        const auto& stage = *execution.stages[group.instances.front()];
        if (stage.input_ports.size() == 1) {
          in_port = stage.input_ports[0];
        }
      }
    }
    Sample copy = sample;
    return graph_dispatch_to_stage_group(it_stage->second, in_port, std::move(copy),
                                         invalid_edge_index(), options, true);
  }

  std::fprintf(stderr, "[GRAPH] GraphRun::push failed: node %zu not found in any pipeline stage\n",
               static_cast<std::size_t>(node_id));
  return false;
}

void RunCore::graph_sanitize_pipeline_input(std::size_t index, Sample& sample) {
  ExecutionGraphRuntime& execution = graph_execution();
  if (index >= execution.pipelines.size() || !execution.pipelines[index])
    return;
  auto& pipe = *execution.pipelines[index];
  const int64_t prev_pts = sample.pts_ns;
  const int64_t prev_dts = sample.dts_ns;
  const int64_t prev_duration = sample.duration_ns;
  const int64_t prev_frame = sample.frame_id;
  sample = simaai::neat::pipeline_internal::canonicalize_tensor_transport_sample(sample);
  copy_encoded_pipeline_input_to_cpu_if_needed(pipe, sample);
  if (simaai::neat::pipeline_internal::sample_timing_debug_enabled()) {
    std::fprintf(stderr,
                 "[SAMPLE_TIMING] graph_sanitize seg=%zu before_frame=%lld after_frame=%lld "
                 "before_pts=%lld after_pts=%lld before_dts=%lld after_dts=%lld "
                 "before_dur=%lld after_dur=%lld kind=%d stream_id=%s\n",
                 static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(prev_frame),
                 static_cast<long long>(sample.frame_id), static_cast<long long>(prev_pts),
                 static_cast<long long>(sample.pts_ns), static_cast<long long>(prev_dts),
                 static_cast<long long>(sample.dts_ns), static_cast<long long>(prev_duration),
                 static_cast<long long>(sample.duration_ns), static_cast<int>(sample.kind),
                 sample.stream_id.c_str());
  }
  const int64_t prev_input_seq = sample.input_seq;
  if (sample.orig_input_seq < 0 && prev_input_seq >= 0) {
    sample.orig_input_seq = prev_input_seq;
  }
  sample.input_seq = pipe.transport.next_input_seq.fetch_add(1, std::memory_order_relaxed);
  if (simaai::neat::graph::graph_debug_enabled() && prev_input_seq >= 0 &&
      prev_input_seq != sample.input_seq) {
    std::fprintf(stderr, "[GRAPH] input_seq_override seg=%zu old=%lld new=%lld stream_id=%s\n",
                 static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(prev_input_seq),
                 static_cast<long long>(sample.input_seq), sample.stream_id.c_str());
  }
  const std::size_t max_stream_map = effective_identity_map_capacity(pipe);
  const SampleIdentity identity = capture_sample_identity(sample);
  if (has_sample_identity(identity)) {
    std::lock_guard<std::mutex> lock(pipe.transport.stream_mu);
    pipe.transport.pending_identities.push_back(identity);
    if (max_stream_map > 0) {
      while (pipe.transport.pending_identities.size() > max_stream_map) {
        pipe.transport.pending_identities.pop_front();
      }
    }
    std::vector<IdentitySeqKey> seq_keys;
    const auto add_identity_seq = [&](IdentitySeqKey key) {
      const char* seq_name = identity_seq_key_name(key.kind);
      if (key.value < 0) {
        return;
      }
      pipe.transport.identity_by_input_seq[key] = identity;
      seq_keys.push_back(key);
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr,
                     "[GRAPH] identity_map_add seg=%zu %s=%lld key_stream=%s frame_id=%lld "
                     "pts_ns=%lld stream_id=%s map=%zu groups=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id), seq_name,
                     static_cast<long long>(key.value), key.stream_id.c_str(),
                     static_cast<long long>(sample.frame_id), static_cast<long long>(sample.pts_ns),
                     sample.stream_id.c_str(), pipe.transport.identity_by_input_seq.size(),
                     pipe.transport.input_seq_order.size());
      }
    };
    add_identity_seq(IdentitySeqKey{IdentitySeqKey::Kind::Input, sample.input_seq, std::string{}});
    if (sample.orig_input_seq != sample.input_seq &&
        public_stream_id_for_identity_key(sample.stream_id)) {
      add_identity_seq(
          IdentitySeqKey{IdentitySeqKey::Kind::Orig, sample.orig_input_seq, sample.stream_id});
    }
    if (!seq_keys.empty()) {
      pipe.transport.input_seq_order.push_back(std::move(seq_keys));
    }
    if (max_stream_map > 0) {
      while (pipe.transport.input_seq_order.size() > max_stream_map) {
        const auto drop = std::move(pipe.transport.input_seq_order.front());
        pipe.transport.input_seq_order.pop_front();
        for (const auto& key : drop) {
          pipe.transport.identity_by_input_seq.erase(key);
        }
      }
    }
    if (sample.frame_id >= 0) {
      auto& q = pipe.transport.identity_by_frame[sample.frame_id];
      q.push_back(identity);
      pipe.transport.stream_order.push_back(sample.frame_id);
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr,
                     "[GRAPH] identity_map_add seg=%zu frame_id=%lld input_seq=%lld "
                     "pts_ns=%lld stream_id=%s qsize=%zu map=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(sample.frame_id),
                     static_cast<long long>(sample.input_seq),
                     static_cast<long long>(sample.pts_ns), sample.stream_id.c_str(), q.size(),
                     pipe.transport.identity_by_frame.size());
      }
      if (max_stream_map > 0) {
        while (pipe.transport.stream_order.size() > max_stream_map) {
          const int64_t drop = pipe.transport.stream_order.front();
          pipe.transport.stream_order.pop_front();
          auto it = pipe.transport.identity_by_frame.find(drop);
          if (it == pipe.transport.identity_by_frame.end()) {
            continue;
          }
          if (!it->second.empty()) {
            it->second.pop_front();
          }
          if (it->second.empty()) {
            pipe.transport.identity_by_frame.erase(it);
          }
        }
      }
    }
  }
  const std::string current_label =
      !sample.stream_label.empty() ? sample.stream_label : sample.port_name;
  if (current_label.empty())
    return;
  if (pipe.transport.expected_buffer_names.empty()) {
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr, "[GRAPH] clear_port_name seg=%zu got=%s expected=<none>\n",
                   static_cast<std::size_t>(pipe.seg.id), current_label.c_str());
    }
    sample.stream_label.clear();
    sample.port_name.clear();
    return;
  }
  for (const auto& expected : pipe.transport.expected_buffer_names) {
    if (expected == current_label)
      return;
  }
  if (simaai::neat::graph::graph_debug_enabled()) {
    std::string expected_join;
    for (const auto& expected : pipe.transport.expected_buffer_names) {
      if (!expected_join.empty())
        expected_join += ",";
      expected_join += expected;
    }
    std::fprintf(stderr, "[GRAPH] clear_port_name seg=%zu got=%s expected=%s\n",
                 static_cast<std::size_t>(pipe.seg.id), current_label.c_str(),
                 expected_join.c_str());
  }
  sample.stream_label.clear();
  sample.port_name.clear();
}

void RunCore::graph_restore_stream_id_if_needed(std::size_t index, Sample& sample) {
  ExecutionGraphRuntime& execution = graph_execution();
  if (index >= execution.pipelines.size() || !execution.pipelines[index])
    return;
  auto& pipe = *execution.pipelines[index];
  const Sample before = sample;
  const bool looks_internal = is_internal_stream_id(sample.stream_id);
  const bool missing = sample.stream_id.empty();
  // The frame-id fallback is not globally unique for multistream realtime graphs
  // and may wrap/repeat.  Trust exact input_seq and ordered pipeline FIFO first;
  // only let frame-id fallback replace the stream id when the output did not
  // carry a usable public stream id.
  const bool prefer_frame_mapped_stream = missing || looks_internal;
  bool map_lookup_attempted = false;
  bool map_hit = false;

  auto finalize_identity_diag = [&]() {
    if (sample.stream_id != before.stream_id || sample.frame_id != before.frame_id ||
        sample.pts_ns != before.pts_ns || sample.dts_ns != before.dts_ns ||
        sample.duration_ns != before.duration_ns) {
      pipe.transport.identity_rewrite_count.fetch_add(1, std::memory_order_relaxed);
    }
    const bool required_mapping = missing || looks_internal || prefer_frame_mapped_stream;
    if (required_mapping && map_lookup_attempted && !map_hit) {
      pipe.transport.identity_map_miss_count.fetch_add(1, std::memory_order_relaxed);
    }
  };

  std::lock_guard<std::mutex> lock(pipe.transport.stream_mu);
  const auto try_identity_seq = [&](IdentitySeqKey key) -> bool {
    const char* seq_name = identity_seq_key_name(key.kind);
    if (key.value < 0) {
      return false;
    }
    map_lookup_attempted = true;
    auto it = pipe.transport.identity_by_input_seq.find(key);
    if (it != pipe.transport.identity_by_input_seq.end()) {
      restore_sample_identity_if_needed(sample, it->second, /*prefer_mapped=*/true);
      map_hit = true;
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr,
                     "[GRAPH] identity_map_use seg=%zu %s=%lld key_stream=%s frame_id=%lld "
                     "pts_ns=%lld stream_id=%s map=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id), seq_name,
                     static_cast<long long>(key.value), key.stream_id.c_str(),
                     static_cast<long long>(sample.frame_id), static_cast<long long>(sample.pts_ns),
                     sample.stream_id.c_str(), pipe.transport.identity_by_input_seq.size());
      }
      finalize_identity_diag();
      return true;
    }
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr,
                   "[GRAPH] identity_map_miss seg=%zu %s=%lld key_stream=%s frame_id=%lld "
                   "pts_ns=%lld stream_id=%s missing=%d internal=%d map=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id), seq_name,
                   static_cast<long long>(key.value), key.stream_id.c_str(),
                   static_cast<long long>(sample.frame_id), static_cast<long long>(sample.pts_ns),
                   sample.stream_id.c_str(), static_cast<int>(missing),
                   static_cast<int>(looks_internal), pipe.transport.identity_by_input_seq.size());
    }
    return false;
  };
  if (try_identity_seq(
          IdentitySeqKey{IdentitySeqKey::Kind::Input, sample.input_seq, std::string{}})) {
    return;
  }
  if (sample.orig_input_seq != sample.input_seq &&
      public_stream_id_for_identity_key(sample.stream_id) &&
      try_identity_seq(
          IdentitySeqKey{IdentitySeqKey::Kind::Orig, sample.orig_input_seq, sample.stream_id})) {
    return;
  }

  if (!pipe.transport.pending_identities.empty()) {
    map_lookup_attempted = true;
    const SampleIdentity pending = pipe.transport.pending_identities.front();
    pipe.transport.pending_identities.pop_front();
    restore_sample_identity_if_needed(sample, pending, /*prefer_mapped=*/true);
    map_hit = true;
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr,
                   "[GRAPH] identity_map_fallback seg=%zu frame_id=%lld input_seq=%lld "
                   "pts_ns=%lld stream_id=%s pending=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(sample.frame_id),
                   static_cast<long long>(sample.input_seq), static_cast<long long>(sample.pts_ns),
                   sample.stream_id.c_str(), pipe.transport.pending_identities.size());
    }
    finalize_identity_diag();
    return;
  }

  if (sample.frame_id >= 0) {
    map_lookup_attempted = true;
    auto it = pipe.transport.identity_by_frame.find(sample.frame_id);
    if (it != pipe.transport.identity_by_frame.end() && !it->second.empty()) {
      const SampleIdentity identity = it->second.front();
      it->second.pop_front();
      const std::size_t remaining = it->second.size();
      if (remaining == 0) {
        pipe.transport.identity_by_frame.erase(it);
      }
      restore_sample_identity_if_needed(sample, identity, prefer_frame_mapped_stream);
      map_hit = true;
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr,
                     "[GRAPH] identity_map_use seg=%zu frame_id=%lld input_seq=%lld pts_ns=%lld "
                     "stream_id=%s qsize=%zu map=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(sample.frame_id),
                     static_cast<long long>(sample.input_seq),
                     static_cast<long long>(sample.pts_ns), sample.stream_id.c_str(), remaining,
                     pipe.transport.identity_by_frame.size());
      }
      finalize_identity_diag();
      return;
    }
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr,
                   "[GRAPH] identity_map_miss seg=%zu frame_id=%lld input_seq=%lld pts_ns=%lld "
                   "stream_id=%s missing=%d internal=%d map=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id), static_cast<long long>(sample.frame_id),
                   static_cast<long long>(sample.input_seq), static_cast<long long>(sample.pts_ns),
                   sample.stream_id.c_str(), static_cast<int>(missing),
                   static_cast<int>(looks_internal), pipe.transport.identity_by_frame.size());
    }
  }
  finalize_identity_diag();
}

std::optional<RuntimeSinkQueueMsg> graph_pull_msg_impl(RunCore& core,
                                                       simaai::neat::graph::NodeId node_id,
                                                       int timeout_ms, bool reserve_restore_slot) {
  ExecutionGraphRuntime& execution = core.graph_execution();
  const bool has_timeout = (timeout_ms >= 0);
  int wait_ms = has_timeout ? timeout_ms : -1;
  // Lazy startup and the output wait share one finite deadline.
  std::optional<std::chrono::steady_clock::time_point> deadline;
  const bool direct_sink =
      execution.direct_sink_nodes.find(node_id) != execution.direct_sink_nodes.end();
  auto it_pipe = execution.node_to_pipeline.find(node_id);
  if (!direct_sink && it_pipe != execution.node_to_pipeline.end()) {
    auto& pipe = *execution.pipelines[it_pipe->second];
    if (!pipe.transport.built.load(std::memory_order_acquire)) {
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr, "[GRAPH] pull_wait_for_build seg=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id));
      }
      if (has_timeout)
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      const auto ready = [&] {
        return pipe.transport.built.load(std::memory_order_acquire) ||
               pipe.transport.completion_forwarded.load(std::memory_order_acquire) ||
               core.graph_stop_requested();
      };
      std::unique_lock<std::mutex> lock(pipe.transport.mu);
      if (!run_internal::wait_interrupt_active()) {
        if (deadline)
          pipe.transport.cv.wait_until(lock, *deadline, ready);
        else
          pipe.transport.cv.wait(lock, ready);
      } else {
        for (;;) {
          const auto check_at =
              std::chrono::steady_clock::now() + run_internal::kWaitInterruptSlice;
          const auto wake_at = deadline ? std::min(*deadline, check_at) : check_at;
          if (pipe.transport.cv.wait_until(lock, wake_at, ready) ||
              (deadline && std::chrono::steady_clock::now() >= *deadline))
            break;
          run_internal::check_wait_interrupt(lock);
          if (core.stop_started.load() ||
              (deadline && std::chrono::steady_clock::now() >= *deadline))
            return std::nullopt;
        }
      }
      if (!pipe.transport.built.load(std::memory_order_acquire)) {
        if (simaai::neat::graph::graph_debug_enabled()) {
          std::fprintf(stderr, "[GRAPH] pull_wait_for_build_timeout seg=%zu\n",
                       static_cast<std::size_t>(pipe.seg.id));
        }
        return std::nullopt;
      }
      if (deadline) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            *deadline - std::chrono::steady_clock::now());
        wait_ms = static_cast<int>(std::max<std::chrono::milliseconds::rep>(0, left.count()));
      }
    }
  }

  auto it = execution.sinks.find(node_id);
  if (it == execution.sinks.end()) {
    std::fprintf(stderr, "[GRAPH] GraphRun::pull failed: no output sink found for node %zu\n",
                 static_cast<std::size_t>(node_id));
    return std::nullopt;
  }

  RuntimeSinkQueueMsg queued;
  const auto pop = [&](int pop_timeout_ms) {
    return reserve_restore_slot ? it->second->pop_with_restore_reservation(queued, pop_timeout_ms)
                                : it->second->pop(queued, pop_timeout_ms);
  };
  bool popped = false;
  if (wait_ms == 0 || !run_internal::wait_interrupt_active()) {
    popped = pop(wait_ms);
  } else {
    if (has_timeout && !deadline)
      deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    bool first_slice = true;
    for (;;) {
      auto slice = run_internal::kWaitInterruptSlice;
      if (deadline) {
        if (first_slice) {
          slice = std::min(slice, std::chrono::milliseconds(wait_ms));
        } else {
          const auto now = std::chrono::steady_clock::now();
          if (now >= *deadline)
            break;
          slice = std::min(slice, std::chrono::ceil<std::chrono::milliseconds>(*deadline - now));
        }
      }
      popped = pop(static_cast<int>(slice.count()));
      first_slice = false;
      if (popped)
        break;
      if (it->second->closed()) {
        // An output may have arrived between the timed-out pop and the close.
        popped = pop(0);
        break;
      }
      if (deadline && std::chrono::steady_clock::now() >= *deadline)
        break;
      run_internal::check_pull_interrupt([&] {
        if (reserve_restore_slot || it->second->delivery() != GraphSinkQueue::Delivery::Owned)
          return false;
        popped = it->second->try_pop_if(queued, [&](const RuntimeSinkQueueMsg& msg) {
          return !core.stop_started.load() &&
                 (!deadline || std::chrono::steady_clock::now() < *deadline) &&
                 !run_internal::sample_needs_owned_copy(msg.sample);
        });
        return popped;
      });
      if (popped)
        break;
      if (core.stop_started.load())
        return std::nullopt;
    }
  }
  if (!popped) {
    // Nonblocking graph pulls are frequently used as opportunistic drain probes. An empty queue
    // with timeout=0 is an expected no-data result, not a diagnostic event.
    if (wait_ms != 0 || simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr,
                   "[GRAPH] GraphRun::pull: queue pop returned empty for node %zu "
                   "(timeout=%dms or queue closed)\n",
                   static_cast<std::size_t>(node_id), wait_ms);
    }
    return std::nullopt;
  }
  if (graph_message_trace_enabled(&execution) && queued.edge_index != invalid_edge_index()) {
    const TraceGraphMessageArgs args =
        make_trace_graph_message_args(&execution, queued.edge_index, queued.sample);
    trace_graph_message_event(TraceGraphMessageEventType::QueueOut, args);
    trace_graph_message_event(TraceGraphMessageEventType::EdgeSinkRecv, args);
  }
  return queued;
}

std::optional<RuntimeSinkQueueMsg> RunCore::graph_pull_msg(simaai::neat::graph::NodeId node_id,
                                                           int timeout_ms) {
  return graph_pull_msg_impl(*this, node_id, timeout_ms, false);
}

std::optional<RuntimeSinkQueueMsg>
RunCore::graph_pull_msg_with_restore_reservation(simaai::neat::graph::NodeId node_id,
                                                 int timeout_ms) {
  return graph_pull_msg_impl(*this, node_id, timeout_ms, true);
}

bool RunCore::graph_restore_sink_front(simaai::neat::graph::NodeId node_id,
                                       RuntimeSinkQueueMsg&& msg) {
  if (!graph_execution_) {
    return false;
  }
  auto it = graph_execution_->sinks.find(node_id);
  if (it == graph_execution_->sinks.end() || !it->second) {
    return false;
  }
  return it->second->restore_front(std::move(msg));
}

bool RunCore::graph_restore_reserved_sink_front(simaai::neat::graph::NodeId node_id,
                                                RuntimeSinkQueueMsg&& msg) {
  if (!graph_execution_) {
    return false;
  }
  auto it = graph_execution_->sinks.find(node_id);
  if (it == graph_execution_->sinks.end() || !it->second) {
    return false;
  }
  return it->second->restore_reserved_front(std::move(msg));
}

bool RunCore::graph_release_sink_restore_reservation(simaai::neat::graph::NodeId node_id) {
  if (!graph_execution_) {
    return false;
  }
  auto it = graph_execution_->sinks.find(node_id);
  if (it == graph_execution_->sinks.end() || !it->second) {
    return false;
  }
  return it->second->release_restore_reservation();
}

std::optional<Sample> RunCore::graph_pull(simaai::neat::graph::NodeId node_id, int timeout_ms) {
  auto queued = graph_pull_msg(node_id, timeout_ms);
  if (!queued.has_value()) {
    return std::nullopt;
  }
  Sample out = std::move(queued->sample);
  graph_finish_sink_pull(out, graph_sink_delivery(node_id));
  return out;
}

GraphSinkQueue::Delivery RunCore::graph_sink_delivery(graph::NodeId sink) const {
  return graph_execution_->sinks.at(sink)->delivery();
}

void RunCore::graph_finish_sink_pull(Sample& sample, GraphSinkQueue::Delivery delivery) {
  pipeline_internal::release_realtime_frame_credits_for_sample(sample, "graph-sink-pull");
  if (delivery == GraphSinkQueue::Delivery::Owned &&
      run_internal::sample_needs_owned_copy(sample)) {
    pipeline_internal::materialize_owned_output(sample);
  }
}

std::shared_ptr<RunCore> RunCore::start_pipeline_segment(const PipelineSegmentPlan& segment,
                                                         RunCoreStartOptions opt) {
  const auto total_start = pipeline_internal::build_timing_now();
  gst_init_once();

  const auto materialize_start = pipeline_internal::build_timing_now();
  MaterializedSegmentNodes materialized = materialize_segment_nodes(segment);
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes = std::move(materialized.nodes);
  const auto materialize_us = pipeline_internal::build_timing_us(materialize_start);
  if (nodes.empty()) {
    throw std::runtime_error("RunCore::start_pipeline_segment: empty pipeline segment");
  }

  std::string local_last_pipeline;
  std::string& last_pipeline = opt.last_pipeline ? *opt.last_pipeline : local_last_pipeline;
  // Runtime queue capacity and accelerator lane depth are independent
  // contracts.  RunOptions::queue_depth controls framework ingress/egress
  // queues; the model-authored ProcessMLA num-buffers value must remain intact
  // unless GraphOptions carries an explicit ProcessMLA pool override.
  GraphOptions route_options = segment.route_options;
  if (segment.boundary_hints.has_value()) {
    if (!opt.input_route_processor && segment.boundary_hints->input_route_processor) {
      opt.input_route_processor = segment.boundary_hints->input_route_processor;
    }
  }
  if (!opt.tensor_input_opt_for_cv.has_value()) {
    opt.tensor_input_opt_for_cv = pipeline_segment_ingress_input(segment);
  }

  const auto public_contract = opt.input_route_processor
                                   ? std::optional<pipeline_internal::OrderedPublicInputContract>{}
                                   : segment.public_input_contract;
  if (public_contract) {
    if (opt.seed)
      pipeline_internal::validate_ordered_public_input(*public_contract, *opt.seed);
    else if (opt.image_seed)
      pipeline_internal::validate_ordered_public_input(*public_contract, Sample{});
  }

  if (opt.image_seed && opt.seed.has_value()) {
    throw std::runtime_error(
        "RunCore::start_pipeline_segment: image_seed and seed are mutually exclusive");
  }

  if (!opt.image_seed && !opt.seed.has_value()) {
    if (segment.boundary.needs_input && !segment.boundary.source_like) {
      throw std::runtime_error(
          "RunCore::start_pipeline_segment: push-style segment requires an input seed");
    }
    const auto source_start = pipeline_internal::build_timing_now();
    const bool public_output_contract = !segment.boundary.graph_internal_output;
    if (!opt.source_monitor.events)
      opt.source_monitor.events = std::make_shared<pipeline_internal::SourceEvents>();
    SourceStreamBuildContext source =
        segment.fused_realtime_ingress.has_value()
            ? session_build_fused_realtime_source_stream_internal(
                  *segment.fused_realtime_ingress, nodes, opt.guard, last_pipeline, route_options,
                  opt.run_options, opt.mode, opt.require_sink, public_output_contract,
                  opt.graph_options.edge_queue, "RunCore::start(plan/fused-realtime)",
                  opt.fused_encoded_output_dispatch, opt.fused_encoded_output_close,
                  opt.source_monitor, segment.stream_options.compatible_output_names)
            : session_build_source_stream_internal(
                  nodes, opt.guard, last_pipeline, route_options, opt.run_options, opt.mode,
                  opt.require_sink, public_output_contract, opt.graph_options.edge_queue,
                  "RunCore::start(plan/source)", opt.source_monitor,
                  segment.stream_options.compatible_output_names);
    const auto source_us = pipeline_internal::build_timing_us(source_start);
    const auto start_single_start = pipeline_internal::build_timing_now();
    auto core = RunCore::start_single_pipeline(
        std::move(source.stream), source.merged_opt, source.stream_opt, opt.mode,
        opt.tensor_input_opt_for_cv, std::move(opt.input_route_processor),
        std::move(opt.after_pipeline_start_for_test));
    core->source_events = opt.source_monitor.events;
    core->push_sample_policy = opt.push_sample_policy;
    core->pipeline.public_input_contract = public_contract;
    core->pipeline.loan_stall_label = "graph segment " + std::to_string(segment.id);
    const auto start_single_us = pipeline_internal::build_timing_us(start_single_start);
    pipeline_internal::emit_build_timing(
        "RunCore::start_pipeline_segment",
        {{"materialize_nodes", materialize_us},
         {"source_stream_build", source_us},
         {"start_single_pipeline", start_single_us},
         {"total", pipeline_internal::build_timing_us(total_start)}},
        "seg=" + std::to_string(segment.id) + " mode=source nodes=" + std::to_string(nodes.size()));
    return core;
  }

  const auto context_start = pipeline_internal::build_timing_now();
  const bool public_output_contract = !segment.boundary.graph_internal_output;
  const BuildInputContext ctx = session_build_prepare_build_input_context(
      nodes, route_options, opt.mode, opt.run_options, public_output_contract);
  const auto context_us = pipeline_internal::build_timing_us(context_start);
  InputStreamOptions build_stream_opt = ctx.stream_opt;
  build_stream_opt.input_memory_target = materialized.input_allocation;
  build_stream_opt.compatible_output_names = segment.stream_options.compatible_output_names;
  build_stream_opt.output_placement = graph_build_internal::terminal_output_placement(
      nodes, build_stream_opt.compatible_output_names);
  build_stream_opt.model_input_shape = segment.stream_options.model_input_shape;
  build_stream_opt.startup_preflight =
      opt.allow_startup_preflight && ctx.stream_opt.startup_preflight;
  build_stream_opt.allow_graph_internal_zero_copy_input =
      segment.boundary.needs_input && !segment.input_edges.empty();
  build_stream_opt.copy_encoded_input = segment_copies_encoded_input(segment);
  session_build_tune_internal_zero_copy_holder_window(
      build_stream_opt, opt.graph_options.edge_queue, segment.boundary.graph_internal_output);
  InputStream stream;
  const auto input_stream_start = pipeline_internal::build_timing_now();
  if (opt.image_seed) {
    stream = session_build_run_input_stream_internal(
        nodes, opt.guard, opt.owner, last_pipeline, *opt.image_seed, route_options,
        build_stream_opt, ctx.name_transform, ctx.insert_queue2, ctx.sync_num_buffers_override,
        ctx.mode == RunMode::Sync);
  } else {
    stream = session_build_run_input_stream_internal(
        nodes, opt.guard, opt.owner, last_pipeline, *opt.seed, route_options, build_stream_opt,
        ctx.name_transform, ctx.insert_queue2, ctx.sync_num_buffers_override,
        ctx.mode == RunMode::Sync);
  }
  const auto input_stream_us = pipeline_internal::build_timing_us(input_stream_start);
  const auto start_single_start = pipeline_internal::build_timing_now();
  auto core = RunCore::start_single_pipeline(
      std::move(stream), ctx.merged_opt, build_stream_opt, ctx.mode, opt.tensor_input_opt_for_cv,
      std::move(opt.input_route_processor), std::move(opt.after_pipeline_start_for_test));
  core->push_sample_policy = opt.push_sample_policy;
  core->pipeline.public_input_contract = public_contract;
  core->pipeline.loan_stall_label = "graph segment " + std::to_string(segment.id);
  const auto start_single_us = pipeline_internal::build_timing_us(start_single_start);
  pipeline_internal::emit_build_timing("RunCore::start_pipeline_segment",
                                       {{"materialize_nodes", materialize_us},
                                        {"prepare_input_context", context_us},
                                        {"input_stream_build", input_stream_us},
                                        {"start_single_pipeline", start_single_us},
                                        {"total", pipeline_internal::build_timing_us(total_start)}},
                                       "seg=" + std::to_string(segment.id) +
                                           " mode=input nodes=" + std::to_string(nodes.size()));
  return core;
}

} // namespace simaai::neat::runtime
