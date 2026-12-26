// The Dataflow backend's Run state: Core's push, try_push, pull,
// close_input and stop over one DataflowInputPort per public Input (its Session: one Feed, and one
// link and one Fetch per Output the input feeds). Built only with the NeatDataflow package.
// This file routes endpoint names to ports, orders the Run-wide close and stop, latches the
// terminal error, sums the statistics and maps what a port answered a push to Core's return value
// and counters (push_verdict). The slot, the binding and the tensor's bytes are the port's
// (DataflowInputPort.cpp), the input's format DataflowInputBinding's, a message's tensors
// DataflowTensorCodec.h's.
//
// Endpoints: push(name) and pull(name) select the input or output by its public name; the unnamed
// verbs reach the only input or output, and with several fail as GStreamer's graph path does ("no
// unambiguous default input/output"). Each input binds by its declaration, the seed (a graph of
// one input), or its own first push; a pull waits for its own input's binding. In a Run of several
// inputs, Sample::orig_input_seq is the Run's push counter, as on GStreamer's graph path;
// input_seq and Stamp::seq count each input's pushes. The input_seq that a Sample is pushed with
// takes the place of both, its orig_input_seq only that of the orig_input_seq.
//
// Verbs:
//   push      waits for room on each link of the input and never drops, as GStreamer's input
//             queue (admit_input_queue_locked); an Output with OutputOptions::drop is lossy for
//             every push, as appsink drop=true is. On a graph Run it waits at most the Run's push
//             timeout and then returns false with nothing published, as GStreamer's graph ingress
//             (enqueue_graph_input); a plain linear Run's push waits without one on both.
//   try_push  each link's policy applies: DroppedIncoming is false and a drop, DroppedOldest true
//             and a drop, a full Block link false and no drop
//             (unit_run_overflow_policy_parity_test).
//   pull      -1 is kNoDeadline, 0 a passed deadline (a poll), t > 0 now + t ms. The pulled Tensor
//             is CpuExternal over the pool slot, its holder the Message, read-only; a wrapped
//             message's is the pushed storage itself, and the slot returns at the pull. The
//             Outputs of a fan-out lease the one slot each message has: no copy per Output.
//             From a device input (memory_policy Ev74 or Dms0) it is device memory, a
//             DeviceHandle storage of the slot's DMA-BUF, read-only as well.
// A device input's push and the tensors of its pulled messages are DataflowDeviceMemory.cpp's
// (dataflow_device::push, pulled_sample, pulled_tensors): another translation unit, reached here
// by one branch each, so that what this file compiles for a host input stays what it was.
//   close_input  Session::close_input(kNoDeadline) of every input: cancels a parked push, keeps
//             what is queued.
//   stop      Session::stop(now + 2 s) of every input, once more on Timeout (RunCore::stop's
//             stream-stop budget).
// A pushed TensorList's first tensor's stamp proposes the message's stream, frame_id, source_time
// and flags; every pulled tensor carries the message's Stamp in its envelope.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowRun.h"

#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SampleProjection.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/runtime/DataflowAttributes.h"
#include "pipeline/runtime/DataflowCameraRun.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowTensorCodec.h"
#include "pipeline/runtime/RunCore.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core/mat.hpp>
#endif

namespace simaai::neat::runtime {

namespace {

namespace codec = dataflow_codec;
namespace error_util = pipeline_internal::error_util;
using codec::throw_input_shape;

// Core's millisecond timeouts at the call's entry (session.h, "Deadlines").
df::Deadline deadline_after(int timeout_ms) {
  if (timeout_ms < 0) {
    return df::kNoDeadline;
  }
  if (timeout_ms == 0) {
    return df::Deadline{};
  }
  return std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
}

// ---- a push's outcome --------------------------------------------------------------------------

// What decides the outcome of a push besides the Session's answer.
struct PushPolicy {
  bool block = false;       ///< push (waits, never drops); false: try_push
  bool lossy_block = false; ///< an Output of the input has OutputOptions::drop
  bool fan_out = false;     ///< the input feeds several Outputs (several links)
  OverflowPolicy link_policy = OverflowPolicy::Block; ///< DataflowRunConfig::link_policy
};

// Core's return value and counter deltas for one push.
struct PushVerdict {
  bool accepted = false; ///< push's return; one input enqueued and pushed
  bool error = false;    ///< the Session's error is Core's error: thrown
  std::uint32_t outputs_ready = 0;
  std::uint32_t inputs_dropped = 0;
  std::uint32_t outputs_dropped = 0;
};

// The one mapping from what the Session answered a push to what Core returns and counts.
//   Unbound  a closed input or a stopped Run before any binding: false.
//   Alloc    the slot was refused. Under try_push, Backpressure is the runtime's FR14: every link
//            of the Feed full, so the push would be refused, and alloc refused it before any slot
//            or copy, counted by the runtime as that push counts it. Core does what it does when
//            the push refused: false, and on DropIncoming its input drop. KeepLatest and the
//            terminal drop are DropOldest links, which never refuse: a fan-out with one of them
//            never sees FR14. Every other refusal is the push's:
//   Publish, refused: Closed (FR3 close_input, SR1 stopped, a closed pool or port), Backpressure
//            (FR2: a full Block link at a passed deadline) and Timeout are false, but a Timeout
//            that names an operator (the Worker's job_timeout: map_dataflow_error) is an error.
//            ResourceExhausted is FR7, no free slot for try_push (the application holds every
//            pulled slot): a drop for the dropping policies, as a full queue is
//            (admit_input_queue_locked). Anything else is an error.
//   Publish, answered: one link: Accepted; DroppedOldest, accepted with a drop (evicted to make
//            room: KeepLatest's input drop, or the terminal queue's output drop); DroppedIncoming,
//            false and an input drop. A fan-out: each link answered for its own Output. The push
//            is accepted when one link took the message (each that did has one more item ready),
//            and an eviction, or a refusal while another link took it, is that Output's drop. When
//            no link took it the push is refused, and a drop of the input when a DropIncoming link
//            refused it. KeepLatest's evictions are the input's drops (frames_dropped), not the
//            Outputs'.
PushVerdict push_verdict(const DataflowPushOutcome& outcome, const PushPolicy& policy) noexcept {
  PushVerdict v;
  if (outcome.stage == DataflowPushOutcome::Stage::Unbound) {
    return v;
  }
  if (outcome.stage == DataflowPushOutcome::Stage::Waits) {
    v.accepted = true; // no output yet
    return v;
  }
  if (const df::Error* error = df::failure(outcome.answer)) {
    if (outcome.stage == DataflowPushOutcome::Stage::Alloc && !policy.block &&
        error->code == df::ErrorCode::Backpressure) {
      v.inputs_dropped =
          !policy.lossy_block && policy.link_policy == OverflowPolicy::DropIncoming ? 1U : 0U;
      return v;
    }
    switch (error->code) {
    case df::ErrorCode::Closed:
    case df::ErrorCode::Backpressure:
      return v;
    case df::ErrorCode::Timeout:
      // An operator's (a job past its job_timeout) is the Run's error, as the table says for a
      // pull.
      v.error = pipeline_internal::map_dataflow_error(*error).status == PullStatus::Error;
      return v;
    case df::ErrorCode::ResourceExhausted:
      v.inputs_dropped =
          !policy.block && (policy.lossy_block || policy.link_policy != OverflowPolicy::Block) ? 1U
                                                                                               : 0U;
      return v;
    default:
      v.error = true;
      return v;
    }
  }
  const df::PublishResult& result = std::get<df::PublishResult>(outcome.answer);
  if (!result.published() || result.size() == 0U) {
    return v; // the port closed under a racing stop
  }
  if (policy.fan_out) {
    std::uint32_t evicted = 0;
    std::uint32_t refused_incoming = 0;
    for (std::uint32_t k = 0; k < result.size(); ++k) {
      const df::Link::Offer offer = result.outcome(k);
      evicted += offer == df::Link::Offer::DroppedOldest ? 1U : 0U;
      refused_incoming += offer == df::Link::Offer::DroppedIncoming ? 1U : 0U;
    }
    if (result.accepted() == 0U) {
      v.inputs_dropped = refused_incoming != 0U ? 1U : 0U;
      return v;
    }
    v.accepted = true;
    v.outputs_ready = result.accepted();
    v.outputs_dropped = refused_incoming + (policy.lossy_block ? evicted : 0U);
    return v;
  }
  // A frame on several Feeds that the first one's link took and another's evicted for: the
  // eviction is the frame's answer (DataflowPushOutcome::evicted).
  const df::Link::Offer offer = outcome.evicted && result.outcome(0) == df::Link::Offer::Accepted
                                    ? df::Link::Offer::DroppedOldest
                                    : result.outcome(0);
  switch (offer) {
  case df::Link::Offer::Accepted:
    v.accepted = true;
    v.outputs_ready = 1;
    return v;
  case df::Link::Offer::DroppedOldest:
    v.accepted = true;
    v.outputs_ready = 1;
    (policy.lossy_block ? v.outputs_dropped : v.inputs_dropped) = 1;
    return v;
  case df::Link::Offer::DroppedIncoming:
    v.inputs_dropped = 1;
    return v;
  case df::Link::Offer::Backpressure:
  case df::Link::Offer::Failed:
  case df::Link::Offer::Closed:
    return v;
  }
  return v;
}

// The frames an input dropped, by its Session's report: the report's dropped messages, or for a
// Feed per tensor behind links that drop the frames, not each Feed's messages
// (DataflowInputPort::paired_frames_dropped). Of an input that feeds several Outputs, each of
// which misses frames of its own: what the one that missed most missed, so that no frame counts
// twice. One expression for the input statistics' dropped_frames and for the Run's
// inputs_dropped, which therefore agree whenever both are read with the Run at rest.
std::uint64_t frames_dropped(const DataflowInputPort& port, const df::SessionReport& report) {
  if (const std::optional<std::uint64_t> frames = port.paired_frames_dropped(report)) {
    return *frames;
  }
  if (!port.fan_out()) {
    return report.dropped_frames;
  }
  std::uint64_t sum = 0;
  std::uint64_t most = 0;
  for (const df::LinkReport& link : report.links) {
    const std::uint64_t dropped = messages_dropped(link);
    sum += dropped;
    most = std::max(most, dropped);
  }
  return report.dropped_frames - sum + most; // the rest never reached a link: every Output's
}

constexpr std::size_t kNoEndpoint = static_cast<std::size_t>(-1);

// Where a public Output is read: its Input's port and its link there; or, of a match, the match's
// Session and its place there (DataflowMatchRun::outputs); or, of a camera, its component and its
// place there (DataflowCameraRun::fetches). A match of a camera has both `match` and `component`.
struct OutputSlot {
  std::size_t port = 0;
  std::size_t link = 0;
  DataflowMatchRun* match = nullptr;
  std::size_t component = kNoEndpoint; ///< kNoEndpoint: no camera's
};

class DataflowRun final : public DataflowRunState {
public:
  DataflowRun(RunCore& core, DataflowRunConfig config)
      : core_(core), config_(std::move(config)),
        streams_(config_.inputs.empty() ? std::string("default")
                                        : config_.inputs.front().default_stream),
        attributes_(config_.inputs.size(), config_.queued) {
    stream_options_.max_input_bytes = config_.run.advanced.max_input_bytes;
  }

  ~DataflowRun() override {
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    // A pending camera's opener reads config_ (its camera's options, its plan): joined first,
    // also when the Run was never stopped.
    for (const std::unique_ptr<DataflowPendingCamera>& pending : pending_) {
      if (pending) {
        pending->request_close();
      }
    }
    pending_.clear();
#endif
  }

  // One port per public Input, and where each Output is read (outside the constructor, whose
  // body then cannot throw).
  void add_ports() {
    slots_.resize(config_.outputs.size());
    caps_ = std::make_unique<DataflowInputCaps[]>(config_.outputs.size());
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    // The cameras' streams are named before the Inputs'.
    std::vector<std::uint32_t> camera_streams;
    std::vector<DataflowCameraOnEvent> on_events = add_camera_ends(camera_streams);
#endif
    const DataflowPortContext context{
        core_,    config_,  stream_options_,
        streams_, stopped_, config_.inputs.size() > 1U ? &run_seq_ : nullptr};
    for (std::size_t i = 0; i < config_.inputs.size(); ++i) {
      ports_.push_back(std::make_unique<DataflowInputPort>(context, i));
      const std::vector<std::size_t>& outputs = config_.inputs[i].outputs;
      for (std::size_t k = 0; k < outputs.size(); ++k) {
        slots_[outputs[k]] = OutputSlot{.port = i, .link = k};
      }
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (!config_.cameras.empty()) {
      start_cameras(camera_streams, std::move(on_events));
    }
#endif
    for (const DataflowMatchedConfig& matched : config_.matched) {
      if (!matched.cameras.empty()) {
        continue; // in its cameras' Session
      }
      DataflowMatchRun* const run =
          match_runs_.emplace_back(std::make_unique<DataflowMatchRun>()).get();
      if (matched.matches.empty() || !matched.matches.front().waits()) {
        start_dataflow_match(run, config_, matched, ports_, config_.where.c_str(),
                             pipeline_internal::DataflowErrorSite::Build);
        add_match_slots(*run);
        continue;
      }
      make_dataflow_combine(run, config_, matched, ports_, &attributes_);
      std::size_t link = 0; // its Fetches come in this order
      for (const DataflowMatchConfig& match : matched.matches) {
        for (const std::size_t output : match.outputs) {
          slots_[output] = OutputSlot{.link = link++, .match = run};
        }
      }
    }
    // The unnamed push and pull reach the only input and the only output; with several there is
    // no default, as on GStreamer's graph path (plan.default_input, plan.default_output).
    default_input_ = ports_.size() == 1U ? ports_.front().get() : nullptr;
    default_output_ = config_.outputs.size() == 1U ? 0U : kNoEndpoint;
    drained_ = std::make_unique<std::atomic<bool>[]>(config_.outputs.size());
    add_attribute_readers();
  }

  // A seed (one input only: the build checked it), or a declaration that gives the spec, binds now;
  // every other input binds at its own first push.
  void bind_at_build(std::span<const Tensor> seed) {
    for (const auto& port : ports_) {
      if (!port->borrowed()) {
        port->bind_at_build(seed);
      }
    }
  }

  bool push(std::optional<std::string_view> input, const TensorList& inputs, bool block,
            const char* where) override {
    DataflowInputPort& port = input_for_push(input, where);
    if (port.closed()) [[unlikely]] { // before the item is looked at, as GStreamer's named push
      return settle(port, {}, block, where);
    }
    if (inputs.empty()) {
      throw_input_shape(std::string(where) + ": an empty tensor list");
    }
    // The first tensor's stamp proposes the item's identity; a tensor without a stamp proposes
    // nothing (the default stream, no frame_id), as develop's TensorList push.
    const Stamp& proposal = inputs.front().stamp();
    if (const pipeline_internal::InputRouteProcessorPtr& route = input_route()) [[unlikely]] {
      // A Model's own checks of its inputs, on the calling thread, before anything is asked of
      // the Session: the tensors of the Sample they return are the item. Its identity is the pushed
      // stamp itself: a Sample has no field for the time's clock and for the flags.
      const std::optional<TensorList> fields = pipeline_internal::list_record_fields(inputs, where);
      const Sample checked = route->process_tensors(fields ? *fields : inputs, where);
      DataflowInputPort::enforce_transferable(checked, where);
      return push_item(port, DataflowPushItem{.tensors = checked.tensors,
                                              .proposal = proposal,
                                              .where = where,
                                              .block = block});
    }
    if (std::optional<TensorList> fields = pipeline_internal::list_record_fields(inputs, where)) {
      return push_item(
          port, DataflowPushItem{
                    .tensors = *fields, .proposal = proposal, .where = where, .block = block});
    }
    return push_item(port, DataflowPushItem{.tensors = inputs,
                                            .proposal = proposal,
                                            .where = where,
                                            .block = block,
                                            .commit_allocation = block});
  }

  bool push(std::optional<std::string_view> input, const Sample& msgs, bool block,
            const char* where) override {
    DataflowInputPort& port = input_for_push(input, where);
    if (port.closed()) [[unlikely]] { // before the item is looked at, as GStreamer's named push
      return settle(port, {}, block, where);
    }
    check_attributes(msgs, where);
    if (const pipeline_internal::InputRouteProcessorPtr& route = input_route()) [[unlikely]] {
      // As the TensorList push: the Model's own checks make the forms of a frame (one Sample of
      // its tensors, a Sample per tensor, a Bundle of them) the one item. They pass on no
      // attributes: one Sample's are the item's; those of several are never merged.
      Sample checked = route->process_samples(msgs, where);
      if (msgs.size() == 1U) {
        checked.attributes = msgs.front().attributes;
      }
      DataflowInputPort::enforce_transferable(checked, where);
      return push_sample_item(port, checked, block, where);
    }
    DataflowInputPort::enforce_transferable(msgs, where);
    if (msgs.kind == SampleKind::Bundle) {
      // Core pushes a Bundle as one item per field, stopping at the first refusal
      // (RunCore::push_samples). An item the input does not take fails the call before the first
      // one is queued: of several, each is checked first.
      if (msgs.fields.size() > 1U) {
        std::optional<DataflowInputBinding> first;
        for (const Sample& field : msgs.fields) {
          (void)push_sample_item(port, field, block, where, &first);
        }
      }
      for (const Sample& field : msgs.fields) {
        if (!push_sample_item(port, field, block, where)) {
          return false;
        }
      }
      return true;
    }
    return push_sample_item(port, msgs, block, where);
  }

  bool push(std::optional<std::string_view> input, const std::vector<cv::Mat>& inputs, bool block,
            const char* where) override {
#if defined(SIMA_WITH_OPENCV)
    DataflowInputPort& port = input_for_push(input, where);
    if (port.closed()) [[unlikely]] { // before the item is looked at, as GStreamer's named push
      return settle(port, {}, block, where);
    }
    if (const pipeline_internal::InputRouteProcessorPtr& route = input_route()) [[unlikely]] {
      route->validate_images(inputs, where); // the Model's own refusal of images it does not take
    }
    // A CPU view of a Mat, whatever the Input's memory policy: the push copies it into the slot
    // (a device input's slot is the device memory), or wraps it into a host input when the Mat
    // owns its memory (its view's holder keeps a reference to it; a Mat over memory it does not
    // own keeps nothing alive). A Mat that is not continuous (a region of a larger Mat) is copied
    // first, as GStreamer's ingress copies it (InputStream::try_push): its rows then are the push's
    // whole storage.
    InputOptions view_options = port.input_options();
    view_options.memory_policy = pipeline_internal::legacy_input_memory_policy(
        pipeline_internal::InputMemoryTarget::SystemMemory);
    const auto view = [&](const cv::Mat& image) {
      return tensor_from_cv_mat(image.isContinuous() ? image : image.clone(), view_options, where);
    };
    if (port.config().model && !port.config().model->inputs.empty()) {
      // A Model of several inputs: a Mat for each, in the Model's order, checked as such a list of
      // tensors is (check_dataflow_packed_item).
      TensorList tensors;
      for (const cv::Mat& image : inputs) {
        tensors.push_back(view(image));
      }
      if (const pipeline_internal::InputRouteProcessorPtr& route = input_route()) {
        tensors = route->process_tensors(tensors, where).tensors;
      }
      // Copied unasked into a device input, as one Mat is (`may_wrap` below).
      const Stamp none;
      return push_item(port, DataflowPushItem{.tensors = tensors,
                                              .proposal = none,
                                              .where = where,
                                              .block = block,
                                              .may_wrap = false});
    }
    if (inputs.size() != 1U) {
      throw std::runtime_error(error_util::decorate_error(
          error_codes::kRuntimePull,
          std::string(where) +
              ": raw-image ingress supports exactly one cv::Mat per inference "
              "item, and this push has " +
              std::to_string(inputs.size()) +
              "; push several as a TensorList, one Tensor::from_cv_mat each"));
    }
    const cv::Mat& image = inputs.front();
    validate_public_input(image, port.config().input, stream_options_, where);
    const Tensor tensor = view(image);
    // A device input wraps no CPU view; there `may_wrap` false marks a cv::Mat, which GStreamer's
    // ingress copies into device memory without its CPU-tensor guard, an image or a CV_32F matrix
    // alike (it converts the Mat by the Input's memory policy).
    const bool may_wrap = !port.device() && (image.u != nullptr || !image.isContinuous());
    const Stamp none;
    return push_item(port, DataflowPushItem{.tensors = std::span<const Tensor>(&tensor, 1),
                                            .proposal = none,
                                            .where = where,
                                            .block = block,
                                            .may_wrap = may_wrap});
#else
    (void)input;
    (void)inputs;
    (void)block;
    throw std::runtime_error(std::string(where) + ": this build has no OpenCV");
#endif
  }

  bool push_holder(const std::shared_ptr<void>&, bool, const char* where) override {
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kPipelineShape, "a buffer holder",
                "it is a GStreamer buffer (push the Tensor or the Sample instead)"});
  }

  PullStatus pull(std::optional<std::string_view> output, int timeout_ms, Sample& out,
                  PullError* err) override {
    const std::size_t o = output_for_pull(output, err);
    if (o == kNoEndpoint) {
      return PullStatus::Error;
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (camera_output(o)) [[unlikely]] {
      return pull_camera(o, output, timeout_ms, err, &out, nullptr);
    }
#endif
    df::Message message;
    DataflowInputPort::Bound* bound = nullptr;
    Taken taken;
    const PullStatus status = take(o, output, timeout_ms, err, message, bound, taken);
    if (status != PullStatus::Ok) {
      return status;
    }
    if (taken.match) [[unlikely]] {
      out = matched_sample(o, taken, message);
    } else {
      const std::int64_t id = carried_frame_id(*bound, message);
      // The caller's list buffer is reused: Run::pull(int, Sample&, PullError*) with one Sample
      // allocates no list per pull.
      TensorList tensors = std::move(out.tensors);
      tensors.clear();
      out = item_sample(*bound, std::move(message), std::move(tensors));
      const bool in_tensor = restore(id, o, 0, !bound->binding.pulled, out.tensors, &out, taken);
      name_stream(o, out.tensors, &out);
      if (in_tensor) {
        out.kind = SampleKind::Tensor;
        out.tensor = std::move(out.tensors.front());
        out.tensors.clear();
      }
      // Of an Input's one Output, whose item a GStreamer pull reads from its buffer. Of several it
      // is the pushed Sample itself (restore).
      if (!bound->binding.pulled && !slots_[o].match && !ports_[slots_[o].port]->fan_out()) {
        out.caps_string = caps_[o].of(out.tensors);
        out.output_index = out.logical_output_index = out.route_slot = 0;
      }
    }
    if (taken.lost_attributes || taken.apart) [[unlikely]] {
      return refused_pull(output, out, err, !taken.lost_attributes);
    }
    count_pulled(taken);
    return PullStatus::Ok;
  }

  PullStatus pull(std::optional<std::string_view> output, int timeout_ms, TensorList& out,
                  PullError* err,
                  std::shared_ptr<const std::vector<std::string>>* branches) override {
    const std::size_t o = output_for_pull(output, err);
    if (o == kNoEndpoint) {
      return PullStatus::Error;
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (camera_output(o)) [[unlikely]] {
      return pull_camera(o, output, timeout_ms, err, nullptr, &out);
    }
#endif
    df::Message message;
    DataflowInputPort::Bound* bound = nullptr;
    Taken taken;
    const PullStatus status = take(o, output, timeout_ms, err, message, bound, taken);
    if (status != PullStatus::Ok) {
      return status;
    }
    if (taken.match) [[unlikely]] {
      out.clear();
      TensorList tensors; // a branch's
      const std::span<const df::Message> items = df::TimeMatch::items(message);
      for (std::size_t k = 0; k < items.size(); ++k) {
        branch_tensors(o, taken, k, items[k], tensors);
        check_together(taken, k, tensors.front());
        out.push_back(tensors.size() == 1U ? std::move(tensors.front())
                                           : record_of(std::move(tensors)));
      }
      if (branches) {
        *branches = taken.match->names;
      }
    } else {
      const std::int64_t id = carried_frame_id(*bound, message);
      item_tensors(*bound, std::move(message), out);
      restore(id, o, 0, !bound->binding.pulled, out, nullptr, taken);
      name_stream(o, out, nullptr);
    }
    if (taken.lost_attributes || taken.apart) [[unlikely]] {
      return refused_pull(output, out, err, !taken.lost_attributes);
    }
    count_pulled(taken);
    return PullStatus::Ok;
  }

  Tensor alloc(std::string_view input, const char* where) override {
    const std::string at = std::string(where) + "(\"" + std::string(input) + "\")";
    DataflowInputPort* port = find_input(input);
    if (!port) {
      throw std::runtime_error(error_util::decorate_error(
          error_codes::kRuntimePull,
          at + ": unknown input. Available inputs: " + dataflow_names_text(config_.input_names)));
    }
    return port->alloc(at);
  }

  std::shared_ptr<void> one_call(int& timeout_ms) override {
    if (!config_.single_call) {
      return nullptr;
    }
    const auto empty = [this] { return core_.inputs_enqueued == core_.outputs_pulled; };
    std::unique_lock<std::mutex> turn(call_mu_);
    if (!empty()) { // one item: every call begins here
      const std::int64_t start = dataflow_now_ns();
      Sample late;
      if (pull(std::nullopt, timeout_ms, late, nullptr) == PullStatus::Timeout) {
        error_util::throw_session_error(
            error_codes::kRuntimePull,
            "Run::run: timeout waiting for the output of an earlier call that timed out");
      }
      if (timeout_ms > 0) {
        const std::int64_t left = timeout_ms - (dataflow_now_ns() - start) / 1'000'000;
        timeout_ms = static_cast<int>(std::max<std::int64_t>(left, 0));
      }
    }
    lends_ = empty(); // a Run that ended with an item inside lends no more
    if (lends_) {
      lent_.clear();
    }
    turn.release();
    return {this, [this, empty](void*) {
              if (empty()) {
                lent_.clear();
              } // else the call failed with its item on its way: its memory is held for it
              lends_ = false;
              call_mu_.unlock();
            }};
  }

  void keepable(Sample& result, bool last) override {
    if (result.tensors.empty() || !result.tensors.front().storage) {
      return;
    }
    // The tensors of one pulled message share its slot.
    const std::shared_ptr<TensorBuffer> slot = result.tensors.front().storage;
    constexpr std::size_t kSmall = std::size_t{64} << 10U; // a copy is cheaper than the report
    const bool small = last && slot->size_bytes <= kSmall;
    // Of all the results that are lent at a time, the one pulled last saw a slot free beside the
    // others. So a later call always gets one: from a result that is being copied, at the latest.
    if (!small && free_results() > 0U) {
      return;
    }
    if (const auto own = dataflow_device::copy_of_slot(*slot, small)) {
      for (Tensor& tensor : result.tensors) {
        tensor.storage = tensor.storage == slot ? own : tensor.storage;
      }
    }
  }

  void preflight(const std::function<bool()>& push_seed, int timeout_ms,
                 const char* where) override {
    const auto failed = [where](const std::string& code, const std::string& detail) {
      error_util::throw_session_error(code.empty() ? std::string_view(error_codes::kRuntimePull)
                                                   : std::string_view(code),
                                      std::string(where) + ": preflight failed: " + detail);
    };
    if (!push_seed()) {
      failed({}, "the seed was not taken" +
                     (last_error().empty() ? std::string() : std::string(": ") + last_error()));
    }
    Sample out;
    PullError err;
    const PullStatus status = pull(std::nullopt, timeout_ms, out, &err);
    if (status != PullStatus::Ok) {
      failed(err.code, err.message.empty() ? std::string("no output from the seed") : err.message);
    }
    out = Sample{};
    // GStreamer's build pushes and pulls its seed below its Run: the Run counts neither.
    core_.inputs_enqueued.store(0, std::memory_order_relaxed);
    core_.inputs_pushed.store(0, std::memory_order_relaxed);
    core_.outputs_ready.store(0, std::memory_order_relaxed);
    preflight_ready_ = outputs_ready();
    core_.outputs_pulled.store(0, std::memory_order_relaxed);
    polls_.store(0, std::memory_order_relaxed);
    for (std::atomic<std::uint64_t>* sum : {&alloc_ns_, &copy_ns_, &publish_ns_, &pull_wait_ns_}) {
      sum->store(0, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lock(core_.latency_mu);
    core_.latency_count = 0;
    core_.latency_init = false;
    core_.latency_mean_ms = core_.latency_min_ms = core_.latency_max_ms = 0.0;
    core_.pull_timing_init = false;
    core_.output_timing_init = false;
  }

  // Every input of the Run (Run::close_input names none): each one's queued messages stay pullable,
  // then its Outputs are Closed.
  void close_input() override {
    for (const auto& port : ports_) {
      port->mark_closed();
    }
    for (const auto& port : ports_) {
      port->close_feed();
    }
    for (const auto& run : match_runs_) {
      if (run->combine) {
        run->combine->close();
      }
    }
  }

  // Called once: RunCore::stop runs it once, under its stop_mu.
  void stop() override {
    stopped_.store(true, std::memory_order_release);
    for (const auto& port : ports_) {
      port->wake();
    }
    trace_report();
    // Core's stream-stop budget, waited twice (RunCore::stop), shared by the
    // Sessions: each stop wakes what is parked in its own Session, so they run one after the other
    // against one deadline, and the ones that timed out once more against a second one.
    const auto budget = std::chrono::milliseconds(
        std::max(1, pipeline_internal::env_int("SIMA_PIPELINE_STREAM_STOP_TIMEOUT_MS", 2000)));
    auto deadline = std::chrono::steady_clock::now() + budget;
    std::vector<df::Session*> pending;
    for (const auto& port : ports_) {
      if (df::Session* const session = port->own_session()) {
        pending.push_back(session);
        if (!port->config().senders.empty() && port->closed()) {
          (void)session->drain(deadline); // what was pushed is sent: no pull waits for it
        }
      }
    }
    for (const auto& run : match_runs_) {
      df::Session* const session =
          run->combine ? run->combine->stop(std::chrono::steady_clock::now() + budget)
                       : run->session;
      if (session) {
        pending.push_back(session);
      }
    }
    for (int round = 0; round < 2 && !pending.empty(); ++round) {
      std::vector<df::Session*> timed_out;
      for (df::Session* session : pending) {
        const df::Status status = session->stop(deadline);
        if (!status) {
          continue;
        }
        if (status->code == df::ErrorCode::Timeout && round == 0) {
          timed_out.push_back(session);
          continue;
        }
        std::fprintf(stderr,
                     "[WARN] Run::stop: %s; the Dataflow session keeps its resources until the "
                     "calls inside it leave\n",
                     status->message);
      }
      pending = std::move(timed_out);
      deadline = std::chrono::steady_clock::now() + budget;
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    // Each component's Session: RtspSource sends TEARDOWN (at most 200 ms) and closes; DecodeOp
    // stops the codec and gives its slots back. The same budget, waited twice, from one deadline
    // for the whole Run: the components stop together (a thread each beside the first), so N
    // cameras close within the bound of one.
    // A pending camera's opener first: woken through its eventfd (an attempt in progress ends at
    // once; a plan in progress finishes) and joined, all of them together; then a component it
    // planned stops with the others.
    for (const std::unique_ptr<DataflowPendingCamera>& pending : pending_) {
      if (pending) {
        pending->request_close();
      }
    }
    std::vector<std::shared_ptr<DataflowCameraRun>> live;
    for (std::size_t k = 0; k < cameras_.size(); ++k) {
      if (pending_[k]) {
        pending_[k]->close();
        if (std::shared_ptr<DataflowCameraRun> planned = pending_[k]->run()) {
          live.push_back(std::move(planned));
        }
      } else if (cameras_[k]) {
        live.push_back(cameras_[k]);
      }
    }
    const auto first = std::chrono::steady_clock::now() + budget;
    const auto stop_camera = [first, budget](DataflowCameraRun& camera) {
      for (int round = 0; round < 2; ++round) {
        const df::Status status = camera.session->stop(round == 0 ? first : first + budget);
        if (!status) {
          break;
        }
        if (status->code != df::ErrorCode::Timeout || round == 1) {
          std::fprintf(stderr,
                       "[WARN] Run::stop: %s; the Dataflow session keeps its resources until the "
                       "calls inside it leave\n",
                       status->message);
          break;
        }
      }
    };
    std::vector<std::thread> stopping;
    try {
      stopping.reserve(live.size());
    } catch (const std::bad_alloc&) {
      // emplace_back below may then grow the vector; its failure is caught there
    }
    for (std::size_t k = 1; k < live.size(); ++k) {
      try {
        stopping.emplace_back([&stop_camera, &camera = *live[k]] { stop_camera(camera); });
      } catch (const std::exception&) {
        // No thread (or no room for one) to be had: this one in turn. Nothing leaves this loop
        // by an exception, so every started thread is joined below.
        stop_camera(*live[k]);
      }
    }
    if (!live.empty()) {
      stop_camera(*live.front());
    }
    for (std::thread& t : stopping) {
      t.join();
    }
#endif
  }

  bool running() const override {
    return !stopped_.load(std::memory_order_acquire);
  }

  // As GStreamer's Run answers them: the default input takes pushes until close_input or a stop;
  // the default output has something to pull until a stop, or until a pull found it closed and
  // drained.
  bool can_push() const override {
    return default_input_ != nullptr && !default_input_->closed() &&
           !stopped_.load(std::memory_order_acquire);
  }

  bool can_pull() const override {
    return default_output_ != kNoEndpoint && !stopped_.load(std::memory_order_acquire) &&
           !drained_[default_output_].load(std::memory_order_acquire);
  }

  std::vector<std::string> input_names() const override {
    return config_.input_names;
  }

  std::vector<std::string> output_names() const override {
    return config_.output_names;
  }

  std::string last_error() const override {
    const std::optional<PullError> error = last_error_detail();
    return error ? error->message : std::string{};
  }

  // What a pull or a push failed with; else what ended a video sender of an Input, or a camera that
  // no Output is behind, only video senders: no pull says it.
  std::optional<PullError> last_error_detail() const override {
    std::unique_lock<std::mutex> lock(error_mu_);
    std::optional<PullError> failed = last_error_;
    lock.unlock();
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    for (const auto& port : ports_) {
      const DataflowInputPort::Bound* const bound =
          failed || port->config().senders.empty() ? nullptr : port->bound();
      const auto error = bound ? bound->session.report().first_error : std::nullopt;
      if (error && pipeline_internal::map_dataflow_error(*error).status == PullStatus::Error) {
        failed = error_of(*error, dataflow_sender_where(bound->senders, *error, "Run"));
      }
    }
    for (std::size_t k = 0; k < cameras_.size() && !failed; ++k) {
      if (!config_.cameras[k]->outputs.empty() || config_.cameras[k]->matched) {
        continue;
      }
      if (const DataflowCameraRun* camera = camera_run(k)) {
        const std::optional<df::Error> error = camera->session->report().first_error;
        if (PullError why;
            error && camera_failure(*camera, *error, 0U, "Run", why) == PullStatus::Error) {
          failed = std::move(why);
        }
      } else if (pending_[k]) {
        failed = pending_[k]->failure();
      }
    }
#endif
    return failed;
  }

  // Every input's Feed and every link, summed: the Run's input statistics. push_count is the
  // pushes that returned true (settle's count), not the Feeds' published messages: a try_push
  // that a full DropIncoming link refused is published and dropped, and one that a dropping Feed
  // keeps at its flow limit's admission and replaces is accepted and never published
  // (FlowReport::refused). Both are in dropped_frames, and so is a try_push's frame refused whole
  // at a Feed's slot under DropIncoming (DataflowInputPort::drops_frames_at_slot), which the
  // runtime counts as that Feed's backpressure. The averages are those of the pushes that
  // returned true (each one's slot, its copy into the slot, its publish: DataflowPushTiming) and
  // of the pulls that returned an output (each one's wait from its call to its output). There is
  // no buffer to map, nothing is decoded, no pool grows and no caps renegotiate: those stay 0.
  InputStreamStats input_stats() const override {
    InputStreamStats out;
    out.push_count = core_.inputs_pushed.load(std::memory_order_relaxed);
    out.pull_count = core_.outputs_pulled.load(std::memory_order_relaxed);
    out.poll_count = polls_.load(std::memory_order_relaxed);
    for (const auto& port : ports_) {
      if (const std::optional<df::SessionReport> report = port->report()) {
        // The frames a try_push was refused at a Feed's slot are the policy's drops there.
        const bool slot_drops = port->drops_frames_at_slot();
        for (const df::FeedReport& feed : report->feeds) {
          out.push_failures += feed.push_failures;
          (slot_drops ? out.dropped_frames : out.push_failures) += feed.backpressure;
        }
        out.dropped_frames += frames_dropped(*port, *report);
      }
    }
    out.dropped_frames += dropped_in_combines();
    // A camera's frames are not counted here: GStreamer's dropped_frames is its application input
    // stream's (the buffers held back for a change of caps), so a camera, a camera merge and an
    // application Input joined into that merge (borrowed, no report of its own) read 0 there. The
    // frames a camera graph's depth-1 links replaced are its components' link rows (trace_report).
    const auto avg_us = [](const std::atomic<std::uint64_t>& total_ns, std::uint64_t count) {
      return count == 0U ? 0.0
                         : static_cast<double>(total_ns.load(std::memory_order_relaxed)) /
                               static_cast<double>(count) / 1000.0;
    };
    out.avg_alloc_us = avg_us(alloc_ns_, out.push_count);
    out.avg_copy_us = avg_us(copy_ns_, out.push_count);
    out.avg_push_us = avg_us(publish_ns_, out.push_count);
    out.avg_pull_wait_us = avg_us(pull_wait_ns_, out.pull_count);
    return out;
  }

  // Core's own count (settle) and, for each input whose dropped frames are read from its
  // Session's report (counts_frames_dropped), that reading: the same number, by the same
  // expression, that input_stats puts in dropped_frames.
  std::uint64_t inputs_dropped() const override {
    std::uint64_t dropped =
        core_.inputs_dropped.load(std::memory_order_relaxed) + dropped_in_combines();
    for (const auto& port : ports_) {
      if (!port->counts_frames_dropped()) {
        continue;
      }
      if (const std::optional<df::SessionReport> report = port->report()) {
        dropped += frames_dropped(*port, *report);
      }
    }
    return dropped;
  }

  // Whether a push into `port` counts what it gives the Outputs (settle). It does not beside a
  // match, where no push alone makes a result, nor into a merge of cameras.
  static bool counts_results(const DataflowInputPort& port) noexcept {
    return port.match_run() ? port.match_run()->matches.empty() : !port.borrowed();
  }

  // What the pushes count, and for every other Output what its Session's report says reached it.
  std::uint64_t outputs_ready() const override {
    std::uint64_t ready = core_.outputs_ready.load(std::memory_order_relaxed);
    for (std::size_t o = 0; o < config_.outputs.size(); ++o) {
      const OutputSlot& slot = slots_[o];
      const bool reported = slot.component != kNoEndpoint ||
                            (slot.match ? slot.match->combine || !slot.match->matches.empty()
                                        : !counts_results(*ports_[slot.port]));
      const auto [session, fetch] = reported ? results_of(o, /*pushed_too=*/true) : Results{};
      if (session) {
        for (const df::LinkReport& link : session->report().links) {
          ready += link.to_op == fetch ? link.stats.accepted : 0U;
        }
      }
    }
    return ready - preflight_ready_;
  }

  // An Input's own link to an Output drops on a push, which counts it (settle). Any other link's
  // drops, behind a Model, a camera or a match, are in the report of the Output's Session.
  std::uint64_t outputs_dropped() const override {
    std::uint64_t dropped = core_.outputs_dropped.load(std::memory_order_relaxed);
    for (std::size_t o = 0; o < config_.outputs.size(); ++o) {
      const auto [session, fetch] = config_.outputs[o].terminal_drop ? results_of(o) : Results{};
      if (session) {
        for (const df::LinkReport& link : session->report().links) {
          dropped += link.to_op == fetch ? messages_dropped(link) : 0U;
        }
      }
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    for (std::size_t k = 0; k < cameras_.size(); ++k) {
      const DataflowCameraRun* const camera = camera_run(k);
      if (camera && !camera->senders.empty() && camera->session) {
        dropped += dataflow_senders_dropped(camera->senders, camera->session->report(), true);
      }
    }
    for (const auto& port : ports_) { // not sent; what their links dropped, inputs_dropped has
      if (!port->config().senders.empty() && port->bound()) {
        const df::SessionReport report = port->bound()->session.report();
        dropped += dataflow_senders_dropped(port->bound()->senders, report, false);
        for (const df::LinkReport& link : report.links) {
          dropped += stopped_.load(std::memory_order_acquire) ? link.pending : 0U; // left there
        }
      }
    }
#endif
    return dropped;
  }

  bool sync() const override {
    return config_.sync;
  }

  std::vector<DataflowNodeTime> node_times() const override {
    std::vector<DataflowNodeTime> out;
    for (const auto& port : ports_) {
      if (const auto* const bound = port->borrowed() ? nullptr : port->bound()) {
        add_node_times(bound->session, bound->timed, out);
      }
    }
    for (const auto& run : match_runs_) {
      if (!run->combine || run->combine->started()) {
        add_node_times(*run->session, run->timed, out);
      }
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    for (std::size_t k = 0; k < cameras_.size(); ++k) {
      if (const DataflowCameraRun* const camera = camera_run(k); camera && camera->session) {
        add_node_times(*camera->session, camera->timed, out);
        if (camera->matched) {
          add_node_times(*camera->session, camera->matched->timed, out);
        }
      }
    }
#endif
    for (DataflowNodeTime& time : out) {
      time.node = config_.nodes[time.vertex].get();
    }
    return out;
  }

private:
  // The Session that gives output `o` its results, and its Fetch there; none while there is no
  // Session, or without `pushed_too` for an Output that an Input feeds itself.
  struct Results {
    const df::Session* session = nullptr;
    std::uint32_t fetch = 0;
  };
  Results results_of(std::size_t o, bool pushed_too = false) const {
    const OutputSlot& slot = slots_[o];
    if (slot.match) {
      const DataflowMatchRun& run = *slot.match;
      if (run.combine && !run.combine->started()) {
        return {};
      }
      const DataflowMatchRun::Fetched& fetched = run.outputs[slot.link];
      const bool pushed = fetched.match == DataflowMatchRun::kNoMatch && !fetched.times;
      return pushed && !pushed_too ? Results{} : Results{run.session, fetched.fetch.op};
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (slot.component != kNoEndpoint) {
      const DataflowCameraRun* const camera = camera_run(slot.component);
      return camera && camera->session
                 ? Results{&*camera->session, camera->fetches[slot.link].fetch}
                 : Results{};
    }
#endif
    const DataflowInputPort& port = *ports_[slot.port];
    const DataflowInputPort::Bound* const bound =
        pushed_too || port.config().routed() ? port.bound() : nullptr;
    return bound ? Results{&bound->session, bound->fetches[slot.link].op} : Results{};
  }

  // What take() knows of a message besides the message: when the pull began waiting for it, and
  // when its item was published.
  struct Taken {
    std::int64_t wait_start_ns = 0;
    std::int64_t published_ns = -1; ///< published_at; of a match, when its oldest item was captured
    const DataflowMatchRun::Match* match = nullptr; ///< the message is a match's Set
    std::size_t component = kNoEndpoint;            ///< the camera component of that match
    bool lost_attributes = false;                   ///< restore() did not find an item's
    std::int64_t combined_by = -1;                  ///< a Combine: its first item's number
    bool apart = false;                             ///< and another item has another one
  };

  // The items that found no partner in a Combine, or were replaced (DataflowCombine::dropped).
  std::uint64_t dropped_in_combines() const {
    std::uint64_t dropped = 0;
    for (const auto& run : match_runs_) {
      dropped += run->combine ? run->combine->dropped() : 0U;
    }
    return dropped;
  }

  void add_match_slots(DataflowMatchRun& run, std::size_t component = kNoEndpoint) {
    for (std::size_t k = 0; k < run.outputs.size(); ++k) {
      slots_[run.outputs[k].output] = OutputSlot{.link = k, .match = &run, .component = component};
    }
  }

  bool owned_output() const noexcept {
    return config_.run.output_memory == OutputMemory::Owned;
  }

  // A pulled message's tensors, by what its Input is bound to: an Output's of one Input, or an item
  // of a match.
  void item_tensors(const DataflowInputPort::Bound& bound, df::Message message,
                    TensorList& out) const {
    if (bound.device) [[unlikely]] {
      dataflow_device::pulled_tensors(bound.binding, streams_, owned_output(), std::move(message),
                                      out);
    } else {
      codec::fill_tensors(bound.binding, bound.has_wraps.load(std::memory_order_relaxed), streams_,
                          owned_output(), std::move(message), out);
    }
  }

  // The same as a Sample; `tensors` (empty) lends its buffer.
  Sample item_sample(const DataflowInputPort::Bound& bound, df::Message message,
                     TensorList tensors) const {
    // The pushed number, or of several inputs the Run's push counter, which the message carries,
    // unless its user word is the frame_id or the key of its attributes.
    const std::int64_t orig =
        bound.binding.frame_id_in_user ? -1 : DataflowInputPort::orig_input_seq(message);
    const bool input_seq = orig >= 0 && DataflowInputPort::is_input_seq(message);
    Sample out =
        bound.device
            ? dataflow_device::pulled_sample(bound.binding, streams_, owned_output(),
                                             std::move(message), std::move(tensors))
            : codec::make_sample(bound.binding, bound.has_wraps.load(std::memory_order_relaxed),
                                 streams_, owned_output(), std::move(message), std::move(tensors));
    if (orig >= 0) {
      out.orig_input_seq = orig;
      out.input_seq = input_seq ? orig : out.input_seq;
    }
    return out;
  }

  // Which Outputs (and which branch of a match) give the items of each Input: what says that an
  // item's attributes are no longer needed (DataflowAttributes.h).
  void add_attribute_readers() {
    for (std::size_t i = 0; i < config_.inputs.size(); ++i) {
      const auto add = [this, i](const std::vector<std::size_t>& outputs, std::size_t branch = 0) {
        for (const std::size_t o : outputs) {
          attributes_.add_reader(i, {o, branch});
        }
      };
      add(config_.inputs[i].outputs);
      for (const DataflowInputConfig::Results& model : config_.inputs[i].models) {
        add(model.outputs);
      }
      for (const DataflowMatchedConfig& matched : config_.matched) {
        for (const DataflowMatchConfig& match : matched.matches) {
          for (std::size_t k = 0; k < match.branches.size(); ++k) {
            // The result of a Model or of Nodes behind a match is an item of its first branch.
            if (!match.branches[k].of_camera() && match.branches[k].source == i &&
                (match.model_route.empty() || k == 0U)) {
              add(match.outputs, k);
            }
          }
        }
      }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
      for (std::size_t c = 0; c < config_.cameras.size(); ++c) {
        const auto& merge = config_.cameras[c]->merge;
        if (merge && std::ranges::count(merge->pushed_inputs, i) != 0) {
          std::vector<std::size_t> merged = config_.cameras[c]->outputs;
          std::erase_if(merged, [this, c](std::size_t o) { return own_chain(c, o).has_value(); });
          add(merged);
        }
      }
#endif
    }
  }

  // The frame_id a message carries, or the key of its facts in its place. `bound`: what reads
  // the message.
  static std::int64_t carried_frame_id(const DataflowInputPort::Bound& bound,
                                       const df::Message& message) {
    return codec::carried_frame_id(message.stamp(), bound.binding.frame_id_in_user);
  }

  // An item pulled from Output `o` (of a match: its branch), `id` its carried_frame_id: when that
  // is a key, puts what the item said back into its tensors and its Sample
  // (DataflowAttributes::Item). `passed`: they are what was pushed, not a stage's. Returns whether
  // it was pushed in a Sample's `tensor`.
  bool restore(std::int64_t id, std::size_t o, std::size_t branch, bool passed, TensorList& tensors,
               Sample* sample, Taken& taken) {
    if (!DataflowAttributes::is_key(id)) [[likely]] {
      return false;
    }
    std::optional<DataflowAttributes::Item> item = attributes_.find(id, {o, branch});
    if (!item) {
      taken.lost_attributes = true;
      return false;
    }
    const bool own = passed && item->own;
    const bool in_tensor = passed && item->in_tensor;
    std::move(*item).give(tensors, passed, sample);
    if (own && sample) { // the Sample's own words for the same facts
      codec::say_media(tensors.front().semantic, *sample);
    }
    return in_tensor;
  }

  // The stream_id that the link to Output `o` states, into what was pulled from it.
  void name_stream(std::size_t o, TensorList& tensors, Sample* sample) const {
    const std::string& name = config_.outputs[o].stream_id;
    if (name.empty()) [[likely]] {
      return;
    }
    auto envelope = std::make_shared<TensorEnvelope>(*tensors.front().envelope);
    envelope->stamp.stream_name = name;
    for (Tensor& tensor : tensors) {
      tensor.envelope = envelope;
    }
    if (sample) {
      sample->stream_id = name;
    }
  }

  // Item `k` of a match: of a Combine, whether its number is the first one's.
  static void check_together(Taken& taken, std::size_t k, const Tensor& item) {
    const CombinePolicy policy = taken.match->config->policy;
    if (policy == CombinePolicy::None) {
      return;
    }
    const Stamp& stamp = item.stamp();
    const std::int64_t number =
        policy == CombinePolicy::ByFrame ? stamp.frame_id : stamp.source_time.ns;
    taken.combined_by = k == 0U ? number : taken.combined_by;
    taken.apart = taken.apart || number != taken.combined_by;
  }

  // A pull whose item outlived its attributes: never an item without them, or with another's. Nor
  // a bundle of items that do not belong together.
  template <class Out>
  static PullStatus refused_pull(std::optional<std::string_view> output, Out& out, PullError* err,
                                 bool apart = false) {
    out = Out{};
    error_util::set_pull_error(
        err, error_codes::kRuntimePull,
        (output ? "Run::pull(\"" + std::string(*output) + "\")" : std::string("Run::pull")) +
            (apart ? std::string(": the items of this bundle are of different frames, an internal "
                                 "error of the Combine: stop the Run and report it")
                   : ": the attributes of this output's frame are gone: an Input keeps those of " +
                         std::to_string(DataflowAttributes::kMost) +
                         " frames beside what Queue nodes hold, and this one waited while more "
                         "were pushed. Pull every Output "
                         "that the Input feeds, or push without Sample::attributes, dts_ns, "
                         "duration_ns, caps_string and Semantic::preprocess, in Sample::tensors, "
                         "and tensors that "
                         "state the layout, quantization and colour space of the first. The next "
                         "pull goes on"));
    return PullStatus::Error;
  }

  // What branch `k` of a match gave (`item`), pulled from Output `o`: what a pull of its Input, its
  // camera or its Model gives.
  void branch_tensors(std::size_t o, Taken& taken, std::size_t k, df::Message item,
                      TensorList& out) {
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (const DataflowMatchConfig::Branch& branch = taken.match->config->branches[k];
        branch.of_camera()) {
      camera_item(*cameras_[taken.component], fetched_of(branch), std::move(item), nullptr, &out);
      return;
    }
#endif
    const std::int64_t id = carried_frame_id(*taken.match->bound[k], item);
    item_tensors(*taken.match->bound[k], std::move(item), out);
    restore(id, o, k, !taken.match->bound[k]->binding.pulled, out, nullptr, taken);
  }

  Sample branch_sample(std::size_t o, Taken& taken, std::size_t k, df::Message item) {
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (const DataflowMatchConfig::Branch& branch = taken.match->config->branches[k];
        branch.of_camera()) {
      Sample out;
      camera_item(*cameras_[taken.component], fetched_of(branch), std::move(item), &out, nullptr);
      return out;
    }
#endif
    const std::int64_t id = carried_frame_id(*taken.match->bound[k], item);
    Sample out = item_sample(*taken.match->bound[k], std::move(item), {});
    restore(id, o, k, !taken.match->bound[k]->binding.pulled, out.tensors, &out, taken);
    return out;
  }

  // A branch of several tensors (a Model's results) as one record Tensor: result["objects"]
  // ["boxes"], by the Model's names for its outputs when each has its own, else "0", "1".
  static Tensor record_of(TensorList tensors) {
    auto envelope = std::make_shared<TensorEnvelope>(*tensors.front().envelope);
    for (const Tensor& tensor : tensors) {
      envelope->names.push_back(tensor.route.name);
    }
    const std::set<std::string_view> names(envelope->names.begin(), envelope->names.end());
    if (names.size() != tensors.size() || names.contains("")) {
      for (std::size_t i = 0; i < tensors.size(); ++i) {
        envelope->names[i] = std::to_string(i);
      }
    }
    envelope->fields = std::move(tensors);
    Tensor out;
    out.envelope = std::move(envelope);
    return out;
  }

  // A match as a Sample: a Bundle of its branches, as GStreamer's join gives one, named by them.
  // Each branch keeps its own attributes; the Bundle has none (they are never merged).
  Sample matched_sample(std::size_t o, Taken& taken, const df::Message& set) {
    Sample out;
    out.kind = SampleKind::Bundle;
    out.owned = owned_output();
    const std::span<const df::Message> items = df::TimeMatch::items(set);
    for (std::size_t k = 0; k < items.size(); ++k) {
      Sample& field = out.fields.emplace_back(branch_sample(o, taken, k, items[k]));
      check_together(taken, k, field.tensors.front());
      field.stream_label = (*taken.match->names)[k];
      field.port_name = (*taken.match->names)[k];
      const DataflowMatchConfig::Branch& branch = taken.match->config->branches[k];
      if (!taken.match->config->in_turn() || branch.from != DataflowMatchConfig::From::Input) {
        continue;
      }
      // Of a Combine, what was pushed: in the form it was pushed in, from the Input by its name.
      const DataflowInputPort& port = *ports_[branch.source];
      if (!port.config().names.empty()) {
        field.port_name = port.config().names.front();
      }
      if (field.tensors.size() == 1U && port.tensor_samples.load(std::memory_order_relaxed)) {
        field.kind = SampleKind::Tensor;
        field.tensor = std::move(field.tensors.front());
        field.tensors.clear();
      }
    }
    Stamp stamp;
    codec::core_stamp(set.stamp(), streams_, stamp);
    pipeline_internal::apply_pulled_stamp(stamp, out);
    if (DataflowAttributes::is_key(set.stamp().frame_id)) {
      out.frame_id = out.fields.front().frame_id; // a match has its first branch's frame_id
    }
    out.dts_ns = out.fields.front().dts_ns;
    out.duration_ns = out.fields.front().duration_ns;
    const std::int64_t number = DataflowInputPort::orig_input_seq(set);
    out.orig_input_seq = number >= 0 ? number : out.fields.front().orig_input_seq;
    if (taken.match->config->policy != CombinePolicy::None) {
      // A Combine's sample says what its first branch says, as the sample of GStreamer's join.
      const Sample& first = out.fields.front();
      out.stream_id = first.stream_id;
      out.frame_id = first.frame_id;
      out.pts_ns = first.pts_ns;
      out.input_seq = first.input_seq;
      out.orig_input_seq = first.orig_input_seq;
    }
    return out;
  }

  // The Graph's own checks of what is pushed into it (a Model's input checks: the build keeps
  // them in the Run's core, where GStreamer's Run keeps them); null on every other Run.
  const pipeline_internal::InputRouteProcessorPtr& input_route() const noexcept {
    return core_.pipeline.input_route_processor;
  }

  DataflowInputPort* find_input(std::string_view name) const {
    for (const auto& port : ports_) {
      const std::vector<std::string>& names = port->config().names;
      if (std::find(names.begin(), names.end(), name) != names.end()) {
        return port.get();
      }
    }
    return nullptr;
  }

  // The input a push names, or the Run's only one for the unnamed push: GStreamer's checks and
  // texts (named_input_endpoint_or_throw; RunCore::push_samples).
  DataflowInputPort& input_for_push(std::optional<std::string_view> input,
                                    const char* where) const {
    if (!input) {
      if (default_input_) {
        return *default_input_;
      }
      throw std::runtime_error(error_util::decorate_error(
          error_codes::kRuntimePull,
          "Run::push: graph has no unambiguous default input; use push(name, ...). Available "
          "inputs: " +
              dataflow_names_text(config_.input_names)));
    }
    if (input->empty()) {
      throw std::runtime_error(error_util::decorate_error(
          error_codes::kRuntimePull, std::string(where) + ": input name is empty"));
    }
    if (DataflowInputPort* port = find_input(*input)) {
      return *port;
    }
    throw std::runtime_error(error_util::decorate_error(
        error_codes::kRuntimePull,
        "Run::push(\"" + std::string(*input) +
            "\"): unknown input. Available inputs: " + dataflow_names_text(config_.input_names)));
  }

  // Every pushed item's attributes, before the first item is queued: a refused push leaves nothing
  // behind, as GStreamer's (validate_public_input).
  static void check_attributes(const Sample& msgs, const char* where) {
    validate_sample_attributes(msgs, where);
    for (const Sample& field : msgs.fields) {
      check_attributes(field, where);
    }
  }

  // One item of a Sample push: its tensors (one, or several as a record) and its identity.
  // `check`: only what refuses an item (DataflowPushItem::check).
  bool push_sample_item(DataflowInputPort& port, const Sample& item, bool block, const char* where,
                        std::optional<DataflowInputBinding>* check = nullptr) {
    const Stamp proposal = pipeline_internal::stamp_from_sample(item);
    // What GStreamer's graph ingress keeps as orig_input_seq without counting the push: a pushed
    // orig_input_seq, else a pushed input_seq (stamp_public_graph_ingress_sample).
    const std::int64_t pushed_seq = item.orig_input_seq >= 0 ? item.orig_input_seq
                                    : item.input_seq >= 0    ? item.input_seq
                                                             : -1;
    DataflowPushItem pushed{.proposal = proposal,
                            .where = where,
                            .block = block || check != nullptr, // a check asks for no room
                            .pushed_seq = pushed_seq,
                            .sample = &item,
                            .check = check};
    if (sample_has_tensor_list(item)) {
      pushed.tensors = item.tensors;
    } else if (item.tensor.has_value()) {
      pushed.tensors = std::span<const Tensor>(&*item.tensor, 1);
    } else {
      throw_input_shape(std::string(where) + ": the Sample carries no tensor");
    }
    std::optional<Tensor> named;
    if (const auto format = dataflow_sample_format(item, pushed.tensors)) {
      const DataflowInputPort::Bound* const bound = port.bound();
      const DataflowInputBinding* const binding = bound             ? &bound->binding
                                                  : check && *check ? &**check
                                                                    : nullptr;
      const DataflowInputConfig& input = port.config();
      const std::string built =
          input.model && input.model->frame_input
              ? input.model->frame_format
              : dataflow_frame_format(input.input, binding ? *binding : DataflowInputBinding{});
      const char* const given = pipeline_internal::pixel_format_token(*format);
      if (!built.empty() && built != given) {
        throw_input_shape(
            std::string(where) + ": " + given +
            " frames (the Sample's format) where the Run reads " + built + " frames: push " +
            built + " frames, or build a Run for " + given +
            " frames (a Model in a Graph: set its preprocess.color_convert.input_format to " +
            given + ")");
      }
      if (built.empty() && !binding) { // the first item binds the input: with its format
        named = pushed.tensors.front();
        named->semantic.image = ImageSpec{*format, ""};
        pushed.tensors = std::span<const Tensor>(&*named, 1);
      }
    }
    return push_item(port, pushed);
  }

  // One item into `port`, with what the runtime's message has no room for (DataflowAttributes).
  bool push_item(DataflowInputPort& port, DataflowPushItem pushed) {
    if (!admit(port, pushed)) {
      return settle(port, {}, pushed.block, pushed.where);
    }
    // A Combine keeps that itself; of a sender nobody pulls.
    if (pushed.check || (port.match_run() && port.match_run()->combine) ||
        !port.config().senders.empty()) {
      return publish_item(port, pushed);
    }
    const bool stage = port.config().node || port.config().model != nullptr;
    // What the tensors say of themselves, unless a pull says it already. (An item that finds its
    // Input not bound yet may not be the one that binds it.)
    const DataflowInputPort::Bound* const bound = port.bound();
    const bool own = !stage && (!bound || !dataflow_says_bound(bound->binding, pushed.tensors));
    std::optional<DataflowAttributes::Item> item = DataflowAttributes::Item::of(
        pushed.tensors, pushed.sample, port.fan_out(), own, port.numbers_apart(pushed));
    if (pushed.geometry) [[unlikely]] {
      DataflowAttributes::Item::hold(item, pushed.geometry, pushed.pushed_seq);
    }
    const bool in_tensor =
        port.fan_out() && pushed.sample && pushed.sample->kind == SampleKind::Tensor;
    if (!item && !in_tensor) [[likely]] {
      return publish_item(port, pushed);
    }
    if (!item) {
      item.emplace(); // the rest of what a pull gives is what it gives without
    }
    item->in_tensor = in_tensor;
    item->frame_id = codec::proposed_frame_id(pushed.proposal, stage);
    pushed.key = attributes_.keep(port.index(), std::move(*item));
    try {
      if (publish_item(port, pushed)) {
        return true;
      }
    } catch (...) {
      attributes_.forget(pushed.key);
      throw;
    }
    attributes_.forget(pushed.key); // no link took it
    return false;
  }

  // What an item is asked, and what an input learns of its first one, before anything is kept of
  // it. False: the input is closed.
  bool admit(DataflowInputPort& port, DataflowPushItem& item) {
    if (DataflowMatchRun* const match = port.match_run()) [[unlikely]] {
      if (!match->combine) {
        match->check_item(item, port);
      }
      DataflowMatchRun::check_one_tensor(item.tensors, port.config(), item.where);
      DataflowMatchRun::check_frame_size(item.tensors.front(), port.config(), item.where);
      DataflowMatchRun::check_geometry(item.tensors, port.config(), item.where);
    }
    if (port.unplanned()) [[unlikely]] {
      if (port.closed() || stopped_.load(std::memory_order_acquire)) {
        return false;
      }
      port.plan_first(config_.inputs[port.index()], item.tensors, item.where);
    }
    if (DataflowDecodeGeometries* const geometries = port.config().geometries.get()) [[unlikely]] {
      item.geometry = geometries->find(item.tensors, item.where);
      if (item.pushed_seq < 0 && !item.check && config_.inputs.size() > 1U) {
        // The Run's push count, which its messages carry (DataflowPortContext::run_seq).
        item.pushed_seq =
            static_cast<std::int64_t>(run_seq_.fetch_add(1, std::memory_order_relaxed));
      }
    }
    return true;
  }

  // One item into `port` (DataflowInputPort::push, inlined here once; a device input's is
  // device_push), and its outcome.
  bool publish_item(DataflowInputPort& port, const DataflowPushItem& item) {
    DataflowMatchRun* const match = port.match_run();
    const bool combined = match && match->combine;
    const DataflowPushOutcome outcome = combined        ? port.push_combined(item)
                                        : port.device() ? device_push(port, item)
                                                        : port.push(item);
    if (item.check) [[unlikely]] {
      if (combined) {
        match->check_item(item, port);
      }
      return true;
    }
    return settle(port, outcome, item.block, item.where);
  }

  // A device input's push. Its slot is device memory under a write epoch that the publish
  // ends; an end that fails (FR16, Unretired) published nothing and quarantined the slot: the
  // Run's terminal error, as a pull's is, latched here before settle throws it.
  [[gnu::noinline, gnu::cold]] DataflowPushOutcome device_push(DataflowInputPort& port,
                                                               const DataflowPushItem& item) {
    DataflowPushItem pushed = item;
    if ((pushed.lent = lends_ && !item.check)) {
      for (const Tensor& tensor : item.tensors) {
        lent_.push_back(tensor.storage);
      }
    }
    DataflowPushOutcome outcome = dataflow_device::push(port, pushed);
    if (const df::Error* error = df::failure(outcome.answer);
        error && error->code == df::ErrorCode::Unretired) {
      std::lock_guard<std::mutex> lock(error_mu_);
      last_error_ = error_of(*error, item.where);
    }
    return outcome;
  }

  static PullError error_of(const df::Error& error, const std::string& where) {
    PullError out;
    out.code = pipeline_internal::map_dataflow_error(error).code;
    out.message = pipeline_internal::dataflow_error_text(error, where);
    out.report = error_util::make_report(out.code, out.message);
    return out;
  }

  // What a port answered a push, as Core returns and counts it (push_verdict): the one place the
  // Run's push counters change.
  bool settle(const DataflowInputPort& port, const DataflowPushOutcome& outcome, bool block,
              const char* where) {
    const PushVerdict v = push_verdict(
        outcome, PushPolicy{block, port.lossy_block(), port.fan_out(), config_.link_policy});
    if (!v.accepted && (port.closed() || stopped_.load(std::memory_order_acquire))) {
      // Run::last_error says why, as on GStreamer, whose stop closes the input first:
      // "Run::push: input is closed".
      core_.push_refused_after_close.store(true, std::memory_order_relaxed);
    }
    if (v.error) {
      pipeline_internal::throw_dataflow_error(*df::failure(outcome.answer), where, {},
                                              pipeline_internal::DataflowErrorSite::Running);
    }
    if (v.accepted) {
      core_.inputs_enqueued.fetch_add(1, std::memory_order_relaxed);
      core_.inputs_pushed.fetch_add(1, std::memory_order_relaxed);
      if (counts_results(port) && port.config().senders.empty()) { // a sender gives none
        core_.outputs_ready.fetch_add(v.outputs_ready, std::memory_order_relaxed);
      }
      const DataflowPushTiming& t = outcome.timing;
      alloc_ns_.fetch_add(static_cast<std::uint64_t>(t.alloc_ns), std::memory_order_relaxed);
      copy_ns_.fetch_add(static_cast<std::uint64_t>(t.copy_ns), std::memory_order_relaxed);
      publish_ns_.fetch_add(static_cast<std::uint64_t>(t.publish_ns), std::memory_order_relaxed);
    }
    // An input whose dropped frames are read from its Session's report is read where the
    // counter is read (inputs_dropped): an eviction a push was answered with is one of them.
    if (v.inputs_dropped != 0U && !port.counts_frames_dropped()) {
      core_.inputs_dropped.fetch_add(v.inputs_dropped, std::memory_order_relaxed);
    }
    if (v.outputs_dropped != 0U) {
      core_.outputs_dropped.fetch_add(v.outputs_dropped, std::memory_order_relaxed);
    }
    return v.accepted;
  }

  // error_util::set_pull_error(err, "", ""), without building its arguments: no code, no message,
  // no report.
  static void clear_pull_error(PullError* err) {
    if (err) {
      err->code.clear();
      err->message.clear();
      err->report.reset();
    }
  }

  // A pull that found nothing in time. pull(0) is a non-blocking poll and leaves the error empty,
  // as GStreamer's Run does (RunCore::pull): pull_samples() drains with it, and "nothing
  // more right now" must not read as a stall (unit_run_api_matrix_test's poll contract).
  // `reason`: what is known of it, for the text.
  static PullStatus timed_out(int timeout_ms, const std::string& where, PullError* err,
                              const std::string& reason = {}) {
    if (timeout_ms != 0) {
      error_util::set_pull_error(err, error_codes::kRuntimePull,
                                 where + ": timeout waiting for output" +
                                     (reason.empty() ? reason : ": " + reason));
    }
    return PullStatus::Timeout;
  }

  // A pull that found output `o` closed and drained. A Run that a failed call ended (RunCore's
  // terminal error: a deprecated form called on this backend) gives that error to every pull, as
  // GStreamer's Run gives its terminal error; a Run the application closed or stopped is Closed.
  // `reason`: what ended the output, for the text.
  PullStatus closed(std::size_t o, const std::string& where, PullError* err,
                    const std::string& reason = {}) {
    drained_[o].store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(core_.error_mu);
      if (core_.terminal_error_detail) {
        if (err) {
          *err = *core_.terminal_error_detail;
        }
        return PullStatus::Error;
      }
    }
    error_util::set_pull_error(err, error_codes::kRuntimePull,
                               where + ": stream closed" +
                                   (reason.empty() ? reason : ": " + reason));
    return PullStatus::Closed;
  }

  // The output a pull names, or the Run's only one for the unnamed pull; kNoEndpoint with the
  // error set (GStreamer's texts: RunCore::pull, RunCore::pull_named_output).
  std::size_t output_for_pull(std::optional<std::string_view> output, PullError* err) const {
    clear_pull_error(err);
    if (!output) {
      if (default_output_ == kNoEndpoint) {
        error_util::set_pull_error(
            err, error_codes::kRuntimePull,
            config_.outputs.empty()
                ? "Run::pull: this graph has no Output, only video senders: there is nothing to "
                  "pull"
                : "Run::pull: graph has no unambiguous default output; use pull(name, ...). "
                  "Available outputs: " +
                      dataflow_names_text(config_.output_names));
      }
      return default_output_;
    }
    if (output->empty()) {
      error_util::set_pull_error(err, error_codes::kRuntimePull,
                                 "Run::pull(name): output name is empty");
      return kNoEndpoint;
    }
    for (std::size_t o = 0; o < config_.outputs.size(); ++o) {
      const std::vector<std::string>& names = config_.outputs[o].names;
      if (std::find(names.begin(), names.end(), *output) != names.end()) {
        return o;
      }
    }
    error_util::set_pull_error(
        err, error_codes::kRuntimePull,
        "Run::pull(\"" + std::string(*output) +
            "\"): unknown output. Available outputs: " + dataflow_names_text(config_.output_names));
    return kNoEndpoint;
  }

  // The next message of output `o` and the bound input it came through (null: `taken.match`), or
  // why there is none (both pull verbs). The call's name (`output`: as the pull names it) for
  // messages is built only when a message needs it.
  PullStatus take(std::size_t o, std::optional<std::string_view> output, int timeout_ms,
                  PullError* err, df::Message& message, DataflowInputPort::Bound*& bound,
                  Taken& taken) {
    const auto where = [&output] {
      return output ? "Run::pull(\"" + std::string(*output) + "\")" : std::string("Run::pull");
    };
    const OutputSlot slot = slots_[o];
    polls_.fetch_add(1, std::memory_order_relaxed);
    const df::Deadline deadline = deadline_after(timeout_ms);
    if (slot.match) [[unlikely]] {
      return take_match(o, slot, timeout_ms, deadline, where, err, message, bound, taken);
    }
    DataflowInputPort* const port = ports_[slot.port].get();
    bound = port->wait_bound(deadline);
    if (!bound) {
      // Nothing was pushed into its input yet: a pull waits for that first push in Core.
      if (stopped_.load(std::memory_order_acquire) || port->closed()) {
        return closed(o, where(), err);
      }
      return timed_out(timeout_ms, where(), err);
    }

    taken.wait_start_ns = dataflow_now_ns();
    df::Result<df::Message> pulled = DataflowInputPort::pull(*bound, slot.link, deadline);
    if (const df::Error* error = df::failure(pulled)) {
      return no_message(
          *error, o, timeout_ms, where(), err, [port] { return port->report(); }, {}, bound->timed);
    }
    message = std::get<df::Message>(std::move(pulled));
    taken.published_ns =
        published_at(port->publish_times(), port->publish_key(message.stamp()), message.stamp());
    return PullStatus::Ok;
  }

  // The next match of an Output: its Set; or, of an Input with Models, of such a Model or of a
  // Model behind a match, its item (`bound`: what reads it).
  template <class Where>
  PullStatus take_match(std::size_t o, const OutputSlot& slot, int timeout_ms,
                        df::Deadline deadline, const Where& where, PullError* err,
                        df::Message& message, DataflowInputPort::Bound*& bound, Taken& taken) {
    DataflowMatchRun& run = *slot.match;
    if (run.combine && !run.combine->wait_started(deadline)) {
      const auto code = stopped_.load(std::memory_order_acquire) || ports_.front()->closed()
                            ? df::ErrorCode::Closed
                            : df::ErrorCode::Timeout;
      return no_match(df::make_error(code, df::Phase::Process, ""), o, timeout_ms, where(), err);
    }
    const DataflowMatchRun::Fetched& fetched = run.outputs[slot.link];
    taken.wait_start_ns = dataflow_now_ns();
    df::Result<df::Message> pulled = run.session->pull(fetched.fetch, deadline);
    bound = fetched.bound;
    const bool matched = fetched.match != DataflowMatchRun::kNoMatch;
    if (const df::Error* error = df::failure(pulled)) {
      return !matched ? no_message(
                            *error, o, timeout_ms, where(), err, [&] { return own_pools(slot); },
                            {}, run.timed)
                      : no_match(*error, o, timeout_ms, where(), err);
    }
    message = std::get<df::Message>(std::move(pulled));
    if (!bound) {
      taken.match = &run.matches[fetched.match];
      taken.component = slot.component;
    }
    const df::Stamp& stamp = message.stamp();
    if (!matched || fetched.times) {
      taken.published_ns = published_at(fetched.times, stamp.seq, stamp);
    } else {
      const DataflowMatchConfig& match = *run.matches[fetched.match].config;
      const auto pushed = std::ranges::find(match.branches, DataflowMatchConfig::From::Input,
                                            &DataflowMatchConfig::Branch::from);
      const df::TimePoint& captured =
          match.in_turn() && pushed != match.branches.end()
              ? df::TimeMatch::items(message)[pushed - match.branches.begin()].stamp().publish_time
              : stamp.source_time;
      taken.published_ns = captured.clock == df::ClockId::Monotonic ? captured.ns : -1;
    }
    return PullStatus::Ok;
  }

  // What a pull of a match answers when its Session gave `error`: why nothing matched in time, and
  // which branch's end ended it (a camera's: with the camera's own error); or which node failed.
  PullStatus no_match(const df::Error& error, std::size_t o, int timeout_ms, std::string where,
                      PullError* err) {
    const OutputSlot& slot = slots_[o];
    const DataflowMatchRun& run = *slot.match;
    if (run.combine) {
      return no_message(
          error, o, timeout_ms, where, err, [&] { return own_pools(slot); },
          run.combine->text(error.code == df::ErrorCode::Closed), run.timed);
    }
    const DataflowMatchRun::Fetched& fetched = run.outputs[slot.link];
    const DataflowMatchRun::Match& match = run.matches[fetched.match];
    PullStatus status = pipeline_internal::map_dataflow_error(error).status;
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (slot.component != kNoEndpoint) {
      const DataflowCameraRun& camera = *cameras_[slot.component];
      std::uint32_t of = DataflowCameraRun::kMerged; // the camera whose operator the error names
      for (std::uint32_t k = 0; k < camera.cameras.size(); ++k) {
        if (error.op == camera.cameras[k].source || error.op == camera.cameras[k].decoder) {
          of = k;
        }
      }
      PullError failed;
      status = camera_failure(camera, error, of, at_node(error, run.timed, where), failed);
      if (status == PullStatus::Error) {
        return camera_failed(std::move(failed), err);
      }
    }
#endif
    std::string reason;
    if (status == PullStatus::Timeout && timeout_ms != 0) {
      reason = match.config->in_turn() ? "" : run.timeout_reason(fetched, timeout_ms);
    } else if (status == PullStatus::Closed) {
      if (const DataflowMatchConfig::Branch* ended = run.ended_branch(match)) {
#if defined(SIMANEAT_DATAFLOW_CAMERA)
        if (ended->of_camera()) {
          // A stop closes the cameras too: only an end from before it is the camera's.
          return stopped_.load(std::memory_order_acquire) &&
                         !output_ended_[o].load(std::memory_order_acquire)
                     ? closed(o, where, err)
                     : first_end_answer(o, where, err, ended);
        }
#endif
        reason = "\"" + ended->name + "\" was closed";
      }
    }
    return no_message(
        error, o, timeout_ms, where, err, [&] { return own_pools(slot); }, reason, run.timed);
  }

  // `where` and the node whose kernel gave `error`, one of `timed`, its Session's.
  std::string at_node(const df::Error& error, std::span<const DataflowTimedOp> timed,
                      std::string where) const {
    if (const auto at = std::ranges::find(timed, error.op, &DataflowTimedOp::op);
        at != timed.end()) {
      where += ": node " + config_.nodes[at->vertex]->kind();
    }
    return where;
  }

  // The report of a match's Session, without the pools of its cameras and their decoders: those are
  // full while the camera runs, whatever the application holds.
  std::optional<df::SessionReport> own_pools(const OutputSlot& slot) const {
    if (slot.match->combine && !slot.match->combine->started()) {
      return std::nullopt;
    }
    df::SessionReport report = slot.match->session->report();
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    if (slot.component != kNoEndpoint) {
      std::erase_if(
          report.pools, [&cameras = cameras_[slot.component]->cameras](const df::PoolReport& pool) {
            return std::any_of(cameras.begin(), cameras.end(), [&pool](const auto& camera) {
              return pool.op == camera.source || pool.op == camera.decoder;
            });
          });
    }
#endif
    return report;
  }

  // What a pull of output `o` answers when its Session gave `error` and no message. `report` reads
  // the output's Session's; `reason`: what a match knows of it; `timed`: that Session's operators.
  template <class Report>
  PullStatus no_message(const df::Error& error, std::size_t o, int timeout_ms,
                        const std::string& where, PullError* err, const Report& report,
                        const std::string& reason, std::span<const DataflowTimedOp> timed) {
    const pipeline_internal::DataflowErrorMapping mapping =
        pipeline_internal::map_dataflow_error(error);
    if (mapping.status == PullStatus::Timeout) {
      if (timeout_ms != 0) {
        if (const std::string held = held_outputs(report()); !held.empty()) {
          // The application holds every output the route can publish into: GStreamer's answer
          // when its zero-copy loan credits run out. The Run goes on; a release lets the route
          // publish again.
          error_util::set_pull_error(err, error_codes::kRuntimePull,
                                     where + ": zero-copy output loan credits exhausted: " + held +
                                         "; release older zero-copy outputs and retry");
          return PullStatus::Timeout;
        }
      }
      return timed_out(timeout_ms, where, err, reason);
    }
    if (mapping.status == PullStatus::Closed) {
      const PullStatus status = closed(o, where, err, reason);
      // Closed and drained after close_input: a Run of one output stops itself, as the GStreamer
      // Run does at its end of stream (RunCore::pull). With several outputs the others
      // may still hold messages; GStreamer's graph path does not stop at a closed output either.
      if (config_.outputs.size() == 1U && !ports_.empty() && ports_.front()->closed() &&
          !stopped_.load(std::memory_order_acquire)) {
        core_.stop();
      }
      return status;
    }
    const std::string text =
        pipeline_internal::dataflow_error_text(error, at_node(error, timed, where));
    error_util::set_pull_error(err, mapping.code, text,
                               error_util::make_report(mapping.code, text));
    if (mapping.terminal) {
      std::lock_guard<std::mutex> lock(error_mu_);
      PullError latched;
      latched.code = mapping.code;
      latched.message = text;
      latched.report = error_util::make_report(mapping.code, text);
      last_error_ = std::move(latched);
    }
    return PullStatus::Error;
  }

  // Why a pull found nothing in time when the application is the reason: it holds every slot of
  // a pool of the input's Session (the pulled zero-copy outputs it has not released), so the
  // route cannot publish another output. Empty otherwise. Cold: read at a timeout only.
  static std::string held_outputs(const std::optional<df::SessionReport>& report) {
    if (!report) {
      return {};
    }
    for (const df::PoolReport& pool : report->pools) {
      std::uint64_t in_matches = 0; // of its slots, those a match keeps until they have a partner
      for (const df::LinkReport& link : report->links) {
        for (const df::MatchInputReport& row : report->matches) {
          if (link.from_op == pool.op && link.to_op == row.op && link.to_port == row.input) {
            in_matches += row.held;
          }
        }
      }
      if (pool.capacity > 0U && pool.in_flight >= pool.capacity && pool.retained > in_matches) {
        return "the application holds " + std::to_string(pool.retained - in_matches) + " of the " +
               std::to_string(pool.capacity) + " output buffers of this Run";
      }
    }
    return {};
  }

  // The free slots of the pool that the one Output of a Run of one Input is given messages from.
  std::uint64_t free_results() const {
    const std::optional<df::SessionReport> report = ports_.front()->report();
    if (report && !report->fetches.empty()) {
      const auto link =
          std::ranges::find(report->links, report->fetches.front().op, &df::LinkReport::to_op);
      for (const df::PoolReport& pool : report->pools) {
        if (link != report->links.end() && pool.op == link->from_op &&
            pool.port == link->from_port) {
          return pool.capacity - std::min(pool.in_flight, pool.capacity);
        }
      }
    }
    return 0;
  }

  // The instant the item behind a pulled message was published into its input: a model route's
  // kept instant (`times`, by `key`: the seq the route's last operator stamped, or the input's own
  // frame number, DataflowInputPort::publish_key), or the message's own publish_time (the Feed's
  // steady_clock instant, for an Input that feeds its Output directly). -1 when it is not known.
  static std::int64_t published_at(const DataflowPublishTimes* times, std::uint64_t key,
                                   const df::Stamp& stamp) {
    if (times) {
      return times->at(key).value_or(-1);
    }
    return stamp.publish_time.clock == df::ClockId::Monotonic && stamp.publish_time.ns > 0
               ? stamp.publish_time.ns
               : -1;
  }

  // An output the pull obtained, as GStreamer's Run records one (RunCore's counters and latency
  // fields, the latter under latency_mu): the pull count; the output's latency from its item's
  // publish to now, the pull's own instant, into RunStats and, inside a measurement,
  // MeasureReport::end_to_end; the time of the pull (the run-lifetime throughput); the pull's wait
  // (InputStreamStats::avg_pull_wait_us); and on a Run GStreamer builds as one pipeline segment
  // the gap from the previous output (MeasureReport::frame_gap). One clock read.
  void count_pulled(const Taken& taken) {
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    const std::int64_t now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    core_.outputs_pulled.fetch_add(1, std::memory_order_relaxed);
    pull_wait_ns_.fetch_add(static_cast<std::uint64_t>(now_ns - taken.wait_start_ns),
                            std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(core_.latency_mu);
    if (taken.published_ns >= 0) {
      const double ms = static_cast<double>(now_ns - taken.published_ns) / 1e6;
      ++core_.latency_count;
      if (!core_.latency_init) {
        core_.latency_mean_ms = core_.latency_min_ms = core_.latency_max_ms = ms;
        core_.latency_init = true;
      } else {
        core_.latency_mean_ms +=
            (ms - core_.latency_mean_ms) / static_cast<double>(core_.latency_count);
        core_.latency_min_ms = std::min(core_.latency_min_ms, ms);
        core_.latency_max_ms = std::max(core_.latency_max_ms, ms);
      }
      if (core_.measurement_active) {
        core_.measurement_latencies_ms.push_back(ms);
      }
    }
    if (!core_.pull_timing_init) {
      core_.first_pull_at = now;
      core_.pull_timing_init = true;
    }
    core_.last_pull_at = now;
    if (config_.graph_run) {
      return;
    }
    if (!core_.output_timing_init) {
      core_.first_output_at = now;
      core_.output_timing_init = true;
    }
    core_.last_output_at = now;
    if (core_.measurement_active) {
      if (core_.measurement_output_timing_init) {
        core_.measurement_frame_gaps_ms.push_back(
            std::chrono::duration<double, std::milli>(now - core_.measurement_last_output_at)
                .count());
      }
      core_.measurement_last_output_at = now;
      core_.measurement_output_timing_init = true;
    }
  }

  // With SIMA_GRAPH_DEBUG or SIMA_PIPELINE_DEBUG set (the [NEAT] lines of
  // DataflowBackendSelect.cpp), each input's
  // Session report as the stop finds it (SessionReport::to_text): its Feed and the Feed's flow
  // limit, its links, operators, Fetches and pools, the Worker. The header names the input's
  // Outputs, whose Fetches the report lists in that order.
  void trace_report() const {
    if (!pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false) &&
        !pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false)) {
      return;
    }
    // `head`, then the lines of `text`.
    const auto print = [](const std::string& head, const std::string& text) {
      std::string out = head + "\n";
      for (std::size_t at = 0; at < text.size();) {
        const std::size_t end = std::min(text.find('\n', at), text.size());
        out += "[NEAT]   " + text.substr(at, end - at) + "\n";
        at = end + 1;
      }
      std::fputs(out.c_str(), stderr);
    };
    for (const auto& run : match_runs_) {
      std::string head = "[NEAT] Run::stop: ";
      if (run->combine && !run->combine->started()) {
        continue;
      }
      head += run->matches.empty() ? "an Input and its Models" : "match";
      for (const DataflowMatchRun::Match& match : run->matches) {
        head += " " + dataflow_names_text({match.config->name}) + " of " +
                dataflow_names_text(*match.names);
      }
      std::string text;
      run->session->report().to_text(text, &run->plan);
      print(head, text);
    }
    for (const auto& port : ports_) {
      if (port->borrowed()) {
        continue; // its Feed's rows are in its match's report, or in its camera component's, below
      }
      const DataflowInputConfig& input = port->config();
      std::string head = "[NEAT] Run::stop: input " + dataflow_names_text(input.names);
      std::string text = port->report_text();
      if (text.empty()) {
        std::fprintf(stderr, "%s: never bound\n", head.c_str());
        continue;
      }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
      dataflow_senders_dropped(port->bound()->senders, port->bound()->session.report(), true,
                               &text);
#endif
      head += ", outputs";
      for (const std::size_t o : input.outputs) {
        head += " " + dataflow_names_text(config_.outputs[o].names);
      }
      print(head, text);
    }
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    // A camera graph: each component's Session report. A merge's counters are its links' rows:
    // per camera the input link's accepted (offered) and dropped Oldest (overwritten), and the
    // merge's output link's accepted (scheduled); GStreamer's fused merge has no realtime row in
    // run_to_json, so they are here only. A pending camera's component that has no running
    // Session yet is one line: the camera's label (credential-free) and its state.
    for (std::size_t k = 0; k < cameras_.size(); ++k) {
      const DataflowCameraRun* camera = camera_run(k); // a pending camera's once published
      if (!camera || !camera->session) {
        if (pending_[k]) {
          const char* state = "pending";
          switch (pending_[k]->wait(simaai::dataflow::Deadline{})) {
          case DataflowPendingCamera::State::Exhausted:
            state = "exhausted";
            break;
          case DataflowPendingCamera::State::Failed:
            state = "failed";
            break;
          case DataflowPendingCamera::State::Closed:
            state = "closed";
            break;
          default:
            break;
          }
          std::string labels;
          for (const std::shared_ptr<DataflowCameraEnd>& end : camera_ends_[k]) {
            labels += (labels.empty() ? "'" : ", '") + end->label + "'";
          }
          std::fprintf(stderr, "[NEAT] Run::stop: camera component %zu: camera%s %s %s\n", k,
                       camera_ends_[k].size() > 1U ? "s" : "", labels.c_str(), state);
        }
        continue;
      }
      std::string text;
      camera->session->report().to_text(text, camera->matched ? &camera->matched->plan : nullptr);
      dataflow_senders_dropped(camera->senders, camera->session->report(), true, &text);
      print("[NEAT] Run::stop: camera component " + std::to_string(k), text);
    }
#endif
  }

#if defined(SIMANEAT_DATAFLOW_CAMERA)
  // What each camera's source reports to, one handler per camera in the components' order, and its
  // stream: a merged camera's is its link's id.
  std::vector<DataflowCameraOnEvent> add_camera_ends(std::vector<std::uint32_t>& streams) {
    // Each camera's events reach Run::poll_source_event under the label GStreamer's start gives
    // its source, from the plan the exports draw (compiled before the cameras open).
    const ExecutionGraphPlan* plan = core_.graph_export_plan_.get();
    std::vector<DataflowCameraOnEvent> on_events;
    for (const auto& component : config_.cameras) {
      // A merge's own end (its Outputs' with several cameras): no camera's, never disconnected.
      merge_ends_.push_back(std::make_shared<DataflowCameraEnd>());
      camera_ends_.emplace_back();
      for (const DataflowCameraConfig& chain : component->chains) {
        auto end = std::make_shared<DataflowCameraEnd>();
        end->reconnect_interval_ms = chain.reconnect_interval_ms;
        if (plan) {
          end->label = dataflow_camera_source_label(*plan, chain.source_vertex);
        }
        end->bus = chain.bus;
        if (chain.bus != DataflowCameraConfig::Bus::Rtsp) {
          end->node = chain.source_text;
        }
        camera_ends_.back().push_back(end);
        DataflowCameraOnEvent on_event;
        if (chain.bus == DataflowCameraConfig::Bus::Rtsp) {
          on_event.rtsp = dataflow_camera_on_event(core_.source_events, std::move(end));
        } else if (chain.file || chain.http) {
          on_event.file = [end = std::move(end)](const std::string& why) {
            const std::lock_guard<std::mutex> lock(end->mu);
            end->disconnected = true;
            end->read_failure = why;
          };
        } else if (chain.bus == DataflowCameraConfig::Bus::Usb) {
          on_event.usb = dataflow_local_camera_on_event<df::media::UvcSource::Event>(
              core_.source_events, std::move(end));
        } else {
          on_event.mipi = dataflow_local_camera_on_event<df::media::CameraSource::Event>(
              core_.source_events, std::move(end));
        }
        on_events.push_back(std::move(on_event));
        streams.push_back(streams_.intern(chain.stream_name));
      }
    }
    return on_events;
  }

  // Each component (one Session) started at the build, and each of its Outputs read from it. A
  // public Input that joins a merge is bound here to its component's Session
  // (DataflowInputPort::bind_borrowed), and one of a match by the component (DataflowMatchRun).
  // cameras_ is declared before ports_, so the ports are destroyed first; Run::stop stops the
  // components after them.
  void start_cameras(std::span<const std::uint32_t> streams,
                     std::vector<DataflowCameraOnEvent> on_events) {
    // A component of which no camera answered is pending (DataflowPendingCamera): its Outputs
    // are known from the plan, its Fetches when a camera answers and its component is
    // published. A component a pushed Input joins is never pending (start_dataflow_cameras).
    std::vector<DataflowCameraComponent> components =
        start_dataflow_cameras(config_, ports_, streams, std::move(on_events));
    for (std::size_t k = 0; k < components.size(); ++k) {
      cameras_.push_back(std::move(components[k].run));
      pending_.push_back(std::move(components[k].pending));
      const DataflowCameraComponentConfig& component = *config_.cameras[k];
      for (std::size_t j = 0; j < component.outputs.size(); ++j) {
        // The component's Fetches are in its Outputs' order.
        slots_[component.outputs[j]] = OutputSlot{.link = j, .component = k};
      }
      if (component.matched) {
        add_match_slots(*cameras_[k]->matched, k);
      }
      if (const auto& merged = component.merge) {
        for (std::size_t j = 0; j < merged->pushed_inputs.size(); ++j) {
          ports_[merged->pushed_inputs[j]]->bind_borrowed(
              *cameras_[k]->session, cameras_[k]->pushed_feeds[j], cameras_[k]->frame);
        }
      }
    }
    output_ended_ = std::make_unique<std::atomic<bool>[]>(config_.outputs.size());
  }

  // A camera graph's pull (both verbs): the camera's Fetch, its errors (DataflowCameraRun.h), and
  // its message as GStreamer's Run hands a decoded frame or the model's output: the decoder's NV12
  // frame, or the route's tensors; the media row's presentation time as pts_ns; the decoder's name
  // as the stream. A message's latency is from its first packet's arrival (Stamp::source_time) to
  // the pull. Output `o`'s end answer (of its component `k`), from what its camera said
  // (dataflow_camera_end): the server's end io.source_ended; a lost camera, or a pending one never
  // come, Closed with io.rtsp_connection_failed and its source's label (an Output behind a merge
  // of cameras that all never came: the merge's end, io.source_ended); a camera back at another
  // size the mid-stream size error, as a size change within one session gives it; a stream that
  // stopped being carried the invalid-stream error with its source's label; a pending camera that
  // failed the error the build gives it today (DataflowPendingCamera::failure). An Output behind a
  // merge that a pushed Input joins ends as GStreamer's: that Input makes the fused segment a
  // pushed one, not a source's (nodes_are_source_like), whose completion carries no close detail,
  // so its Output answers Closed runtime.pull "stream closed" whichever input ended last.
  // A match that a branch's camera ended (`ended`) answers that camera's end, naming the branch.
  PullStatus output_end(std::size_t o, const std::string& where, PullError& answer,
                        const DataflowMatchConfig::Branch* ended = nullptr) const {
    const std::size_t k = slots_[o].component;
    if (ended) {
      const DataflowDecodedFrame& frame =
          dataflow_camera_layout(*cameras_[k], static_cast<std::uint32_t>(ended->source));
      const PullStatus end =
          dataflow_camera_end(*camera_ends_[k][ended->source], frame.width, frame.height,
                              config_.cameras[k]->chains[ended->source].codec, where,
                              /*graph_run=*/false, answer, resized());
      const std::string prefix = where + ": ";
      const std::size_t at = answer.message.find(prefix);
      const std::string why = at == std::string::npos ? answer.message // GStreamer's lost camera
                                                      : answer.message.substr(at + prefix.size());
      answer.message =
          error_util::decorate_error(answer.code, prefix + "\"" + ended->name + "\" ended: " + why);
      return end;
    }
    if (pending_[k]) {
      if (std::optional<PullError> failure = pending_[k]->failure()) {
        answer = std::move(*failure);
        return PullStatus::Error;
      }
    }
    const DataflowCameraRun* camera = camera_run(k);
    const std::uint32_t chain = camera ? fetch_of(*camera, o).camera : 0U;
    if (camera && chain == DataflowCameraRun::kMerged && !camera->pushed_feeds.empty()) {
      answer = PullError{};
      error_util::set_pull_error(&answer, error_codes::kRuntimePull, where + ": stream closed");
      return PullStatus::Closed;
    }
    // The camera's codec (dataflow_camera_codec); a pending component's: the Output's camera's.
    const DataflowCameraConfig::Codec codec =
        camera ? dataflow_camera_codec(camera->cameras, chain, {})
               : config_.cameras[k]->chains[own_chain(k, o).value_or(0U)].codec;
    return dataflow_camera_end(end_of(k, o, camera), camera ? camera->frame.width : 0U,
                               camera ? camera->frame.height : 0U, codec, where, config_.graph_run,
                               answer, resized());
  }

  // Output `o`'s answer when its camera ended (output_end), and Run::running() as GStreamer's by
  // the Run's shape (dataflow_camera_end_stops_run): a plain linear Run stops itself at its
  // Output's first end answer (Closed or Error), a graph Run never at an Output's end (its other
  // Outputs drain on their own, a Model route's results may still be coming, the other components
  // go on). Either way this Output's later pulls repeat its answer; an Error is last_error().
  PullStatus first_end_answer(std::size_t o, const std::string& where, PullError* err,
                              const DataflowMatchConfig::Branch* ended = nullptr) {
    PullError answer;
    const PullStatus end = output_end(o, where, answer, ended);
    const bool first = !output_ended_[o].exchange(true, std::memory_order_acq_rel);
    const bool last = first && dataflow_camera_end_stops_run(config_.graph_run, end);
    if (end == PullStatus::Error) {
      if (err) {
        *err = answer;
      }
      {
        std::lock_guard<std::mutex> lock(error_mu_);
        last_error_ = std::move(answer);
      }
      if (last && !stopped_.load(std::memory_order_acquire)) {
        core_.stop();
      }
      return PullStatus::Error;
    }
    if (last) {
      const PullStatus status = closed(o, where, err);
      if (status == PullStatus::Closed && err) {
        *err = answer;
      }
      if (!stopped_.load(std::memory_order_acquire)) {
        core_.stop();
      }
      return status;
    }
    if (err) {
      *err = std::move(answer);
    }
    return PullStatus::Closed;
  }

  // Whether output `o` is a camera's own (its frames, its units or its Model's results), or a
  // merge's.
  bool camera_output(std::size_t o) const noexcept {
    return slots_[o].component != kNoEndpoint && !slots_[o].match;
  }

  // A camera's branch of a match as the item of a pull (camera_item).
  static DataflowCameraRun::Fetched fetched_of(const DataflowMatchConfig::Branch& branch) noexcept {
    return {.routed = branch.from == DataflowMatchConfig::From::Model,
            .camera = static_cast<std::uint32_t>(branch.source),
            .fps = branch.fps};
  }

  // What a pull of `camera`'s Session that gave `error` returns, its PullError in `failed`; `of`:
  // the camera it is about, or kMerged.
  PullStatus camera_failure(const DataflowCameraRun& camera, const df::Error& error,
                            std::uint32_t of, const std::string& where, PullError& failed) const {
    const DataflowCameraCodec* const one = dataflow_failed_camera(camera.cameras, of, error);
    if (one && !one->file.empty() && pipeline_internal::dataflow_no_picture(error)) {
      return dataflow_file_without_picture(*one, where, failed);
    }
    const DataflowDecodedFrame& frame = dataflow_camera_layout(camera, of);
    return dataflow_camera_pull_failure(
        error, frame.width, frame.height, dataflow_camera_codec(camera.cameras, of, error),
        dataflow_sender_where(camera.senders, error, at_node(error, camera.timed, where)), failed,
        resized());
  }
  // What to do when a camera's frames get another size: GStreamer runs no match by capture time.
  pipeline_internal::DataflowRemedy resized() const {
    const bool by_time = std::ranges::any_of(config_.matched, [](const auto& component) {
      return std::ranges::count(component.matches, CombinePolicy::None,
                                &DataflowMatchConfig::policy) != 0;
    });
    return by_time ? pipeline_internal::DataflowRemedy::BuildAgain
                   : pipeline_internal::DataflowRemedy::Backend;
  }
  PullStatus camera_failed(PullError failed, PullError* err) {
    if (err) {
      *err = failed;
    }
    std::lock_guard<std::mutex> lock(error_mu_);
    last_error_ = std::move(failed);
    return PullStatus::Error;
  }

  PullStatus pull_camera(std::size_t o, std::optional<std::string_view> output, int timeout_ms,
                         PullError* err, Sample* sample, TensorList* list) {
    const auto where = [&output] {
      return output ? "Run::pull(\"" + std::string(*output) + "\")" : std::string("Run::pull");
    };
    polls_.fetch_add(1, std::memory_order_relaxed);
    if (stopped_.load(std::memory_order_acquire)) {
      const PullStatus status = closed(o, where(), err);
      if (status == PullStatus::Closed && output_ended_[o].load(std::memory_order_acquire)) {
        // A pull of an Output that had answered its camera's end: that answer again, from its
        // own end record (end_of), as GStreamer's Run gives it. An Output that had not (its camera
        // ended or not) says what a pull of a stopped Run says.
        PullError answer;
        const PullStatus end = output_end(o, where(), answer);
        if (err) {
          *err = std::move(answer);
        }
        return end;
      }
      return status;
    }
    const std::size_t k = slots_[o].component;
    const df::Deadline deadline = deadline_after(timeout_ms);
    Taken taken;
    taken.wait_start_ns = dataflow_now_ns();
    // A component started at the build, or a pending camera's once published (one acquire load):
    // its Fetch. Only a camera not yet published waits on its state.
    DataflowCameraRun* running = camera_run(k);
    if (running == nullptr) [[unlikely]] {
      // A camera pending since the build (DataflowPendingCamera): the pull waits on its state up
      // to its deadline, then takes the Fetch with the time left once the component is published.
      switch (pending_[k]->wait(deadline)) {
      case DataflowPendingCamera::State::Running:
        running = pending_[k]->published(); // set before the state turned Running
        break;
      case DataflowPendingCamera::State::Pending:
      case DataflowPendingCamera::State::Planning:
        return timed_out(timeout_ms, where(), err);
      case DataflowPendingCamera::State::Exhausted:
      case DataflowPendingCamera::State::Failed:
        // The camera never came (Closed, io.rtsp_connection_failed, as GStreamer's; an Output
        // behind a merge of cameras that all never came Closed io.source_ended, as a running
        // merge's whose cameras all ended), or it came with a stream the build would have
        // refused (the build's error): its Outputs' end.
        return first_end_answer(o, where(), err);
      case DataflowPendingCamera::State::Closed:
        return closed(o, where(), err);
      }
    }
    DataflowCameraRun& camera = *running;
    const DataflowCameraRun::Fetched& fetched = fetch_of(camera, o);
    df::Result<df::Message> pulled = camera.session->pull(df::FetchRef{df::OperatorRef<df::Fetch> {
                                                            fetched.fetch
                                                          }},
                                                          deadline);
    if (const df::Error* error = df::failure(pulled)) {
      PullError failed;
      switch (camera_failure(camera, *error, fetched.camera, where(), failed)) {
      case PullStatus::Timeout:
        return timed_out(timeout_ms, where(), err);
      case PullStatus::Closed: {
        // The Run was stopped while this pull waited (stop() from another thread closes the
        // Fetch): the camera did not end, and the pull says what a pull of a stopped Run says.
        if (stopped_.load(std::memory_order_acquire)) {
          return closed(o, where(), err);
        }
        // The camera's stream ended and every frame of this Output was pulled.
        return first_end_answer(o, where(), err);
      }
      default:
        break;
      }
      return camera_failed(std::move(failed), err);
    }
    df::Message message = std::get<df::Message>(std::move(pulled));
    const df::Stamp& at = message.stamp();
    taken.published_ns = at.source_time.clock == df::ClockId::Monotonic && at.source_time.ns > 0
                             ? at.source_time.ns
                             : -1;
    const std::int64_t id = at.frame_id; // a key: of an Input that joins the cameras' merge
    camera_item(camera, fetched, std::move(message), sample, list);
    restore(id, o, 0, !fetched.routed && !fetched.units, sample ? sample->tensors : *list, sample,
            taken);
    if (taken.lost_attributes) [[unlikely]] {
      return sample ? refused_pull(output, *sample, err) : refused_pull(output, *list, err);
    }
    count_pulled(taken);
    return PullStatus::Ok;
  }

  // The message of a camera (`fetched`: whose, and whether it is a unit, a Model's result or a
  // frame) as a pull gives it: into `sample`, or into `list` when `sample` is null.
  void camera_item(const DataflowCameraRun& camera, const DataflowCameraRun::Fetched& fetched,
                   df::Message message, Sample* sample, TensorList* list) const {
    const df::MediaRow* const row = message.media();
    const std::int64_t pts = row ? row->pts : -1;
    const bool owned = owned_output() || fetched.copied;
    if (fetched.units) {
      // An encoded unit (a chain that ends encoded, or a tap beside the decoder), as GStreamer's
      // Run hands an encoded buffer (InputStreamPull: make_encoded_sample).
      const DataflowCameraRun::Units& units = camera.chains[fetched.camera].units;
      if (sample) {
        TensorList tensors = std::move(sample->tensors);
        tensors.clear();
        Sample& out = *sample;
        out = Sample{};
        out.kind = SampleKind::TensorSet;
        out.owned = owned;
        out.media_type = dataflow_encoded_media_type(units.codec);
        out.payload_type = PayloadType::Encoded;
        // No payload_tag: GStreamer's pull of h264parse's units states none (board rows).
        out.caps_string = units.caps;
        out.tensors = std::move(tensors);
        Tensor& unit = out.tensors.emplace_back();
        encoded_unit(camera.chains[fetched.camera], owned, message, unit);
        pipeline_internal::apply_pulled_stamp(unit.stamp(), out);
        // GStreamer's units come from h264parse, which names no buffer (no GstSimaMeta): no
        // label, no segment name (InputStreamPull: fill_output_meta_from_sample).
        out.stream_label.clear();
        out.segment_name.clear();
        out.input_seq = -1;
        out.orig_input_seq = -1;
        out.pts_ns = pts;
        out.dts_ns = -1;
        out.duration_ns = units.duration_ns;
      } else {
        list->clear();
        encoded_unit(camera.chains[fetched.camera], owned, message, list->emplace_back());
      }
      return;
    }
    // The camera whose frame this is (behind a merge: its stream's), which describes it.
    const std::uint32_t of =
        dataflow_frame_camera(camera, fetched.camera, message.stamp().stream.value);
    const bool merged = fetched.camera == DataflowCameraRun::kMerged && of < camera.chains.size();
    const int fps = merged ? camera.chains[of].merged_fps : fetched.fps;
    const std::int64_t duration = dataflow_camera_frame_duration(camera, of, fps);
    if (sample) {
      TensorList tensors = std::move(sample->tensors);
      tensors.clear();
      if (fetched.routed) {
        *sample =
            dataflow_device::pulled_sample(camera.route_of(fetched.camera).binding, streams_, owned,
                                           std::move(message), std::move(tensors), duration);
      } else {
        Sample& out = *sample;
        out = Sample{};
        out.kind = SampleKind::TensorSet;
        out.owned = owned;
        out.media_type = "video/x-raw";
        out.payload_type = PayloadType::Image;
        // GStreamer's tag of a YUYV frame is its caps' format name.
        const DataflowDecodedFrame::Format format = dataflow_camera_layout(camera, of).format;
        out.payload_tag = format == DataflowDecodedFrame::Format::YUYV
                              ? "YUY2"
                              : dataflow_frame_format_name(format);
        out.format = out.payload_tag;
        out.caps_string = dataflow_camera_caps(camera, of, fps);
        out.tensors = std::move(tensors);
        Tensor& frame = out.tensors.emplace_back();
        camera_frame(camera, of, owned, message, duration, frame);
        const Stamp& stamp = frame.stamp();
        pipeline_internal::apply_pulled_stamp(stamp, out);
        const std::string& label =
            of < camera.chains.size() && !camera.chains[of].name.label.empty()
                ? camera.chains[of].name.label
                : stamp.stream_name;
        out.stream_label = label;
        out.segment_name = label;
        out.input_seq = -1;
        out.orig_input_seq = -1;
        out.output_index = 0;
        out.logical_output_index = 0;
        out.route_slot = 0;
      }
      sample->pts_ns = pts;
      sample->dts_ns = -1;
      // A file states each frame's own duration; a camera's frames, and the frames that a VideoRate
      // leaves, last their rate's period.
      sample->duration_ns = fps <= 0 && row && row->duration > 0 && !camera.cameras.empty() &&
                                    camera.cameras[of < camera.cameras.size() ? of : 0].bus ==
                                        DataflowCameraConfig::Bus::File
                                ? row->duration
                                : duration;
    } else if (fetched.routed) {
      dataflow_device::pulled_tensors(camera.route_of(fetched.camera).binding, streams_, owned,
                                      std::move(message), *list, duration);
    } else {
      list->clear();
      camera_frame(camera, of, owned, message, duration, list->emplace_back());
    }
  }

  // A camera frame without a Model route as the Tensor a pull gives, in a Sample or a TensorList
  // alike: its planes and its envelope (the stamp and the media row, Tensor::metadata()), as camera
  // `of` gives it (dataflow_frame_camera). The frames of a camera that names no stream
  // (DataflowCameraFramesName::unnamed) carry none, as GStreamer's carry no stream id.
  void camera_frame(const DataflowCameraRun& camera, std::uint32_t of, bool owned,
                    const df::Message& message, std::int64_t duration, Tensor& out) const {
    dataflow_device::pulled_camera_frame(dataflow_camera_layout(camera, of), owned, message, out);
    out.envelope = camera_envelope(message, duration,
                                   of < camera.chains.size() && camera.chains[of].name.unnamed);
  }

  // The envelope of a camera's pulled message (codec::pulled_envelope), without a stream name
  // (Stamp::stream 0, stream_name empty) when `unnamed`.
  std::shared_ptr<const TensorEnvelope>
  camera_envelope(const df::Message& message, std::int64_t duration_ns, bool unnamed) const {
    auto envelope = std::make_shared<TensorEnvelope>();
    codec::core_stamp(message.stamp(), streams_, envelope->stamp);
    codec::core_media(message.media(), envelope->media, duration_ns);
    if (unnamed) {
      envelope->stamp.stream = 0;
      envelope->stamp.stream_name.clear();
    }
    return envelope;
  }

  // An encoded unit (a chain that ends encoded, or a tap beside the decoder) as the Tensor a pull
  // gives, in a Sample or a TensorList alike: its bytes and its envelope (the stamp and the units'
  // media row: keyframe, pts, after_loss; Tensor::metadata()), of the camera `chain`; a USB
  // camera's JPEGs of its own carry no stream name.
  void encoded_unit(const DataflowCameraRun::Chain& chain, bool owned, const df::Message& message,
                    Tensor& out) const {
    dataflow_device::pulled_encoded_unit(owned, message, chain.units.codec, out);
    out.envelope = camera_envelope(message, chain.units.duration_ns, chain.name.units_unnamed);
  }

  /// One per component (one Session): its Run, null for a camera pending at the build.
  std::vector<std::shared_ptr<DataflowCameraRun>> cameras_;
  /// One per component: its pending camera, null for a camera that answered at the build.
  std::vector<std::unique_ptr<DataflowPendingCamera>> pending_;

  // Component `k`'s Run: started at the build, or its pending camera's once published; else null.
  DataflowCameraRun* camera_run(std::size_t k) const noexcept {
    return cameras_[k] ? cameras_[k].get() : pending_[k] ? pending_[k]->published() : nullptr;
  }
  // Output `o`'s Fetch in `camera`, its component's Run (one per Output, in the component's
  // Outputs' order: plan_camera_component).
  const DataflowCameraRun::Fetched& fetch_of(const DataflowCameraRun& camera,
                                             std::size_t o) const noexcept {
    return camera.fetches[slots_[o].link];
  }
  // The camera of component `k` whose own Output `o` is (its frames, its Model's results or its
  // units), from the options: what a pending component's Output answers; none for a merged
  // Output (or one after the merge).
  std::optional<std::size_t> own_chain(std::size_t k, std::size_t o) const noexcept {
    const std::vector<DataflowCameraConfig>& chains = config_.cameras[k]->chains;
    for (std::size_t j = 0; j < chains.size(); ++j) {
      for (const std::vector<std::size_t>* outputs :
           {&chains[j].frame_outputs, &chains[j].route_outputs, &chains[j].unit_outputs}) {
        if (std::find(outputs->begin(), outputs->end(), o) != outputs->end()) {
          return j;
        }
      }
    }
    return std::nullopt;
  }
  /// Per component, per camera: what its source said of its end (dataflow_camera_on_event).
  std::vector<std::vector<std::shared_ptr<DataflowCameraEnd>>> camera_ends_;
  /// Per component: the end a merged Output answers when the merge has several inputs (cameras,
  /// or cameras and pushed Inputs).
  std::vector<std::shared_ptr<DataflowCameraEnd>> merge_ends_;
  /// What an Output's end answer reads (dataflow_camera_end), as GStreamer's close detail
  /// (CORE-STEP.md section 2): an Output of one camera, its camera's end (a lost camera Closed with
  /// io.rtsp_connection_failed and its label); an Output behind a merge of several inputs, which
  /// ends once every input has ended (a camera's end, a pushed Input's close_input), the end of
  /// the stream (Closed, io.source_ended), no one camera's: "a pipeline-level EOS belongs to all
  /// producers".
  // Output `o` of component `k`, whose Run is `camera` (null while the component is pending: the
  // end of the camera whose own Output it is, each camera lost as a lone one is; an Output behind
  // a merge of several cameras the merge's own end, as a running merge's whose cameras all ended).
  DataflowCameraEnd& end_of(std::size_t k, std::size_t o, const DataflowCameraRun* camera) const {
    const auto& ends = camera_ends_[k];
    if (camera == nullptr) {
      const std::optional<std::size_t> own = own_chain(k, o);
      return own || ends.size() == 1U ? *ends[own.value_or(0U)] : *merge_ends_[k];
    }
    const std::uint32_t chain = fetch_of(*camera, o).camera;
    if (chain != DataflowCameraRun::kMerged) {
      return *ends[chain];
    }
    return ends.size() == 1U && camera->pushed_feeds.empty() ? *ends.front() : *merge_ends_[k];
  }
  std::unique_ptr<std::atomic<bool>[]> output_ended_; ///< per Output: it answered its end
#endif

  RunCore& core_;
  DataflowRunConfig config_;
  InputStreamOptions stream_options_;
  pipeline_internal::StreamNames streams_;
  DataflowAttributes attributes_; ///< of the items on their way

  // The matches' Sessions, which their Inputs' ports push into: declared first, destroyed last.
  std::vector<std::unique_ptr<DataflowMatchRun>> match_runs_;
  // One call at a time (one_call): the storages it pushed. In front of the ports, whose operators
  // may read an item of a call that failed until they stop.
  std::mutex call_mu_;
  bool lends_ = false;
  std::vector<std::shared_ptr<TensorBuffer>> lent_;
  // One per public Input (config_.inputs order); where each public Output is read; the unnamed
  // push's and pull's endpoints when the graph has exactly one.
  std::vector<std::unique_ptr<DataflowInputPort>> ports_;
  std::vector<OutputSlot> slots_;
  std::unique_ptr<DataflowInputCaps[]> caps_; // per Output
  DataflowInputPort* default_input_ = nullptr;
  std::size_t default_output_ = kNoEndpoint;
  // Per public Output (config_.outputs order): a pull found it closed and drained.
  std::unique_ptr<std::atomic<bool>[]> drained_;

  std::atomic<bool> stopped_{false};
  std::atomic<std::uint64_t> polls_{0};
  std::uint64_t preflight_ready_ = 0; // the seed's results in the report (outputs_ready)
  // The input statistics' sums, ns (input_stats): of the accepted pushes' slots, copies and
  // publishes (settle), and of the pulls' waits (count_pulled).
  std::atomic<std::uint64_t> alloc_ns_{0};
  std::atomic<std::uint64_t> copy_ns_{0};
  std::atomic<std::uint64_t> publish_ns_{0};
  std::atomic<std::uint64_t> pull_wait_ns_{0};
  // A Run of several inputs: the counter of its pushes, orig_input_seq.
  std::atomic<std::uint64_t> run_seq_{0};

  mutable std::mutex error_mu_;
  std::optional<PullError> last_error_;
};

} // namespace

bool DataflowQueues::add(const Node& node) {
  const std::optional<QueueOptions> queue = nodes_internal::queue_of(node);
  if (queue) {
    stated += static_cast<std::uint32_t>(queue->max_buffers.value_or(0));
    open += queue->max_buffers ? 0U : 1U;
  }
  return queue.has_value();
}

std::unique_ptr<DataflowRunState> make_dataflow_run_state(RunCore& core, DataflowRunConfig config,
                                                          std::span<const Tensor> seed) {
  auto run = std::make_unique<DataflowRun>(core, std::move(config));
  run->add_ports();
  run->bind_at_build(seed);
  return run;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
