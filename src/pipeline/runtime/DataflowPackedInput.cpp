// A model of several inputs on the Dataflow backend (DataflowModelRoute.h): the push of one frame,
// its tensors copied into one slot of the input's byte port, or, where the input has a Feed per
// tensor (Bound::joined), each tensor into its own Feed, backed by its own storage. In a unit of
// its own: the device push's unit (DataflowDeviceMemory.cpp) does not compile it, and a route of
// one input never calls it.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "nodes/io/internal/InputMemoryTarget.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowTensorCodec.h"

#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace simaai::neat::runtime {

DataflowPushOutcome DataflowInputPort::device_push_packed(const DataflowPushItem& pushed) {
  const DataflowModelRoute& route = *config_.model;
  const std::span<const Tensor> item = pushed.tensors;
  const char* const where = pushed.where;
  const bool block = pushed.block;
  if (config_.ordered) {
    pipeline_internal::validate_ordered_public_input(*config_.ordered, item);
  }
  // The item is the model's inputs: one dense tensor each, of the input's dtype and bytes.
  check_dataflow_packed_item(route, item, where);
  // Core's rules over the whole item, by their own functions: the handoff's storage limit, asked
  // of the item's representative (first) tensor as GStreamer's push asks it of a frame its
  // Model's input checks passed; the cross-Run rule; and, in front of a port in device memory,
  // GStreamer's guard of a device-visible route (a CPU-backed tensor is refused unless
  // SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY allows the copy).
  validate_public_input(item.front(), InputOptions{}, run_.stream_options, where);
  dataflow_device::enforce_transferable(item, where);
  if (pushed.may_wrap && pipeline_internal::is_device_input_memory(
                             pipeline_internal::legacy_input_memory_target(config_.input))) {
    enforce_device_visible_tensors_or_throw(item, where);
  }
  Bound* const b = bound();
  if (!b) {
    // The route binds its input at the build: without a binding the input closed or the Run
    // stopped before it.
    return {};
  }
  if (pushed.check) {
    return {.stage = DataflowPushOutcome::Stage::Waits};
  }
  if (!block) {
    // Room first: a refused try_push reads no tensor.
    if (const df::Status refusal = device_full(*b)) {
      return {DataflowPushOutcome::Stage::Alloc, *refusal};
    }
  }
  df::Stamp stamp = dataflow_codec::runtime_stamp(pushed.proposal, run_.streams, stream_,
                                                  /*model_route=*/true, pushed.key);
  if (pushed.geometry) {
    stamp.user = pushed.geometry->word;
  }
  if (!b->joined.empty()) {
    return device_push_joined(*b, pushed, stamp);
  }
  const std::int64_t alloc_start = dataflow_now_ns();
  df::Result<df::WriteLoan> allocated =
      b->session.alloc(b->feed, block ? df::Acquire::Block : df::Acquire::Fail);
  if (const df::Error* error = df::failure(allocated)) {
    return {DataflowPushOutcome::Stage::Alloc, *error};
  }
  const std::int64_t alloc_end = dataflow_now_ns();
  df::WriteLoan loan = std::get<df::WriteLoan>(std::move(allocated));
  if (const std::size_t copied = copy_dataflow_packed_item(route, item, loan.bytes());
      copied != item.size()) {
    dataflow_codec::throw_input_shape(
        std::string(where) + ": the bytes of " + config_.model->owner() + "'s input " +
        std::to_string(copied) + " (" + route.inputs[copied].name +
        ") cannot be read by the CPU, which brings a frame's tensors into one buffer (Dataflow "
        "backend)");
  }
  df::Extent extent;
  extent.rank = 1;
  extent.dims[0] = static_cast<std::int64_t>(b->slot_bytes);
  return publish_timed(
      [&] {
        if (!block) {
          return b->session.push(b->feed, std::move(loan), stamp, extent, df::Deadline{});
        }
        if (lossy_block_) {
          return b->session.push(b->feed, std::move(loan), stamp, extent, df::kNoDeadline);
        }
        return b->session.push_waiting(b->feed, std::move(loan), stamp, extent, df::kNoDeadline);
      },
      alloc_start, alloc_end);
}

DataflowPushOutcome DataflowInputPort::device_push_joined(Bound& b, const DataflowPushItem& pushed,
                                                          const df::Stamp& proposed) {
  const std::span<const Tensor> item = pushed.tensors;
  const bool block = pushed.block;
  const df::Acquire mode = block ? df::Acquire::Block : df::Acquire::Fail;
  const std::size_t feeds = b.joined.size();
  // One frame at a time: its messages lie at the same place of every Feed's link, which is what
  // pairs them in front of the first operator.
  std::lock_guard<std::mutex> frame(b.frame_mu);
  std::vector<df::WriteLoan>& loans = b.frame_loans;
  const auto give_back = [&loans] {
    for (df::WriteLoan& loan : loans) {
      loan = df::WriteLoan{};
    }
  };
  const std::int64_t alloc_start = dataflow_now_ns();
  for (std::size_t k = 0; k < feeds; ++k) {
    const Bound::JoinedFeed& feed = b.joined[k];
    const Tensor& tensor = item[feed.item];
    // The tensor's own DMA-BUF when it is device memory the port takes; a refusal of alloc takes
    // no slot and keeps nothing of it.
    df::Block wrap;
    bool wrapped = b.wraps && pushed.may_wrap &&
                   dataflow_device::wrap_tensor(tensor, feed.spec, feed.slot_bytes, feed.wrap_mask,
                                                wrap, b.any_device_memory, feed.mapped_wraps.get());
    df::Result<df::WriteLoan> allocated =
        b.session.alloc(feed.feed, mode, df::kNoDeadline, wrapped ? &wrap : nullptr);
    if (const df::Error* error = df::failure(allocated);
        error && wrapped && error->code == df::ErrorCode::InvalidArgument) {
      // The runtime refused the wrap itself: the copy.
      wrapped = false;
      allocated = b.session.alloc(feed.feed, mode);
    }
    if (const df::Error* error = df::failure(allocated)) {
      give_back();
      return {DataflowPushOutcome::Stage::Alloc, *error};
    }
    loans[k] = std::get<df::WriteLoan>(std::move(allocated));
    if (wrapped) {
      if (!b.has_wraps.load(std::memory_order_relaxed)) {
        b.has_wraps.store(true, std::memory_order_relaxed);
      }
    } else if (!tensor.copy_dense_bytes_tight_to(
                   reinterpret_cast<std::uint8_t*>(loans[k].bytes().data()), feed.slot_bytes)) {
      give_back();
      dataflow_codec::throw_input_shape(
          std::string(pushed.where) + ": the bytes of " + config_.model->owner() + "'s input " +
          std::to_string(feed.item) + " (" + config_.model->inputs[feed.item].name +
          ") cannot be read by the CPU, which copies a tensor that is not device memory the "
          "route's first stage reads (Dataflow backend)");
    }
  }
  const std::int64_t alloc_end = dataflow_now_ns();
  // Behind links that drop the frame's messages carry the input's own number as their frame_id,
  // which is what the first operator pairs them by, and the id the push proposed in the user
  // word, where the pull reads it (Bound::pairs). Taken here, under the frame's lock and with
  // every slot in hand: the numbers follow the order of the publishes.
  df::Stamp stamp = proposed;
  std::uint64_t ordinal = 0;
  if (b.pairs) {
    ordinal = ++b.frame_ordinal;
    stamp.user = dataflow_codec::frame_id_word(proposed.frame_id);
    stamp.frame_id = static_cast<std::int64_t>(ordinal);
  }
  // A try_push's frame, once one of its messages is published, is finished: every Feed had room
  // when its slot was taken and only this thread fills them, so a later Feed refuses for want of
  // room only where the room itself was taken back in between (the flow limit lowering its
  // bound), and the frame then waits for it as a push does, so that no Feed ever holds a part of
  // a frame behind whole ones.
  bool begun = false;
  const auto send = [&](std::size_t k) {
    const Bound::JoinedFeed& feed = b.joined[k];
    if (block) {
      // As the one Feed's push: the waiting push, or the policy push where an Output drops.
      return lossy_block_ ? b.session.push(feed.feed, std::move(loans[k]), stamp, feed.extent,
                                           df::kNoDeadline)
                          : b.session.push_waiting(feed.feed, std::move(loans[k]), stamp,
                                                   feed.extent, df::kNoDeadline);
    }
    df::Result<df::PublishResult> answer =
        b.session.push(feed.feed, std::move(loans[k]), stamp, feed.extent, df::Deadline{});
    const df::PublishResult* const result = std::get_if<df::PublishResult>(&answer);
    if (begun && !(result && result->published()) && loans[k]) {
      answer = b.session.push_waiting(feed.feed, std::move(loans[k]), stamp, feed.extent,
                                      df::kNoDeadline);
    }
    return answer;
  };
  // The first Feed's message last: the frame can run from then on. A Feed that answers
  // DroppedOldest for one of the frame's messages (its link evicted, or its flow limit replaced
  // the frame that waited) has dropped an earlier frame: once for this push, whichever Feeds
  // answered so.
  bool evicted = false;
  for (std::size_t k = 1; k < feeds; ++k) {
    df::Result<df::PublishResult> answer = send(k);
    const df::PublishResult* const published = std::get_if<df::PublishResult>(&answer);
    if (!published || !published->published()) {
      // No room on the frame's first publish (nothing of it is out), or the Session stopped or
      // the Feed closed under the frame: what that leaves on the other Feeds has no partner and
      // is dropped with them.
      give_back();
      return {DataflowPushOutcome::Stage::Publish, std::move(answer), {}, false};
    }
    evicted = evicted || published->outcome(0) == df::Link::Offer::DroppedOldest;
    begun = true;
  }
  DataflowPushOutcome outcome =
      publish_timed([&] { return send(0); }, alloc_start, alloc_end, evicted, ordinal);
  if (const df::PublishResult* const first = std::get_if<df::PublishResult>(&outcome.answer);
      b.pairs && first && first->published()) {
    b.frames_entered.fetch_add(1, std::memory_order_relaxed);
  }
  return outcome;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
