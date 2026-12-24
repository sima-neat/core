// A model route whose frames change size on the Dataflow backend: the push of a
// frame into its input (dataflow_device::push_frame, DataflowDeviceMemory.h), and the two
// functions of the input's port that only such a route calls. In a unit of their own: the device
// push's unit (DataflowDeviceMemory.cpp) does not compile the frame's path, and this one
// instantiates the port's push funnel a second time, for the frame's stamp word.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowTensorCodec.h"

#include <memory>
#include <span>
#include <utility>

namespace simaai::neat::runtime::dataflow_device {

bool wrap_frame(const Tensor& t, std::size_t slot_bytes, std::uintptr_t align_mask, df::Block& out,
                MappedWraps* mapped) {
  // The frame's own bytes (dataflow_wrap_layout let a dense frame with tight rows come here).
  const std::size_t bytes = t.dense_bytes_tight();
  if (!mapped || bytes == 0U || bytes > slot_bytes) {
    return false;
  }
  // wrap_tensor's Block for a tensor of exactly these bytes in EV74 memory, with its CPU address:
  // its conditions on the storage, the descriptor, the offset and its alignment.
  df::PortSpec port;
  port.memory = df::MemoryKind::Ev74;
  return wrap_tensor(t, port, bytes, align_mask, out, /*any_device_memory=*/false, mapped);
}

// Storage that does not hold the frame its shape states: GStreamer's push check and its text
// (describe_tensor_geometry_or_throw: "storage too small for tensor input", for video input for a
// planar frame), before anything else of the push, the device-visible guard included.
static void refuse_short_storage(const Tensor& tensor, const char* where) {
  if (!tensor.storage || tensor.storage->size_bytes == 0U) {
    return;
  }
  const auto span = [](const std::vector<std::int64_t>& shape,
                       const std::vector<std::int64_t>& strides) {
    if (shape.empty()) {
      return std::uint64_t{0};
    }
    std::uint64_t last = 0U;
    std::uint64_t tight = 1U;
    for (std::size_t d = 0; d < shape.size(); ++d) {
      const auto extent = static_cast<std::uint64_t>(std::max<std::int64_t>(shape[d], 0));
      if (extent == 0U) {
        return std::uint64_t{0};
      }
      tight *= extent;
      if (d < strides.size() && strides[d] > 0) {
        last += (extent - 1U) * static_cast<std::uint64_t>(strides[d]);
      }
    }
    return strides.size() == shape.size() ? last + 1U : tight;
  };
  // A frame's bytes are UInt8 (dataflow_frame_word refuses any other); a plane's offset is from
  // the storage's start, a dense frame's view starts at its own.
  std::uint64_t needed = 0U;
  std::uint64_t offset = 0U;
  if (tensor.is_composite()) {
    for (const Plane& plane : tensor.planes) {
      needed = std::max<std::uint64_t>(
          needed, static_cast<std::uint64_t>(std::max<std::int64_t>(plane.byte_offset, 0)) +
                      span(plane.shape, plane.strides_bytes));
    }
  } else {
    needed = span(tensor.shape, tensor.strides_bytes);
    offset = static_cast<std::uint64_t>(std::max<std::int64_t>(tensor.byte_offset, 0));
  }
  if (offset > tensor.storage->size_bytes || needed > tensor.storage->size_bytes - offset) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape, std::string(where) + ": storage too small for " +
                                      (tensor.is_composite() ? "video" : "tensor") + " input");
  }
}

// A push into a model route whose frames change size (DataflowModelRoute::frames): every
// push of one tensor into such a route comes here (its `input_shape` is empty, so the test
// that sends a tensor without the stage's batch axis out of line sends each of them). The
// frame's geometry is stated in the stamp's user word, which the route's stages and the pull
// read; a frame the route cannot run is refused before anything is asked of the Session. Then
// the device push as for any input: GStreamer's guard, the checks, the slot (the frame's own
// DMA-BUF when it is in EV74 memory, whatever its size), the publish.
DataflowPushOutcome push_frame(DataflowInputPort& port, const DataflowModelRoute& route,
                               const DataflowPushItem& item) {
  const Tensor& tensor = item.tensors.front();
  refuse_short_storage(tensor, item.where);
  if (item.may_wrap && port.config().senders.empty() &&
      !(item.commit_allocation && allocation_of(tensor, port.core()))) {
    enforce_device_visible_tensors_or_throw(item.tensors.first(1), item.where);
  }
  const std::uint64_t word = dataflow_frame_word(route, tensor, item.where);
  if (route.planar_input) {
    const DataflowPushOutcome outcome = port.device_push_planes(item, word);
    port.device_remember_frame(item.tensors.first(1), outcome);
    return outcome;
  }
  // A frame without the kernel's batch axis is pushed as the kernel's tensor, a view of the
  // same storage.
  Tensor view;
  DataflowPushItem pushed = item;
  pushed.tensors = std::span<const Tensor>(&dataflow_model_input_view(route, tensor, view), 1);
  if (!item.block) {
    if (const df::Status refusal = port.device_still_full(pushed.tensors, item.pushed_seq)) {
      return {DataflowPushOutcome::Stage::Alloc, *refusal};
    }
  }
  const DataflowPushOutcome outcome = port.push(pushed, /*device_port=*/true, word);
  port.device_remember_frame(pushed.tensors, outcome);
  return outcome;
}

} // namespace simaai::neat::runtime::dataflow_device

namespace simaai::neat::runtime {

const DataflowLeafGeometry* DataflowInputPort::device_known_frame(std::span<const Tensor> item,
                                                                  const char* where) const {
  const DataflowLeafGeometry* known = validated_device_.find_device(item);
  for (std::size_t i = 0; !known && i < validated_frames_.size(); ++i) {
    known = validated_frames_[i].find_device(item);
  }
  if (!known) {
    return validated_.find(item);
  }
  dataflow_device::enforce_transferable(item, where);
  return known;
}

void DataflowInputPort::device_remember_frame(std::span<const Tensor> item,
                                              const DataflowPushOutcome& outcome) {
  Bound* const b = bound();
  if (!b || outcome.stage == DataflowPushOutcome::Stage::Unbound || item.size() != 1U ||
      b->binding.is_record() || !DataflowLeafGeometry::keepable_device(item.front()) ||
      validated_device_.find_device(item)) {
    return;
  }
  DataflowValidatedLeaf* free = validated_device_.empty() ? &validated_device_ : nullptr;
  for (DataflowValidatedLeaf& more : validated_frames_) {
    if (more.find_device(item)) {
      return;
    }
    if (!free && more.empty()) {
      free = &more;
    }
  }
  if (free) {
    std::lock_guard<std::mutex> lock(mu_);
    free->remember(item.front(),
                   b->wraps && dataflow_wrap_layout(b->binding, b->slot_bytes, item.front()));
  }
}

DataflowPushOutcome DataflowInputPort::device_push_planes(const DataflowPushItem& pushed,
                                                          std::uint64_t frame_word) {
  const Tensor& frame = pushed.tensors.front();
  const char* const where = pushed.where;
  const bool block = pushed.block;
  const std::span<const Tensor> item(&frame, 1);
  // Core's push-time checks, as push(): skipped for a device tensor whose geometry passed them.
  if (!device_known_frame(item, where)) {
    validate_public_input(frame, config_.input, run_.stream_options, where);
    if (frame.storage && frame.storage->kind == StorageKind::GstSample) {
      enforce_transferable(sample_from_tensors(TensorList{frame}), where);
    }
  }
  Bound* b = bound();
  if (!b) {
    if (run_.stopped.load(std::memory_order_acquire) || closed()) {
      return {};
    }
    b = bind_first(item, where);
    if (!b) {
      return {};
    }
  }
  if (pushed.check) {
    return {.stage = DataflowPushOutcome::Stage::Waits};
  }
  df::Stamp stamp = dataflow_codec::runtime_stamp(pushed.proposal, run_.streams, stream_,
                                                  /*model_route=*/true, pushed.key);
  stamp.user = frame_word;
  const DataflowModelRoute& route = *config_.model;
  if (match_run_ && match_run_->combine) [[unlikely]] {
    return into_combine(*b, pushed, stamp, b->wraps && dataflow_planar_frame_wraps(route, frame));
  }
  // The slot: the frame's own DMA-BUF, by its descriptor, when the frame is the port's bytes as
  // it is; otherwise a slot of the pool, the planes copied to the port's offsets (its write
  // epoch is the Session's, as for any copy).
  df::Block wrap;
  bool wrapped =
      b->wraps && dataflow_planar_frame_wraps(route, frame) &&
      dataflow_device::wrap_tensor(frame, b->binding.spec, b->slot_bytes, b->wrap_mask, wrap);
  const df::Acquire mode = block ? df::Acquire::Block : df::Acquire::Fail;
  const df::Deadline room = block ? push_deadline() : df::kNoDeadline;
  const std::int64_t alloc_start = dataflow_now_ns();
  df::Result<df::WriteLoan> allocated =
      b->session.alloc(b->feed, mode, room, wrapped ? &wrap : nullptr);
  if (const df::Error* error = df::failure(allocated)) {
    if (!wrapped || error->code != df::ErrorCode::InvalidArgument) {
      return {DataflowPushOutcome::Stage::Alloc, *error};
    }
    wrapped = false; // the runtime refused the wrap itself: the copy
    allocated = b->session.alloc(b->feed, mode, room);
    if (const df::Error* again = df::failure(allocated)) {
      return {DataflowPushOutcome::Stage::Alloc, *again};
    }
  }
  const std::int64_t alloc_end = dataflow_now_ns();
  df::WriteLoan loan = std::get<df::WriteLoan>(std::move(allocated));
  if (wrapped) {
    if (!b->has_wraps.load(std::memory_order_relaxed)) {
      b->has_wraps.store(true, std::memory_order_relaxed);
    }
  } else if (!copy_dataflow_planar_frame(route, frame, loan.bytes())) {
    dataflow_codec::throw_input_shape(
        std::string(where) +
        ": the frame's planes could not be read for the copy (Dataflow backend)");
  }
  df::Extent extent;
  extent.rank = 1;
  extent.dims[0] = static_cast<std::int64_t>(b->slot_bytes);
  if (!config_.senders.empty()) {
    write_media_time(*b, pushed.proposal, loan);
  }
  return publish_timed(
      [&] {
        if (!block) {
          return b->session.push(b->feed, std::move(loan), stamp, extent, df::Deadline{});
        }
        if (lossy_block_) {
          return b->session.push(b->feed, std::move(loan), stamp, extent, room);
        }
        return b->session.push_waiting(b->feed, std::move(loan), stamp, extent, room);
      },
      alloc_start, alloc_end);
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
