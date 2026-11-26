// A model of several inputs on the Dataflow backend (DataflowModelRoute.h): the push of one frame,
// its tensors copied into one slot of the input's byte port. In a unit of its own: the device
// push's unit (DataflowDeviceMemory.cpp) does not compile it, and a route of one input never
// calls it.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowTensorCodec.h"

#include <span>
#include <string>
#include <utility>

namespace simaai::neat::runtime {

DataflowPushOutcome DataflowInputPort::device_push_packed(const DataflowPushItem& pushed) {
  const DataflowModelRoute& route = *config_.model;
  const std::span<const Tensor> item = pushed.tensors;
  const char* const where = pushed.where;
  const bool block = pushed.block;
  // The item is the model's inputs: one dense tensor each, of the input's dtype and bytes.
  check_dataflow_packed_item(route, item, where);
  // Core's rules over the whole item, by their own functions: the handoff's storage limit, asked
  // of the item's representative (first) tensor as GStreamer's push asks it of a frame its
  // Model's input checks passed; the cross-Run rule; and GStreamer's guard of a device-visible
  // route (a CPU-backed tensor is refused unless SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY allows
  // the copy).
  validate_public_input(item.front(), InputOptions{}, run_.stream_options, where);
  dataflow_device::enforce_transferable(item, where);
  if (pushed.may_wrap) {
    enforce_device_visible_tensors_or_throw(item, where);
  }
  Bound* const b = bound();
  if (!b) {
    // The route binds its input at the build: without a binding the input closed or the Run
    // stopped before it.
    return {};
  }
  if (!block) {
    // Room first: a refused try_push reads no tensor.
    if (const df::Status refusal = device_full(*b)) {
      return {DataflowPushOutcome::Stage::Alloc, *refusal};
    }
  }
  const df::Stamp stamp = dataflow_codec::runtime_stamp(pushed.proposal, run_.streams, stream_,
                                                        /*model_route=*/true);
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
        std::string(where) + ": the bytes of the model's input " + std::to_string(copied) + " (" +
        route.inputs[copied].name +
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

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
