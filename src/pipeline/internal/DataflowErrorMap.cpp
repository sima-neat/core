// The Dataflow backend's error table: a runtime Error (dataflow/diag/error.h) to Core's PullStatus
// and error_codes::* families, and to whether its action is to run the program on the GStreamer
// backend. Built only with the NeatDataflow package.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/internal/DataflowErrorMap.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"

#include <string>
#include <string_view>

namespace simaai::neat::pipeline_internal {

namespace {

// A model route loads its models and checks its kernels before any Net exists (soc::MlaModel::load
// at Phase::Prepare, soc::Kernel::make at Phase::Describe), so their errors name no operator; the
// operators and ports of a Plan name theirs (Plan::instantiate) and the Plan's own checks are
// Origin::Dataflow.
enum class Load { None, Model, Kernel };

Load load_of(const df::Error& e) noexcept {
  if (e.origin == df::Origin::Dataflow || e.op != df::kNoOperator) {
    return Load::None;
  }
  return e.phase == df::Phase::Prepare    ? Load::Model
         : e.phase == df::Phase::Describe ? Load::Kernel
                                          : Load::None;
}

// Rows in ErrorCode order. Every error a Run being built on Dataflow meets is Dataflow's own, and
// its action is the GStreamer backend, except two that GStreamer meets as well: a device the
// process lost (Unretired; nothing in the process may drive it again) and a model file the MLA
// does not load (GStreamer loads the same file).
//   InvalidArgument  Process: a pushed extent outside the input's bounds (Core checks it first, so
//                    this row is the backstop): misconfig.input_shape. The MLA's load: no such
//                    file, or not a compiled model: io.open. The Kernels package refused a kernel's
//                    request: misconfig.kernel_request; so did a kernel that refused an input's
//                    contents while it ran (origin Runner at Submit or Retire: the Runner 0.7.0
//                    form of a Kernels RefusedInput), which GStreamer's kernel runner reports as
//                    the same family, so its action is not the GStreamer backend. Otherwise the
//                    Net or Plan Core composed (compile, instantiate, start):
//                    misconfig.pipeline_shape.
//   ResourceExhausted  origin Runner: the device heap (CMA) has no memory for a device pool's slot,
//                    at Graph::build or at the input's first push:
//                    resource.device_memory_exhausted.
//   Timeout          Process: a pull's deadline: PullStatus::Timeout, not latched. Stop and Drain:
//                    logged by the caller only. Origin Runner: a device job that did not finish in
//                    the Runner's time: infra.accelerator_execution_failed, latched. Another one
//                    that names an operator (the Worker's job_timeout, which no pull deadline
//                    does): the operator failed and every later pull and push returns it, so
//                    runtime.output_timeout, latched, as GStreamer reports a kernel that did not
//                    complete in time.
//   Unsupported      The MLA's load: the MLA's context cannot be opened in this process:
//                    infra.dispatcher_unavailable. The Kernels package has no implementation of a
//                    kernel for its target: misconfig.kernel_unsupported. Another origin Runner:
//                    the device memory's caches cannot be maintained in this process, a device
//                    without the Kernels firmware: infra.accelerator_execution_failed. Origin
//                    Dataflow: misconfig.pipeline_shape.
//   Unretired        a push whose device slot's write epoch could not end (the Run latches it:
//                    DataflowRun.cpp, settle), or a lost device.
//   Internal         origins Runner, Kernels: infra.accelerator_execution_failed.
//   Origin Codecs (the camera's decoder): a JPEG it refuses (its chroma, its sampling:
//                    dataflow_jpeg_refusal), a stream it makes no picture of
//                    (dataflow_no_picture): misconfig.media_format; Internal, and InvalidArgument
//                    while the Run runs: codec.decode_failed, or codec.encode_failed of a video
//                    sender; ResourceExhausted (no channel or codec memory):
//                    resource.device_memory_exhausted; Unsupported (a size change) as above.
DataflowErrorMapping row(const df::Error& e) noexcept {
  const Load load = load_of(e);
  // The camera's decoder (soc::DecodeOp): a failure of the decoder is codec.decode_failed, as
  // GStreamer's decoder element reports one; no codec memory or channel, the device's memory.
  if (e.origin == df::Origin::Codecs) {
    if (dataflow_jpeg_refusal(e)) {
      return {PullStatus::Error, error_codes::kMediaFormat, true, false, ""};
    }
    if (dataflow_no_picture(e)) {
      return {PullStatus::Error, error_codes::kMediaFormat, true, false,
              "Set the camera to progressive video."};
    }
    if (e.code == df::ErrorCode::Internal ||
        (e.code == df::ErrorCode::InvalidArgument && e.phase == df::Phase::Process)) {
      const bool sender = std::string_view(e.message).starts_with("media::VideoSender");
      return {PullStatus::Error, sender ? error_codes::kEncodeFailed : error_codes::kDecodeFailed,
              true, true, ""};
    }
    if (e.code == df::ErrorCode::ResourceExhausted) {
      return {PullStatus::Error, error_codes::kDeviceMemoryExhausted, true, true, ""};
    }
  }
  switch (e.code) {
  case df::ErrorCode::InvalidArgument:
    if (e.origin == df::Origin::Runner &&
        (e.phase == df::Phase::Submit || e.phase == df::Phase::Retire)) {
      return {PullStatus::Error, error_codes::kKernelRequest, true, false,
              "Correct the reported tensor specification or parameter of what the kernel "
              "reads."};
    }
    if (e.phase == df::Phase::Process) {
      return {PullStatus::Error, error_codes::kInputShape, true, true, ""};
    }
    if (load == Load::Model) {
      return {PullStatus::Error, error_codes::kIoOpen, true, false,
              "Check the model package: the MLA does not load its model file."};
    }
    return {PullStatus::Error,
            load == Load::Kernel ? error_codes::kKernelRequest : error_codes::kPipelineShape, true,
            true, ""};
  case df::ErrorCode::ResourceExhausted:
    return {PullStatus::Error,
            e.origin == df::Origin::Runner ? error_codes::kDeviceMemoryExhausted
                                           : error_codes::kMemoryAllocationFailed,
            true, true, ""};
  case df::ErrorCode::Backpressure:
    // A push outcome (try_push false); a pull never returns it.
    return {PullStatus::Error, error_codes::kRuntimePull, false, true, ""};
  case df::ErrorCode::Timeout:
    // Origin Runner: a job the device did not finish in the Runner's own time (MlaOp). The
    // operator failed and its Session with it: the Run's terminal error, not a pull's deadline.
    if (e.origin == df::Origin::Runner) {
      return {PullStatus::Error, error_codes::kAcceleratorExecutionFailed, true, true, ""};
    }
    // An operator's: a job past OperatorSpec::job_timeout (Worker: a submitted job timed out). The
    // device holds the job: GStreamer meets the same hang, and says what it says
    // (GstErrorNormalizer).
    if (e.op != df::kNoOperator) {
      return {PullStatus::Error, error_codes::kOutputTimeout, true, false,
              "A timeout is not retirement: retain buffers until completion or verified device "
              "recovery."};
    }
    return {e.phase == df::Phase::Process ? PullStatus::Timeout : PullStatus::Error,
            error_codes::kRuntimePull, false, true, ""};
  case df::ErrorCode::Closed:
    // Closed and drained, refused after stop, a closed pool or port: one Closed for Core.
    return {PullStatus::Closed, error_codes::kRuntimePull, false, true, ""};
  case df::ErrorCode::Unsupported:
    if (load == Load::Model) {
      return {PullStatus::Error, error_codes::kDispatcherUnavailable, true, true, ""};
    }
    if (load == Load::Kernel) {
      return {PullStatus::Error, error_codes::kKernelUnsupported, true, true, ""};
    }
    return {PullStatus::Error,
            e.origin == df::Origin::Runner ? error_codes::kAcceleratorExecutionFailed
                                           : error_codes::kPipelineShape,
            true, true, ""};
  case df::ErrorCode::Stale:
    return {PullStatus::Error, error_codes::kInternalPluginFailure, true, true, ""};
  case df::ErrorCode::Unretired:
    return {PullStatus::Error, error_codes::kAcceleratorExecutionFailed, true, false, ""};
  case df::ErrorCode::Internal:
    return {PullStatus::Error,
            e.origin == df::Origin::Dataflow || e.origin == df::Origin::Core ||
                    e.origin == df::Origin::Application
                ? error_codes::kInternalPluginFailure
                : error_codes::kAcceleratorExecutionFailed,
            true, true, ""};
  }
  return {PullStatus::Error, error_codes::kInternalPluginFailure, true, true, ""};
}

} // namespace

bool dataflow_jpeg_refusal(const df::Error& error) noexcept {
  if (error.origin != df::Origin::Codecs || error.phase != df::Phase::Process ||
      error.message == nullptr) {
    return false;
  }
  const std::string_view text = error.message;
  return text.starts_with("DecodeOp: this JPEG is not carried") ||
         text.starts_with("DecodeOp: the JPEG's chroma");
}

bool dataflow_no_picture(const df::Error& error) noexcept {
  return error.origin == df::Origin::Codecs && error.message != nullptr &&
         std::string_view(error.message).starts_with("DecodeOp: the decoder made no picture");
}

DataflowErrorMapping map_dataflow_error(const df::Error& error) noexcept {
  return row(error);
}

std::string dataflow_error_text(const df::Error& error, std::string_view where) {
  std::string text(where);
  text += ": ";
  text += (error.message && *error.message) ? error.message : "runtime error";
  text += " (Dataflow backend)";
  return text;
}

std::string dataflow_queue_note(const df::Error& error, std::string_view queues) {
  if (error.code != df::ErrorCode::ResourceExhausted || queues.empty()) {
    return {};
  }
  return "The slots hold what waits in a Queue or is inside a video encoder as well, and fewer "
         "need less memory: node " +
         std::string(queues);
}

[[noreturn]] void throw_dataflow_error(const df::Error& error, std::string_view where,
                                       std::string_view detail, DataflowErrorSite site) {
  const DataflowErrorMapping mapping = map_dataflow_error(error);
  std::string summary = dataflow_error_text(error, where);
  if (!detail.empty()) {
    summary += "\n";
    summary += detail;
  }
  std::string action = mapping.hint;
  const auto add = [&action](const std::string& sentence) {
    action += action.empty() ? "" : " ";
    action += sentence;
  };
  if (site == DataflowErrorSite::FirstPush) {
    add("The input was bound by this push: declare the input's shape or build the Run with a "
        "seed, and this is found at Graph::build.");
  }
  if (mapping.backend_action &&
      (site != DataflowErrorSite::Running || error.code == df::ErrorCode::Unsupported)) {
    add(dataflow_backend_action(DataflowRemedy::Backend));
  }
  error_util::throw_session_error(mapping.code, summary, {}, action);
}

} // namespace simaai::neat::pipeline_internal

#endif // SIMANEAT_WITH_DATAFLOW
