#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include <cstdint>
#include <string_view>

namespace simaai::neat::runtime {

// Run's deprecated forms (Run.h, [[deprecated]]). On the GStreamer backend a form works, with one
// runtime warning per form and process on the application's first call of it; on the Dataflow
// backend the call fails before anything is pushed or pulled, and the Run ends with that error.
// Core's own calls go through run_internal:: and do neither.
enum class DeprecatedRunApi : std::uint8_t {
  PushMats,          // push(const std::vector<cv::Mat>&)
  PushMatsNamed,     // push(std::string_view, const std::vector<cv::Mat>&)
  TryPushMats,       // try_push(const std::vector<cv::Mat>&)
  TryPushMatsNamed,  // try_push(std::string_view, const std::vector<cv::Mat>&)
  PullOptional,      // pull(int) -> std::optional<Sample>
  PullOptionalNamed, // pull(std::string_view, int) -> std::optional<Sample>
  PullTensors,       // pull_tensors(int)
  PullTensorsNamed,  // pull_tensors(std::string_view, int)
  PullSamples,       // pull_samples(int)
  PullSamplesNamed,  // pull_samples(std::string_view, int)
  Count,
};

struct RunCore;

// The application's call of `api` on the Run `run` (null: an empty or closed Run). On the Dataflow
// backend (the process's: a Run is on the backend the process runs on) it throws
// throw_deprecated_on_dataflow's error for the form. Otherwise it writes
// "[WARN] Run::<form> is deprecated ...; use <replacement>. <deprecated_not_on_dataflow()>" to
// stderr the first time it is called for `api` in this process (any thread), and nothing
// afterwards.
void deprecated_call(DeprecatedRunApi api, RunCore* run);

// A deprecated form called on the Dataflow backend. Throws the NeatError
// (misconfig.pipeline_shape) "<form> is deprecated and is not carried by the Dataflow backend: use
// <replacement>." whose hint says that the form works on the GStreamer backend and names the call
// that selects it. The program cannot go on with this Run, so the error is also the Run's: before
// the throw `run` (when not null) takes it as its terminal error and stops. A push or a pull of
// another thread that waits on the Run, for room or for an output that the failed call's thread
// would have made, then returns instead of waiting for ever, and Run::last_error() says why. The
// Python bindings call it with the Python names.
[[noreturn]] void throw_deprecated_on_dataflow(std::string_view form, std::string_view replacement,
                                               RunCore* run);

// The sentence a deprecation warning ends with: "It does not work on the Dataflow backend, which
// is the default." in a library built with the Dataflow backend (it is the default there), "It
// does not work on the Dataflow backend." in one built without it.
const char* deprecated_not_on_dataflow() noexcept;

} // namespace simaai::neat::runtime
