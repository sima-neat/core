#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <string>
#include <thread>

namespace {

using namespace simaai::neat;

// A caps request that the converter in front of the capsfilter cannot satisfy. The failure happens
// in a streaming thread behind a Neat async queue, so no bus error is posted while the input is
// open.
constexpr const char* kUnsatisfiableCaps =
    "videoconvert ! capsfilter caps=\"video/x-raw,format=RGB,interlace-mode=interleaved\"";

constexpr int kPullTimeoutMs = 5000;
constexpr int kMaxErrorLatencyMs = 4000;
constexpr int kMaxBuildMs = 8000;

Run build_failing_run(const Tensor& frame) {
  Graph graph("open_input_caps_error");
  graph.add(nodes::Input("in"));
  graph.add(nodes::Custom(kUnsatisfiableCaps));
  graph.add(nodes::Output());
  Run run = graph.build(TensorList{frame});
  require(run.push(TensorList{frame}), "push of the first frame should be accepted");
  return run;
}

long elapsed_since_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                               start)
      .count();
}

// Runs `op`, requires it to raise a NeatError with the media caps code and returns the error text.
// Any other outcome fails the test with a message naming `what`.
template <typename Op> std::string expect_caps_error(const std::string& what, Op&& op) {
  try {
    op();
  } catch (const NeatError& e) {
    require(e.report().error_code == error_codes::kMediaCaps,
            what + " raised error_code '" + e.report().error_code + "', expected " +
                error_codes::kMediaCaps);
    return e.what();
  }
  require(false, what + " did not raise the caps negotiation error");
  return {};
}

// The first reported error stays the Run's error: pulling again and closing the input must not turn
// it into a sample, a timeout or a different code.
void check_first_error_is_kept(Run& run, const std::string& first_message) {
  Sample sample;
  PullError err;
  require(run.pull(kPullTimeoutMs, sample, &err) == PullStatus::Error,
          "status pull should report Error once the failure was raised");
  require(err.code == error_codes::kMediaCaps, "status pull error_code was '" + err.code + "'");

  run.close_input();

  expect_caps_error("pull() after close_input()", [&] { run.pull(kPullTimeoutMs); });
  require(run.last_error() == first_message, "last_error() changed after close_input()");
}

// An infinite wait must end with the error instead of blocking for as long as the input is open.
void check_infinite_pull_raises(const Tensor& frame) {
  Run run = build_failing_run(frame);
  const auto start = std::chrono::steady_clock::now();
  expect_caps_error("pull(-1)", [&] { run.pull(-1); });
  require(elapsed_since_ms(start) < kMaxErrorLatencyMs, "pull(-1) raised too late");
  run.close();
}

// With an unnamed Input the build preflight pulls the seed itself; it must report the caps failure
// instead of waiting out its own timeout.
void check_unnamed_input_build_fails_fast(const Tensor& frame) {
  Graph graph("open_input_caps_error_unnamed");
  graph.add(nodes::Input());
  graph.add(nodes::Custom(kUnsatisfiableCaps));
  graph.add(nodes::Output());

  const auto start = std::chrono::steady_clock::now();
  expect_caps_error("build()", [&] {
    Run run = graph.build(TensorList{frame});
    run.close();
  });
  require(elapsed_since_ms(start) < kMaxBuildMs,
          "build() reported the failure only after its own timeout");
}

constexpr int kParkedFailureSettleMs = 500;

// Source-only graph (no Input), so the Run is pull-only. Three frames with complete caps fill the
// output queue (two slots, blocking) and the worker, so nothing consumes the bus. The fourth
// frame loses its framerate and interlace mode, which the converter in front of the capsfilter
// cannot satisfy; that failure stays parked behind a Neat async queue without a bus error.
Run build_pull_only_failing_run() {
  Graph graph("open_input_caps_error_pull_only");
  graph.add(nodes::Custom(
      "videotestsrc num-buffers=3 ! video/x-raw,format=RGB,width=320,height=240,framerate=30/1 ! "
      "cc. "
      "videotestsrc num-buffers=1 ! video/x-raw,format=RGB,width=320,height=240,framerate=30/1 ! "
      "capssetter replace=true caps=video/x-raw,format=RGB,width=320,height=240 ! cc. "
      "concat name=cc",
      InputRole::Source));
  graph.add(nodes::Custom(kUnsatisfiableCaps));
  graph.add(nodes::Output(OutputOptions::EveryFrame(2)));
  return graph.build();
}

// The failure is still raised by an ordinary pull() on the pull-only Run.
void check_pull_only_pull_raises() {
  Run run = build_pull_only_failing_run();
  expect_caps_error("pull-only pull()", [&] {
    for (int i = 0; i < 10; ++i) {
      run.pull(kPullTimeoutMs);
    }
  });
  run.close();
}

// Closing a pull-only Run must finish teardown even though the parked caps failure was never
// pulled.
void check_pull_only_close_finishes_teardown() {
  Run run = build_pull_only_failing_run();
  std::this_thread::sleep_for(std::chrono::milliseconds(kParkedFailureSettleMs));
  try {
    run.close();
  } catch (const NeatError& e) {
    require(false, std::string("close() threw '") + e.what() + "' instead of finishing teardown");
  }
}

// Destroying such a Run without an explicit close() must not end the process.
void check_pull_only_destruction_is_safe() {
  {
    Run run = build_pull_only_failing_run();
    std::this_thread::sleep_for(std::chrono::milliseconds(kParkedFailureSettleMs));
  }
}

} // namespace

RUN_TEST("open_input_caps_error_regression_test", ([] {
           const Tensor frame = make_color_tensor(320, 240, ImageSpec::PixelFormat::RGB, 0x40);
           Run run = build_failing_run(frame);

           // The input stays open on purpose: a negotiation failure must reach the caller anyway.
           const auto start = std::chrono::steady_clock::now();
           const std::string raised =
               expect_caps_error("pull() with the input open", [&] { run.pull(kPullTimeoutMs); });
           const auto elapsed_ms = elapsed_since_ms(start);

           require(elapsed_ms < kMaxErrorLatencyMs,
                   "pull() raised only after " + std::to_string(elapsed_ms) + " ms");
           require(!run.last_error().empty(), "last_error() is empty after pull() raised");
           require(run.last_error() == raised, "last_error() differs from the raised message");

           check_first_error_is_kept(run, raised);
           run.close();

           check_infinite_pull_raises(frame);
           check_unnamed_input_build_fails_fast(frame);
           check_pull_only_close_finishes_teardown();
           check_pull_only_pull_raises();
           check_pull_only_destruction_is_safe();
         }));
