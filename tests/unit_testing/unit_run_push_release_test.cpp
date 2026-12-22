// What ends a call that waits on a Run when the thread it waits for will never act, on Core's
// public API, on the process's backend (--backend=gstreamer|dataflow, set_backend). The same
// executable is registered once per backend.
//
// A blocking push waits for room, and a pull for an output, that another thread of the program
// makes. These cases are the ways that other thread goes away, and each must end the wait in
// bounded time on both backends:
// 1. close_input during a blocked push: the push returns false, Run::last_error() says the input
//    is closed, and what was accepted before is still pulled, in order, before the output is
//    Closed;
// 2. a consumer that calls a deprecated form while a push is blocked. On GStreamer the form works
//    (it takes an output, and the blocked push is accepted). On Dataflow the form fails at the
//    call and the Run ends with that error: the blocked push returns false, Run::last_error()
//    names the form, and every later pull and push says so;
// 3. a producer thread and a consumer thread, the consumer on the deprecated Run::pull(int) (the
//    shape of stress_run_async_pressure_test). On GStreamer every frame arrives. On Dataflow the
//    consumer's first pull throws and the producer's push returns false with the form's error:
//    both threads end;
// 4. a producer that calls a deprecated form while a pull waits. On GStreamer the pull gets the
//    frame. On Dataflow the push throws and the waiting pull returns PullStatus::Error with the
//    form's error.
// 5. a graph Run (named endpoints) whose consumer never pulls: the blocked push gives up after
//    the graph's push timeout (5 s) and returns false, the Run goes on, and a pull then makes
//    room for the next push. (A plain linear Run's push has no such timeout on either backend:
//    it waits until there is room, a close_input or a stop.)
// 6. a stop during a blocked push (unit_run_torture_test has the push's return): afterwards
//    Run::last_error() says "input is closed" on both backends, as after close_input.
// A stop during a pending pull is unit_run_torture_test's.
// A wait that does not end is reported and the process exits at once (std::_Exit), so a hang in
// one backend shows as a failure, not a ctest timeout.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

// The deprecated forms are what cases 2 to 4 call.
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

using sima_test::backend_name;
using sima_test::on_dataflow;

std::int64_t ms_since(Clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

// How long a released call may take to return: the Dataflow backend wakes it directly; GStreamer
// goes through its input thread and the pipeline.
std::chrono::milliseconds release_budget() {
  return on_dataflow() ? 1000ms : 5000ms;
}

[[noreturn]] void hang(const std::string& what) {
  std::cerr << "[FAIL] unit_run_push_release_test (" << backend_name() << "): " << what << "\n";
  std::_Exit(1);
}

Sample frame(int id) {
  Sample s;
  s.kind = SampleKind::Tensor;
  s.tensor = make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, static_cast<std::uint8_t>(id));
  s.frame_id = id;
  return s;
}

// The linear Input -> Output graph, seeded, RGB 32x24, Output max_buffers = `depth`,
// RunOptions::queue_depth = `depth`, Block. `bounded_appsrc`: max_bytes and block give
// GStreamer's appsrc a bound, so that a blocking push blocks after a few frames there too (the
// Dataflow backend's link bounds the queue at `depth` either way).
Run make_run(int depth, bool bounded_appsrc) {
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::RGB;
  in.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  if (bounded_appsrc) {
    in.max_bytes = 32U * 24U * 3U;
    in.block = true;
  }
  OutputOptions out;
  out.max_buffers = depth;
  out.drop = false;
  out.sync = false;
  Graph g;
  g.add(nodes::Input(in));
  g.add(nodes::Output(out));
  RunOptions opt;
  opt.queue_depth = depth;
  opt.overflow_policy = OverflowPolicy::Block;
  opt.startup_preflight = false;
  return g.build(TensorList{*frame(0).tensor}, opt);
}

// One call on its own thread, and how it ended.
template <class T> struct Call {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  std::optional<T> value;
  std::string error; ///< what() when the call threw

  // True when the call ended within `budget`.
  bool wait(std::chrono::milliseconds budget) {
    std::unique_lock<std::mutex> lock(mu);
    return cv.wait_for(lock, budget, [&] { return done; });
  }
};

template <class T> std::shared_ptr<Call<T>> start(std::function<T()> fn) {
  auto call = std::make_shared<Call<T>>();
  std::thread([call, fn = std::move(fn)] {
    std::optional<T> value;
    std::string error;
    try {
      value.emplace(fn());
    } catch (const std::exception& e) {
      error = e.what();
    }
    std::lock_guard<std::mutex> lock(call->mu);
    call->value = std::move(value);
    call->error = std::move(error);
    call->done = true;
    call->cv.notify_all();
  }).detach();
  return call;
}

// Pushes frames 1, 2, ... until one push does not return within 300 ms: that push is blocked on a
// full Run. `accepted`: how many returned true before it.
std::shared_ptr<Call<bool>> block_a_push(Run& run, int& accepted) {
  constexpr int kMaxFrames = 64;
  for (accepted = 0; accepted < kMaxFrames;) {
    const Sample s = frame(accepted + 1);
    auto push = start<bool>([&run, s] { return run.push(Sample{s}); });
    if (!push->wait(300ms)) {
      return push;
    }
    require(push->error.empty() && push->value == true,
            "a push before the Run filled was refused: " + push->error);
    ++accepted;
  }
  require(false, "no push blocked within " + std::to_string(kMaxFrames) + " frames");
  return nullptr;
}

const char* const kPullForm = "Run::pull(int) is deprecated and is not carried by the Dataflow "
                              "backend: use Run::pull(std::chrono::milliseconds)";

// 1. close_input during a blocked push.
void close_input_ends_a_blocked_push() {
  Run run = make_run(1, /*bounded_appsrc=*/true);
  int accepted = 0;
  const auto blocked = block_a_push(run, accepted);
  const auto t0 = Clock::now();
  run.close_input();
  if (!blocked->wait(release_budget())) {
    hang("close_input: the blocked push did not return within " +
         std::to_string(release_budget().count()) + " ms");
  }
  require(blocked->error.empty() && blocked->value == false,
          "close_input: the blocked push returns false; error='" + blocked->error + "'");
  require(ms_since(t0) < release_budget().count(), "close_input waited behind the blocked push");
  require_contains(run.last_error(), "input is closed",
                   "close_input: Run::last_error says why the push was refused");
  for (int i = 1; i <= accepted; ++i) {
    Sample s;
    PullError err;
    const PullStatus status = run.pull(5000, s, &err);
    require(status == PullStatus::Ok && s.frame_id == i,
            "close_input: accepted frame " + std::to_string(i) + " is still pulled, in order; " +
                "status " + std::to_string(static_cast<int>(status)) + " frame " +
                std::to_string(s.frame_id) + " " + err.message);
  }
  Sample s;
  PullError err;
  require(run.pull(5000, s, &err) == PullStatus::Closed,
          "close_input: Closed after the accepted frames; " + err.message);
  run.close();
}

// 2. a consumer's deprecated pull while a push is blocked.
void deprecated_pull_ends_a_blocked_push() {
  Run run = make_run(1, /*bounded_appsrc=*/true);
  int accepted = 0;
  const auto blocked = block_a_push(run, accepted);
  if (!on_dataflow()) {
    // The form works: it takes the first output, which makes room for the blocked push.
    const std::optional<Sample> out = run.pull(5000);
    require(out.has_value() && out->frame_id == 1, "the deprecated pull returns the first frame");
    if (!blocked->wait(release_budget())) {
      hang("the blocked push was not accepted after a pull made room");
    }
    require(blocked->error.empty() && blocked->value == true,
            "the blocked push is accepted once a pull made room; error='" + blocked->error + "'");
    run.stop();
    run.close();
    return;
  }
  const auto t0 = Clock::now();
  require_neat_error([&] { (void)run.pull(5000); }, error_codes::kPipelineShape, kPullForm);
  if (!blocked->wait(release_budget())) {
    hang("the blocked push did not return within " + std::to_string(release_budget().count()) +
         " ms of the consumer's failed call");
  }
  require(blocked->error.empty() && blocked->value == false,
          "the blocked push returns false; error='" + blocked->error + "'");
  require(ms_since(t0) < release_budget().count(), "the failed call waited behind the push");
  require_contains(run.last_error(), kPullForm, "Run::last_error names the failed form");
  require(!run.running() && !run.can_push() && !run.can_pull(), "the Run ended");
  // Every later call says why, whatever its form (a frame the Run still held may come first).
  Result<TensorList> later = run.pull(50ms);
  int still_held = 0;
  for (; later.ok() && still_held < accepted + 1; ++still_held) {
    later = run.pull(50ms);
  }
  std::cout << "[INFO] " << backend_name() << ": " << still_held
            << " frame(s) were still pulled after the Run ended\n";
  require(later.status() == PullStatus::Error &&
              later.error().code == error_codes::kPipelineShape &&
              later.error().message.find(kPullForm) != std::string::npos,
          "a later pull gives the Run's error; status " +
              std::to_string(static_cast<int>(later.status())) + " " + later.error().message);
  require(!run.push(Sample{frame(99)}), "a later push is refused");
  require_neat_error([&] { (void)run.pull(5000); }, error_codes::kPipelineShape, kPullForm);
  require_contains(run.last_error(), kPullForm, "the Run keeps its first error");
  run.close();
}

// 3. a producer thread and a consumer thread, the consumer on the deprecated Run::pull(int).
void producer_and_deprecated_consumer() {
  constexpr int kFrames = 96;
  Run run = make_run(8, /*bounded_appsrc=*/false);
  std::atomic<int> pushed{0};
  std::atomic<int> pulled{0};
  std::atomic<bool> producer_done{false};
  const auto t0 = Clock::now();
  // Each returns its error: empty when its loop ended as the program meant it to.
  auto producer = start<std::string>([&] {
    for (int i = 1; i <= kFrames; ++i) {
      if (!run.push(Sample{frame(i)})) {
        return "push failed: " + run.last_error();
      }
      ++pushed;
    }
    run.close_input();
    producer_done = true;
    return std::string{};
  });
  auto consumer = start<std::string>([&] {
    const auto deadline = Clock::now() + 20s;
    while (Clock::now() < deadline) {
      if (run.pull(100).has_value()) {
        ++pulled;
      }
      if (producer_done.load() && pulled.load() >= pushed.load()) {
        return std::string{};
      }
    }
    return std::string("the consumer's deadline passed");
  });
  if (!consumer->wait(25000ms)) {
    hang("the consumer thread did not end");
  }
  if (!producer->wait(on_dataflow() ? release_budget() : 25000ms)) {
    hang("the producer thread did not end after the consumer did (it pushed " +
         std::to_string(pushed.load()) + " of " + std::to_string(kFrames) + " frames)");
  }
  if (!on_dataflow()) {
    require(consumer->error.empty() && consumer->value->empty(),
            "the consumer ends cleanly: " + consumer->error + consumer->value.value_or(""));
    require(producer->error.empty() && producer->value->empty(),
            "the producer ends cleanly: " + producer->error + producer->value.value_or(""));
    require(pushed.load() == kFrames && pulled.load() == kFrames, "every frame arrives");
    run.close();
    return;
  }
  require_contains(consumer->error, kPullForm, "the consumer's deprecated pull fails at the call");
  require(producer->error.empty() && producer->value.has_value(), "the producer's push returns");
  require_contains(*producer->value, std::string("push failed: [") + error_codes::kPipelineShape,
                   "the producer's push returns false with the Run's error");
  require_contains(*producer->value, kPullForm, "the producer's error names the failed form");
  require(pushed.load() < kFrames, "the Run ended before every frame was pushed");
  require(ms_since(t0) < 5000, "both threads ended in bounded time");
  run.close();
}

// 4. a producer's deprecated push while a pull waits.
void deprecated_push_ends_a_waiting_pull() {
  constexpr const char* kPushForm =
      "Run::push(std::string_view, const std::vector<cv::Mat>&) is deprecated and is not carried "
      "by the Dataflow backend: use Run::push(input_name, TensorList{";
  InputOptions image;
  image.payload_type = PayloadType::Image;
  image.format = FormatTag::BGR;
  image.width = 32;
  image.height = 24;
  Graph g;
  g.add(nodes::Input("image", image));
  g.add(nodes::Output("out"));
  RunOptions opt;
  opt.overflow_policy = OverflowPolicy::Block;
  Run run = g.build(opt);
  const cv::Mat mat(24, 32, CV_8UC3, cv::Scalar(1, 2, 3));
  // One round trip first, so that GStreamer's pipeline is live when the pull below starts.
  require(run.push("image", TensorList{Tensor::from_cv_mat(mat, ImageSpec::PixelFormat::BGR,
                                                           TensorMemory::CPU)}),
          "the warm-up push");
  require(run.pull("out", 5000ms).ok(), "the warm-up pull");
  auto waiting = start<PullStatus>([&] {
    Sample s;
    PullError err;
    const PullStatus status = run.pull("out", 20000, s, &err);
    if (status == PullStatus::Error) {
      throw std::runtime_error(err.code + " " + err.message);
    }
    return status;
  });
  require(!waiting->wait(150ms), "the pull waits: nothing was pushed");
  const std::vector<cv::Mat> mats{mat};
  if (!on_dataflow()) {
    require(run.push("image", mats), "the deprecated push works");
    if (!waiting->wait(release_budget())) {
      hang("the waiting pull did not get the pushed frame");
    }
    require(waiting->error.empty() && waiting->value == PullStatus::Ok,
            "the waiting pull gets the frame: " + waiting->error);
    run.close();
    return;
  }
  require_neat_error([&] { (void)run.push("image", mats); }, error_codes::kPipelineShape,
                     kPushForm);
  if (!waiting->wait(release_budget())) {
    hang("the waiting pull did not return within " + std::to_string(release_budget().count()) +
         " ms of the producer's failed call");
  }
  require(!waiting->value.has_value(), "the waiting pull ends with the Run's error");
  require_contains(waiting->error, std::string(error_codes::kPipelineShape) + " ",
                   "the waiting pull's error has the failed call's code");
  require_contains(waiting->error, kPushForm, "the waiting pull's error names the failed form");
  require_contains(run.last_error(), kPushForm, "Run::last_error names the failed form");
  run.close();
}

// 5. a graph Run whose consumer never pulls.
void graph_push_gives_up_after_its_timeout() {
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::RGB;
  in.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  in.width = 32;
  in.height = 24;
  OutputOptions out;
  out.max_buffers = 1;
  Graph g;
  g.add(nodes::Input("image", in));
  g.add(nodes::Output("out", out));
  RunOptions opt;
  opt.queue_depth = 1;
  opt.overflow_policy = OverflowPolicy::Block;
  Run run = g.build(opt);
  // Frames 1, 2, ... until a push is still waiting after 300 ms.
  constexpr int kMaxFrames = 64;
  int accepted = 0;
  std::shared_ptr<Call<bool>> blocked;
  Clock::time_point t0;
  for (; accepted < kMaxFrames && !blocked;) {
    const Sample s = frame(accepted + 1);
    t0 = Clock::now();
    auto push = start<bool>([&run, s] { return run.push("image", Sample{s}); });
    if (!push->wait(300ms)) {
      blocked = push;
      break;
    }
    require(push->error.empty() && push->value == true,
            "graph: a push before the Run filled was refused: " + push->error);
    ++accepted;
  }
  require(blocked != nullptr,
          "graph: no push blocked within " + std::to_string(kMaxFrames) + " frames");
  if (!blocked->wait(8000ms)) {
    hang("graph: the blocked push did not give up within 8 s (the push timeout is 5 s)");
  }
  const std::int64_t waited = ms_since(t0);
  require(blocked->error.empty() && blocked->value == false,
          "graph: the push that found no room returns false; error='" + blocked->error + "'");
  require(waited >= 4500 && waited < 8000,
          "graph: the push gave up after the push timeout; it waited " + std::to_string(waited) +
              " ms");
  std::cout << "[INFO] " << backend_name() << ": a graph Run's push gave up after " << waited
            << " ms with " << accepted << " frames accepted\n";
  // The Run goes on: its first frame is pulled, and a push finds the room that made.
  require(run.running() && run.can_push(), "graph: the Run goes on after the refused push");
  Sample first;
  PullError err;
  require(run.pull("out", 5000, first, &err) == PullStatus::Ok && first.frame_id == 1,
          "graph: the first frame is pulled after the refused push; " + err.message);
  auto again = start<bool>([&run] { return run.push("image", Sample{frame(77)}); });
  if (!again->wait(release_budget() + 6000ms)) {
    hang("graph: a push after a pull made room did not return");
  }
  require(again->error.empty() && again->value == true,
          "graph: a push is accepted once a pull made room; error='" + again->error + "'");
  run.stop();
  run.close();
}

// 6. what Run::last_error says after a stop ended a blocked push.
void stop_names_the_refused_push() {
  Run run = make_run(1, /*bounded_appsrc=*/true);
  int accepted = 0;
  const auto blocked = block_a_push(run, accepted);
  run.stop();
  if (!blocked->wait(release_budget())) {
    hang("stop: the blocked push did not return");
  }
  require(blocked->error.empty() && blocked->value == false,
          "stop: the blocked push returns false");
  require_contains(run.last_error(), "input is closed",
                   "stop: Run::last_error says why the push was refused");
  run.close();
}

} // namespace

RUN_BACKEND_TEST("unit_run_push_release_test", ([] {
                   std::cout << "[INFO] backend=" << backend_name() << "\n";
                   close_input_ends_a_blocked_push();
                   deprecated_pull_ends_a_blocked_push();
                   producer_and_deprecated_consumer();
                   deprecated_push_ends_a_waiting_pull();
                   graph_push_gives_up_after_its_timeout();
                   stop_names_the_refused_push();
                 }));
