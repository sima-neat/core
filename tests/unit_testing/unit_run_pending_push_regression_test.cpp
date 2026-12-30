#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "graph/StageExecutor.h"
#include "graph/nodes/FanOut.h"
#include "graph/nodes/JoinBundle.h"
#include "graph/nodes/StageNode.h"
#include "graph/nodes/StreamScheduler.h"
#include "graphs/Fragments.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorCore.h"
#include "pipeline/runtime/ExecutionGraphRuntime.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "runtime_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core.hpp>
#endif

#include <gst/gst.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kTimeoutMs = 3000;
constexpr int kGuardMs = 20000;
constexpr int kBurst = 64;
constexpr int kRounds = 20;
constexpr const char* kProbeName = "pending_probe";

Tensor frame(uint8_t value) {
  return make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, value);
}

// A Sample that carries the frame; a non-negative input_seq is a caller-supplied number.
Sample frame_sample(uint8_t value, int64_t input_seq = -1) {
  Sample sample = sample_from_tensors(TensorList{frame(value)});
  sample.input_seq = input_seq;
  return sample;
}

// A 32x32 frame: pushed after frame(), it changes the input size.
Sample small_sample(uint8_t value, int64_t input_seq = -1) {
  Sample sample = sample_from_tensors(
      TensorList{make_color_tensor(32, 32, ImageSpec::PixelFormat::RGB, value)});
  sample.input_seq = input_seq;
  return sample;
}

uint8_t first_byte(const TensorList& outputs, const std::string& what) {
  require(outputs.size() == 1, what + ": expected exactly one output tensor");
  const auto bytes = outputs.front().copy_payload_bytes();
  require(!bytes.empty(), what + ": output payload is empty");
  return bytes.front();
}

InputOptions rgb_input() {
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.max_width = 96;
  input.max_height = 96;
  input.max_depth = 3;
  return input;
}

// Named endpoints keep the graph runtime instead of the single-pipeline Run.
Run make_named_run(const RunOptions& options = RunOptions{}) {
  Graph graph;
  graph.add(nodes::Input("image", rgb_input()));
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(128)));
  return graph.build(TensorList{frame(0x01)}, options);
}

// run() returns the next output in order, so it must refuse while an earlier push() has an output
// nobody pulled, instead of returning that earlier input's output.
void run_refuses_after_unpulled_push(Run run, const std::string& label) {
  require(first_byte(run.run(TensorList{frame(0x22)}, kTimeoutMs), label + ": first run()") == 0x22,
          label + ": first run() returned the wrong output");
  require(run.push(TensorList{frame(0x11)}), label + ": push was not accepted");

  bool refused = false;
  std::string message;
  try {
    const TensorList got = run.run(TensorList{frame(0x33)}, kTimeoutMs);
    message = "run() returned an output (first byte " +
              std::to_string(got.empty() ? -1 : int(first_byte(got, label))) +
              ", expected a refusal; 17 is the earlier pushed input)";
  } catch (const std::runtime_error& error) {
    refused = true;
    message = error.what();
  }
  require(refused, label + ": " + message);
  require_contains(message, "Run::run", label + ": refusal should name Run::run");
  require_contains(message, "runtime.pull", label + ": refusal should carry the runtime.pull code");
  require(run.last_error().empty(), label + ": the refusal must not record a Run error");

  // The pushed output stays pullable, and the refused call submitted nothing.
  require(first_byte(run.pull_tensors(kTimeoutMs), label + ": pull()") == 0x11,
          label + ": pull() lost the pushed output");
  require(first_byte(run.run(TensorList{frame(0x33)}, kTimeoutMs), label + ": run() after pull") ==
              0x33,
          label + ": run() after the pull returned another input's output");
  require(run.pull_tensors(0).empty(), label + ": an output was left queued");
  require(run.last_error().empty(), label + ": the Run recorded an error");
}

// True when submit() is refused because earlier pushed outputs are unpulled; `tail` is a fragment
// the message must also carry.
template <class Submit> bool is_refusal(Submit submit, const char* tail = nullptr) {
  try {
    submit();
  } catch (const std::runtime_error& error) {
    require_contains(error.what(), "Run::run", "refusal should name Run::run");
    require_contains(error.what(), "runtime.pull", "refusal should carry the runtime.pull code");
    require_contains(error.what(), "have not been pulled", "a timed-out run() is not a refusal");
    if (tail != nullptr) {
      require_contains(error.what(), tail, "refusal should carry its Run-kind tail");
    }
    return true;
  }
  return false;
}

bool run_is_refused(Run& run, uint8_t value, const char* tail = nullptr) {
  return is_refusal([&] { (void)run.run(TensorList{frame(value)}, kTimeoutMs); }, tail);
}

void require_refused(Run& run, const std::string& label) {
  require(run_is_refused(run, 0x44), label + ": run() must be refused");
}

// Pulling one of several pushed outputs must not lift the refusal; only the last pull does.
void run_waits_for_every_push(Run run, const std::string& label) {
  for (uint8_t value : {0x11, 0x12, 0x13}) {
    require(run.push(TensorList{frame(value)}), label + ": push was not accepted");
  }
  require(first_byte(run.pull_tensors(kTimeoutMs), label + ": pull 1") == 0x11,
          label + ": first pull returned the wrong output");
  require(run_is_refused(run, 0x44), label + ": run() must stay refused with two outputs left");
  require(first_byte(run.pull_tensors(kTimeoutMs), label + ": pull 2") == 0x12,
          label + ": second pull returned the wrong output");
  require(run_is_refused(run, 0x44), label + ": run() must stay refused with one output left");
  require(first_byte(run.pull_tensors(kTimeoutMs), label + ": pull 3") == 0x13,
          label + ": third pull returned the wrong output");
  require(first_byte(run.run(TensorList{frame(0x44)}, kTimeoutMs), label + ": run()") == 0x44,
          label + ": run() after the last pull returned another input's output");
}

RunOptions depth_one_options(OverflowPolicy policy) {
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  options.advanced.copy_input = true;
  return options;
}

Run make_drop_run(const RunOptions& options) {
  Graph graph;
  graph.add(nodes::Input(rgb_input()));
  graph.add(nodes::Output(OutputOptions::EveryFrame(128)));
  return graph.build(TensorList{frame(0x01)}, options);
}

// run() must return its own output, not be refused as if earlier pushes were still pending.
void require_run_works(Run& run, const std::string& label) {
  try {
    require(first_byte(run.run(TensorList{frame(0x33)}, kTimeoutMs), label + ": run()") == 0x33,
            label + ": run() returned another input's output");
  } catch (const std::runtime_error& error) {
    require(false, label + ": run() was refused: " + error.what());
  }
  require(run.last_error().empty(), label + ": the Run recorded an error");
}

// run() must time out: nothing it submits produces an output within `timeout_ms`.
template <class Submit> void require_timeout(Submit submit, const std::string& label) {
  require(sima_test::throws_with(submit, "status=Timeout"), label + ": run() should time out");
}

// First byte of the next default output, or -1 when nothing arrives in time.
int pulled_or_none(Run& run) {
  const TensorList got = run.pull_tensors(kTimeoutMs);
  if (got.size() != 1) {
    return -1;
  }
  const auto bytes = got.front().copy_payload_bytes();
  return bytes.empty() ? -1 : bytes.front();
}

// Same as pulled_or_none for the named "out" endpoint.
int pulled_named_or_none(Run& run) {
  Sample sample;
  PullError error;
  if (run.pull("out", kTimeoutMs, sample, &error) != PullStatus::Ok) {
    return -1;
  }
  return first_byte(tensors_from_sample(sample, true), "named pull");
}

// Pulls until the value `last` arrives; fails when an output is missing before it.
int pull_until(Run& run, int last, const std::string& label) {
  int pulled_count = 0;
  for (int got = -1; got != last;) {
    got = pulled_or_none(run);
    require(got >= 0, label + ": an output was lost before the newest one");
    ++pulled_count;
  }
  return pulled_count;
}

// KeepLatest evicts the oldest queued input; pulling every remaining output then clears all earlier
// pushed inputs, evicted ones included. Caller-numbered inputs are counted, not compared. `named`
// evicts from the graph runtime's public input queue instead of the single-pipeline one.
void run_works_after_input_evictions(bool caller_numbered, bool named) {
  const std::string label =
      std::string(caller_numbered ? "caller input eviction" : "input eviction") +
      (named ? " named" : "");
  const RunOptions options = depth_one_options(OverflowPolicy::KeepLatest);
  Run run = named ? make_named_run(options) : make_drop_run(options);
  int last = 0;
  while (last < 250 && run_internal::stats(run).inputs_dropped == 0) {
    ++last;
    const uint8_t value = uint8_t(last);
    const bool accepted =
        named ? (caller_numbered ? run.try_push("image", frame_sample(value, 1000 + last))
                                 : run.try_push("image", TensorList{frame(value)}))
              : (caller_numbered ? run.try_push(frame_sample(value, 1000 + last))
                                 : run.try_push(TensorList{frame(value)}));
    require(accepted, label + ": push refused");
  }
  require(run_internal::stats(run).inputs_dropped > 0, label + ": no input was evicted");
  (void)pull_until(run, last, label);
  require(run_internal::stats(run).outputs_dropped == 0, label + ": an output was dropped as well");
  require_run_works(run, label);
}

// DropIncoming rejects pushes without accepting them: they never produce an output and are not
// pending, so run() must work once the accepted ones are pulled.
void run_works_after_rejected_pushes(bool named) {
  const RunOptions options = depth_one_options(OverflowPolicy::DropIncoming);
  const std::string label = named ? "rejected graph pushes" : "rejected pushes";
  Run run = named ? make_named_run(options) : make_drop_run(options);
  int accepted = 0;
  while (accepted < 16384 && (named ? run.try_push("image", TensorList{frame(0x11)})
                                    : run.try_push(TensorList{frame(0x11)}))) {
    ++accepted;
  }
  require(accepted > 0 && accepted < 16384, label + ": no push was rejected");
  for (int i = 0; i < accepted; ++i) {
    require((named ? pulled_named_or_none(run) : pulled_or_none(run)) == 0x11,
            label + ": an accepted input has no output");
  }
  require_run_works(run, label);
}

// A rejected push that carried its own number must not switch the Run to counting: a later push
// is still refused by number and run() works once its output is pulled.
void numbers_survive_rejected_caller_numbered_push() {
  const std::string label = "rejected caller-numbered graph push";
  Run run = make_named_run(depth_one_options(OverflowPolicy::DropIncoming));
  int accepted = 0;
  for (int rejected = 0; accepted < 16384 && rejected < 2;) {
    if (run.try_push("image", TensorList{frame(0x11)})) {
      ++accepted;
      rejected = 0;
    } else {
      ++rejected;
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
  require(accepted > 0 && accepted < 16384, label + ": no push was rejected");
  require(!run.try_push("image", frame_sample(0x20, 7)),
          label + ": the caller-numbered push was accepted");
  for (int i = 0; i < accepted; ++i)
    require(pulled_named_or_none(run) == 0x11, label + ": an accepted input has no output");
  require_run_works(run, label);
  require(run.try_push("image", TensorList{frame(0x12)}), label + ": push refused");
  require(run_is_refused(run, 0x44, "stays unpulled until"), label + ": run() must be refused");
  require(pulled_named_or_none(run) == 0x12, label + ": pushed output lost");
  require_run_works(run, label);
}

// A recorded run error is reported by the normal run() path, not replaced by the refusal.
void recorded_error_wins_over_refusal() {
  Run run = sima_test::make_async_rgb_run(frame(0x01));
  require(run.push(TensorList{frame(0x11)}), "push was not accepted");
  run.close_input();
  require(!run.push(TensorList{frame(0x12)}), "push after close_input should be refused");
  require(!run.last_error().empty(), "the refused push should record an error");
  bool threw = false;
  try {
    (void)run.run(TensorList{frame(0x33)}, kTimeoutMs);
  } catch (const std::runtime_error& error) {
    threw = true;
    require(std::string(error.what()).find("have not been pulled") == std::string::npos,
            std::string("run() raised the refusal instead of the recorded error: ") + error.what());
  }
  require(threw, "run() on a closed input should throw");
}

// One push overload per row; each is followed by a refused run(), the pull, and a working run().
struct PushCase {
  const char* label;
  Run (*make)();
  bool (*push)(Run&);
  bool named;
};

Run make_rgb_run() {
  return sima_test::make_async_rgb_run(frame(0x01));
}

Run make_block_run() {
  return make_drop_run(depth_one_options(OverflowPolicy::Block));
}

// Pushes the output of an earlier push() back in as a holder.
bool push_output_holder(Run& run) {
  require(run.push(TensorList{frame(0x11)}), "holder: seed push was not accepted");
  const std::optional<Sample> seeded = run.pull(kTimeoutMs);
  require(seeded.has_value(), "holder: seed output is missing");
  const TensorList tensors = tensors_from_sample(*seeded, true);
  require(!tensors.empty() && tensors.front().storage && tensors.front().storage->holder,
          "holder: the output is not holder-backed");
  return run.push_holder(tensors.front().storage->holder);
}

void push_overloads() {
  const PushCase cases[] = {
      {"push(Sample)", make_rgb_run, [](Run& r) { return r.push(frame_sample(0x11)); }, false},
#if defined(SIMA_WITH_OPENCV)
      {"push(cv::Mat)", make_rgb_run,
       [](Run& r) {
         return r.push(std::vector<cv::Mat>{cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(0x11))});
       },
       false},
#endif
      {"push_holder", make_block_run, push_output_holder, false},
      {"named push(TensorList)", [] { return make_named_run(); },
       [](Run& r) { return r.push("image", TensorList{frame(0x11)}); }, true},
      {"named push(Sample)", [] { return make_named_run(); },
       [](Run& r) { return r.push("image", frame_sample(0x11)); }, true},
  };
  for (const PushCase& c : cases) {
    Run run = c.make();
    require(c.push(run), std::string(c.label) + ": push was not accepted");
    require_refused(run, c.label);
    require((c.named ? pulled_named_or_none(run) : pulled_or_none(run)) == 0x11,
            std::string(c.label) + ": pull returned the wrong output");
    require_run_works(run, c.label);
  }
}

// One thread pushes while this one pulls; whatever the interleaving, run() must work after.
template <class Push, class Pull>
void burst_rounds(Run& run, const std::string& label, Push push, Pull pull) {
  for (int round = 0; round < kRounds; ++round) {
    auto pusher = std::async(std::launch::async, [&] {
      for (int i = 1; i <= kBurst; ++i) {
        if (!push(run, uint8_t(i))) {
          return false;
        }
      }
      return true;
    });
    bool in_order = true;
    for (int i = 1; i <= kBurst && in_order; ++i) {
      in_order = pull(run) == i;
    }
    if (!in_order) {
      run.stop(); // unblocks a pusher stuck on a full queue
    }
    pusher.wait();
    require(in_order, label + ": outputs were lost or out of order");
    require(pusher.get(), label + ": a push was not accepted");
    require_run_works(run, label);
    require(run.pull_tensors(0).empty(), label + ": an output was left queued");
  }
}

void threads_single() {
  Run run = sima_test::make_async_rgb_run(frame(0x01));
  burst_rounds(
      run, "threads single",
      [](Run& run, uint8_t value) { return run.push(TensorList{frame(value)}); },
      [](Run& run) { return pulled_or_none(run); });
}

void threads_named() {
  Run run = make_named_run();
  burst_rounds(
      run, "threads named",
      [](Run& run, uint8_t value) { return run.push("image", TensorList{frame(value)}); },
      [](Run& run) { return pulled_named_or_none(run); });
}

// Counts buffers at a point in a pipeline and drops the armed number of them.
struct DropGate {
  std::mutex mu;
  std::condition_variable cv;
  int armed = 0;
  int seen = 0;
  int dropped = 0;
  std::string held;    // text of the message that waits in the stage until hold("")
  std::string fail_on; // set before the Run is built: this text makes the stage throw
  bool strip = false;  // set before the Run is built: outputs leave without a number
  std::string defer;   // set before the Run is built: this message is emitted after the next one

  // Blocks (bounded) while `text` is the held message.
  void hold_if_held(const std::string& text) {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait_for(lock, std::chrono::milliseconds(kGuardMs), [&] { return text != held; });
  }

  void hold(const std::string& text) {
    {
      std::lock_guard<std::mutex> lock(mu);
      held = text;
    }
    cv.notify_all();
  }

  // True when this buffer must be dropped.
  bool take() {
    std::lock_guard<std::mutex> lock(mu);
    ++seen;
    const bool drop = armed > 0;
    if (drop) {
      --armed;
      ++dropped;
    }
    cv.notify_all();
    return drop;
  }

  void arm(int count) {
    std::lock_guard<std::mutex> lock(mu);
    armed = count;
  }

  int current(int DropGate::*counter) {
    std::lock_guard<std::mutex> lock(mu);
    return this->*counter;
  }

  void wait_for_count(int DropGate::*counter, int target, const std::string& what) {
    std::unique_lock<std::mutex> lock(mu);
    require(cv.wait_for(lock, std::chrono::milliseconds(kGuardMs),
                        [&] { return this->*counter >= target; }),
            what + ": the pipeline did not reach the expected buffer count");
  }
};

GstPadProbeReturn on_buffer(GstPad*, GstPadProbeInfo*, gpointer data) {
  return static_cast<DropGate*>(data)->take() ? GST_PAD_PROBE_DROP : GST_PAD_PROBE_OK;
}

// Input -> identity -> Output as a single-pipeline Run.
Run make_identity_run(const std::string& props, const OutputOptions& output, int queue_depth) {
  Graph graph;
  graph.add(nodes::Input(rgb_input()));
  graph.add(nodes::Custom(std::string("identity name=") + kProbeName + " " + props));
  graph.add(nodes::Output(output));
  RunOptions options;
  options.queue_depth = queue_depth;
  options.overflow_policy = OverflowPolicy::Block;
  return graph.build(TensorList{frame(0x01)}, options);
}

// The probe element carries a per-pipeline suffix, so it is found by name prefix.
GstElement* find_probe_element(GstElement* pipeline) {
  GstElement* found = nullptr;
  GstIterator* it = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue value = G_VALUE_INIT;
  while (gst_iterator_next(it, &value) == GST_ITERATOR_OK) {
    GstElement* element = GST_ELEMENT(g_value_get_object(&value));
    if (g_str_has_prefix(GST_OBJECT_NAME(element), kProbeName)) {
      found = GST_ELEMENT(gst_object_ref(element));
    }
    g_value_reset(&value);
  }
  g_value_unset(&value);
  gst_iterator_free(it);
  return found;
}

// Counts (and optionally drops) every buffer entering the identity element.
void install_gate(Run& run, DropGate& gate) {
  const auto core = run_internal::core(run);
  require(bool(core), "Run lost its Core owner");
  GstElement* pipeline = core->pipeline.stream.pipeline_handle();
  require(pipeline && GST_IS_BIN(pipeline), "missing live pipeline");
  GstElement* element = find_probe_element(pipeline);
  require(element != nullptr, "identity element not found");
  GstPad* pad = gst_element_get_static_pad(element, "sink");
  require(pad != nullptr, "identity sink pad not found");
  gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, on_buffer, &gate, nullptr);
  gst_object_unref(pad);
  gst_object_unref(element);
}

// Waits (bounded) until a Run counter reaches `target`.
bool wait_for_stat(Run& run, std::uint64_t RunStats::*counter, std::uint64_t target) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGuardMs);
  while (run_internal::stats(run).*counter < target) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// Output drops keep the newest output, so pulling it must clear every earlier pushed input.
// Caller-numbered pushes make the Run count instead: there each output that the Run's Latest
// output queue drops settles the push it belonged to.
void latest_output_drops(bool caller_numbered) {
  constexpr int kFrames = 32;
  if (!caller_numbered) {
    auto gate = std::make_unique<DropGate>();
    Run run = make_identity_run("", OutputOptions::Latest(), 4);
    install_gate(run, *gate);
    for (int i = 1; i <= kFrames; ++i) {
      require(run.push(TensorList{frame(uint8_t(i))}), "latest output: push was not accepted");
    }
    gate->wait_for_count(&DropGate::seen, kFrames, "latest output");
    const int pulled_count = pull_until(run, kFrames, "latest output");
    require(pulled_count < kFrames, "latest output: no output was dropped");
    require_run_works(run, "latest output");
    return;
  }

  // Each push waits until its output is in the Run's output queue, so the appsink never holds two
  // buffers and every drop happens in that queue (capacity 1): each output replaces the previous.
  const std::string label = "caller latest output";
  Run run = make_identity_run("", OutputOptions::Latest(), 16);
  const std::uint64_t base = run_internal::stats(run).outputs_ready;
  for (int i = 1; i <= kFrames; ++i) {
    require(run.push(frame_sample(uint8_t(i), 1000 + i)), label + ": push was not accepted");
    require(wait_for_stat(run, &RunStats::outputs_ready, base + i),
            label + ": output " + std::to_string(i) + " never reached the output queue");
  }
  const RunStats stats = run_internal::stats(run);
  require(stats.outputs_dropped == kFrames - 1,
          label + ": expected " + std::to_string(kFrames - 1) + " dropped outputs, got " +
              std::to_string(stats.outputs_dropped));
  require(stats.inputs_dropped == 0, label + ": an input was dropped");
  require(pulled_or_none(run) == kFrames, label + ": the newest output is missing");
  require_run_works(run, label);
}

// An accepted input that produces no output keeps run() refused through an empty pull. A numbered
// Run heals when a later input's output is pulled; a counted one stays refused (rebuild the Run).
void filtered_input_heals(bool caller_numbered) {
  const std::string label = caller_numbered ? "filtered caller input" : "filtered input";
  auto gate = std::make_unique<DropGate>();
  Run run = make_identity_run("", OutputOptions::EveryFrame(128), 16);
  install_gate(run, *gate);
  require(first_byte(run.run(TensorList{frame(0x22)}, kTimeoutMs), label) == 0x22,
          label + ": first run() returned the wrong output");
  gate->arm(1);
  require(run.push(frame_sample(0x11, caller_numbered ? 1000 : -1)), label + ": push refused");
  gate->wait_for_count(&DropGate::dropped, 1, label);
  require_refused(run, label);
  require(run.pull_tensors(0).empty(), label + ": a dropped input produced an output");
  require_refused(run, label + " after an empty pull");
  require(run.push(TensorList{frame(0x44)}), label + ": second push was not accepted");
  require(pulled_or_none(run) == 0x44, label + ": pull returned the wrong output");
  if (caller_numbered) {
    require(run_is_refused(run, 0x55, "rebuild the Run"), label + ": run() must stay refused");
    return;
  }
  require_run_works(run, label);

  // A run() whose input is filtered times out; a later push + pull still lets run() work again.
  gate->arm(1);
  require_timeout([&] { (void)run.run(TensorList{frame(0x0A)}, 300); }, label);
  gate->wait_for_count(&DropGate::dropped, 2, label);
  require(run.push(TensorList{frame(0x0B)}), label + ": push after the timeout was refused");
  require(pulled_or_none(run) == 0x0B, label + ": pull after the timeout returned another output");
  require_run_works(run, label + " after a timed-out run()");
}

// The late output of a timed-out run() must not stand in for a pushed input's output.
template <class Push, class Pull>
void stale_round(Run& run, const std::string& label, Push push, Pull pull) {
  require_timeout([&] { (void)run.run(TensorList{frame(0x0B)}, 0); }, label);
  require(push(run, 0x0C, -1), label + ": push was not accepted");
  require_refused(run, label);
  require(pull(run) == 0x0B, label + ": the late output should arrive first");
  require_refused(run, label + " after the late output");
  require(pull(run) == 0x0C, label + ": the pushed output should arrive second");
  require_run_works(run, label);
}

runtime::ExecutionGraphRuntime& graph_runtime(Run& run, const std::string& label) {
  const auto core = run_internal::core(run);
  require(core && core->graph_execution_, label + ": not a graph Run");
  return *core->graph_execution_;
}

// The pipeline segment of a graph Run that holds `node`.
runtime::PipelineSegmentRuntime& segment_of(Run& run, graph::NodeId node,
                                            const std::string& label) {
  runtime::ExecutionGraphRuntime& execution = graph_runtime(run, label);
  const auto it = execution.node_to_pipeline.find(node);
  require(it != execution.node_to_pipeline.end(), label + ": the node has no pipeline segment");
  return *execution.pipelines.at(it->second);
}

// The child core of the segment that holds `node` must settle its departures on the graph Run.
void require_forward(Run& run, graph::NodeId node, const std::string& label) {
  runtime::PipelineSegmentRuntime& pipe = segment_of(run, node, label);
  std::shared_ptr<runtime::RunCore> child;
  {
    std::lock_guard<std::mutex> lock(pipe.transport.mu);
    child = pipe.run_core;
  }
  require(child != nullptr, label + ": the segment has no child core");
  require(child->default_output_owner.lock() == run_internal::core(run),
          label + ": the child does not forward to the graph Run");
}

// A named Input -> identity -> Output graph runtime.
Run make_named_identity_run(const std::string& props) {
  Graph graph;
  graph.add(nodes::Input("image", rgb_input()));
  graph.add(nodes::Custom("identity " + props));
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(128)));
  return graph.build(TensorList{frame(0x01)}, RunOptions{});
}

auto push_frame_sample = [](Run& run, uint8_t value, int64_t seq) {
  return run.push(frame_sample(value, seq));
};
auto push_named_frame_sample = [](Run& run, uint8_t value, int64_t seq) {
  return run.push("image", frame_sample(value, seq));
};

void stale_single() {
  Run run = make_identity_run("sleep-time=100000", OutputOptions::EveryFrame(128), 16);
  stale_round(run, "stale single", push_frame_sample, [](Run& r) { return pulled_or_none(r); });
}

void stale_named() {
  Run run = make_named_identity_run("sleep-time=100000");
  stale_round(run, "stale named", push_named_frame_sample,
              [](Run& r) { return pulled_named_or_none(r); });
  const auto& output = graph_runtime(run, "stale named").plan.default_output;
  require(output.has_value(), "stale named: no default output");
  require_forward(run, output->node, "stale named default output");
}

// An unpulled caller-numbered push is reported as a refusal, not as an uncorrelated recovery.
void refusal_wins_over_recovery() {
  Run run = make_identity_run("sleep-time=100000", OutputOptions::EveryFrame(128), 16);
  require_timeout([&] { (void)run.run(TensorList{frame(0x0B)}, 0); }, "recovery");
  require(run.push(frame_sample(0x0C, 1000)), "recovery: push was not accepted");
  require_refused(run, "recovery");
}

// Pushes made before and after a caller-numbered one are counted from the last run(): a caller
// number equal to a later Core number must not clear that later input.
void range_named() {
  Run run = make_named_run();
  const std::string label = "range named";
  const int64_t k = run.run(frame_sample(0x22), kTimeoutMs).orig_input_seq;
  require(k >= 0, label + ": the warm-up output has no number");
  const std::pair<uint8_t, int64_t> pushes[] = {
      {0x0A, -1}, {0x0B, -1}, {0x0F, k + 4}, {0x0C, -1}, {0x0D, -1}};
  for (const auto& [value, seq] : pushes) {
    require(push_named_frame_sample(run, value, seq), label + ": push was not accepted");
  }
  for (uint8_t expected : {0x0A, 0x0B, 0x0F, 0x0C}) {
    require(pulled_named_or_none(run) == expected, label + ": pull returned the wrong output");
    require_refused(run, label);
  }
  require(pulled_named_or_none(run) == 0x0D, label + ": last pull returned the wrong output");
  require_run_works(run, label);
}

std::string sample_text(const Sample& sample) {
  if (sample.kind == SampleKind::Tensor) {
    require(sample.tensor.has_value(), "expected tensor payload");
    return sample.tensor->to_text();
  }
  require(sample.kind == SampleKind::TensorSet && sample.tensors.size() == 1U,
          "expected one tensor payload");
  return sample.tensors.front().to_text();
}

Sample text_sample(const std::string& text, int64_t input_seq = -1) {
  Sample sample = make_tensor_sample("prompt", Tensor::from_text(text));
  sample.stream_id = "stream";
  sample.input_seq = input_seq;
  return sample;
}

// Stage that drops the buffers its gate arms and passes the rest unchanged.
class GateStage final : public graph::StageExecutor {
public:
  explicit GateStage(std::shared_ptr<DropGate> gate) : gate_(std::move(gate)) {}

  void set_ports(const graph::StagePorts& ports) override {
    out_ = ports.out_port("out");
  }

  void on_input(graph::StageMsg&& msg, std::vector<graph::StageOutMsg>& out) override {
    const std::string text = sample_text(msg.sample);
    if (text == gate_->fail_on) {
      throw std::runtime_error("gate stage failed");
    }
    if (text == gate_->defer) {
      deferred_ = std::move(msg.sample);
      return;
    }
    gate_->hold_if_held(text);
    if (gate_->strip) {
      msg.sample.input_seq = -1;
      msg.sample.orig_input_seq = -1;
    }
    if (!gate_->take()) {
      out.push_back(graph::StageOutMsg{.out_port = out_, .sample = std::move(msg.sample)});
    }
    if (deferred_) {
      out.push_back(graph::StageOutMsg{.out_port = out_, .sample = std::move(*deferred_)});
      deferred_.reset();
    }
  }

private:
  std::shared_ptr<DropGate> gate_;
  std::optional<Sample> deferred_;
  graph::PortId out_ = graph::kInvalidPort;
};

// Graph runtime: Input("in") -> GateStage -> Output("out").
Run make_gate_run(const std::shared_ptr<DropGate>& gate, const OutputOptions& output,
                  const graph::nodes::StageNodeOptions& stage_options) {
  using graph::PortDesc;
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  const auto in = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Input>(std::string("in"), std::move(input)));
  graph::nodes::StageNode::StageExecutorFactory factory = [gate] {
    return std::make_unique<GateStage>(gate);
  };
  const auto stage =
      graph.append_runtime_vertex_for_internal_graph_(std::make_shared<graph::nodes::StageNode>(
          "Gate", std::move(factory), std::vector<PortDesc>{PortDesc{.name = "in"}},
          std::vector<PortDesc>{PortDesc{.name = "out"}}, "sink",
          graph::nodes::StageNode::OutputSpecFn{}, stage_options));
  const auto out = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Output>(std::string("out"), output));
  graph.connect_runtime_port_for_internal_graph_(in, "out", stage, "in");
  graph.connect_runtime_port_for_internal_graph_(stage, "out", out, "in");
  return graph.build();
}

enum class CoreRoute { Pass, RoundRobin, Join };

// Graph runtime made only of Core's routing stages: Input("in") -> FanOut -> Output("out"), or
// Input("in") -> FanOut{a,b} -> StreamScheduler or JoinBundle{a,b} -> Output("out").
Run make_core_stage_run(CoreRoute route, const OutputOptions& output) {
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  const auto in = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Input>(std::string("in"), std::move(input)));
  const bool pass = route == CoreRoute::Pass;
  const auto fan = graph.append_runtime_vertex_for_internal_graph_(graph::nodes::FanOutNode(
      pass ? std::vector<std::string>{"out"} : std::vector<std::string>{"a", "b"}, "fan"));
  graph.connect_runtime_port_for_internal_graph_(in, "out", fan, "in");
  auto last = fan;
  if (!pass) {
    std::shared_ptr<graph::Node> combine;
    if (route == CoreRoute::RoundRobin) {
      graph::nodes::StreamSchedulerOptions scheduler;
      scheduler.max_batch = 1;
      scheduler.inputs = {"a", "b"};
      combine = graph::nodes::StreamSchedulerNode(scheduler, "combine", "in", "out");
    } else {
      graph::nodes::JoinBundleOptions join;
      join.include_stream_id_in_key = false;
      join.allow_key_fallback = false;
      combine = graph::nodes::JoinBundleNode({"a", "b"}, "combine", "out", join);
    }
    last = graph.append_runtime_vertex_for_internal_graph_(std::move(combine));
    graph.connect_runtime_port_for_internal_graph_(fan, "a", last, "a");
    graph.connect_runtime_port_for_internal_graph_(fan, "b", last, "b");
  }
  const auto out = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Output>(std::string("out"), output));
  graph.connect_runtime_port_for_internal_graph_(last, "out", out, "in");
  return graph.build();
}

std::string pulled_text(Run& run) {
  Sample sample;
  PullError error;
  if (run.pull("out", kTimeoutMs, sample, &error) != PullStatus::Ok) {
    return "<none>";
  }
  return sample_text(sample);
}

bool text_run_is_refused(Run& run) {
  return is_refusal([&] { (void)run.run(text_sample("x"), kTimeoutMs); }, "rebuild the Run");
}

void require_text_run_works(Run& run, const std::string& label) {
  std::string got;
  try {
    got = sample_text(run.run(text_sample("run"), kTimeoutMs));
  } catch (const std::runtime_error& error) {
    require(false, label + ": run() was refused: " + error.what());
  }
  require(got == "run", label + ": run() returned another input's output");
}

// Latest sink: older outputs are discarded and pulling the newest one must clear the pushes. Each
// discarded output settles its push, by number, or by position with caller numbers.
void stage_latest_sink(bool caller_numbered) {
  const std::string label = caller_numbered ? "caller latest sink" : "latest sink";
  auto gate = std::make_shared<DropGate>();
  Run run = make_gate_run(gate, OutputOptions::Latest(), {});
  constexpr int kFrames = 16;
  for (int i = 0; i < kFrames; ++i) {
    require(run.push("in", text_sample("f" + std::to_string(i), caller_numbered ? 1000 + i : -1)),
            label + ": push refused");
  }
  gate->wait_for_count(&DropGate::seen, kFrames, label);
  int pulled_count = 0;
  for (std::string got; got != "f" + std::to_string(kFrames - 1);) {
    got = pulled_text(run);
    require(got != "<none>", label + ": the newest output never arrived");
    ++pulled_count;
  }
  require(pulled_count < kFrames, label + ": no output was discarded");
  require_text_run_works(run, label);
}

// With several instances outputs may arrive out of order: B is pulled while A is still in its
// instance. Each output settles the push, or the timed-out run(), that its number belongs to.
// Round-robin dispatch is deterministic: A, B and the first run() go to instances 0, 1, 0, and
// each later input goes to the other instance.
void stage_instances_count_each_pull() {
  auto gate = std::make_shared<DropGate>();
  graph::nodes::StageNodeOptions stage_options;
  stage_options.instances = 2;
  Run run = make_gate_run(gate, OutputOptions::EveryFrame(128), stage_options);
  gate->hold("A");
  require(run.push("in", text_sample("A")) && run.push("in", text_sample("B")),
          "instances: push refused");
  require(pulled_text(run) == "B", "instances: B should overtake the held A");
  require(text_run_is_refused(run), "instances: run() must be refused while A is unpulled");
  gate->hold("");
  require(pulled_text(run) == "A", "instances: A is missing");
  require_text_run_works(run, "instances");

  // D's output settles D, not the timed-out run(C). run() then goes to C's instance behind C, so
  // it discards C as late and returns its own output.
  gate->hold("C");
  require_timeout([&] { (void)run.run(text_sample("C"), 300); }, "instances C");
  require(run.push("in", text_sample("D")), "instances: push refused");
  require(pulled_text(run) == "D", "instances: D should overtake the held C");
  const int seen = gate->current(&DropGate::seen);
  gate->hold("");
  gate->wait_for_count(&DropGate::seen, seen + 1, "instances C");
  require_text_run_works(run, "instances after a timed-out run()");

  // The late output of a timed-out run(E), pulled first, settles that run(), not the push of F.
  gate->hold("E");
  require_timeout([&] { (void)run.run(text_sample("E"), 300); }, "instances E");
  gate->hold("F");
  require(run.push("in", text_sample("F")), "instances: push refused");
  require(pulled_text(run) == "E", "instances: the late E should arrive first");
  require(text_run_is_refused(run), "instances: run() must be refused while F is unpulled");
  gate->hold("");
  require(pulled_text(run) == "F", "instances: F is missing");
  require_text_run_works(run, "instances after a late output");

  // The gate drops run(G)'s input; pulling the output of the later push H lets run() work.
  gate->arm(1);
  require_timeout([&] { (void)run.run(text_sample("G"), 300); }, "instances G");
  gate->wait_for_count(&DropGate::dropped, 1, "instances G");
  require(run.push("in", text_sample("H")), "instances: push refused");
  require(pulled_text(run) == "H", "instances: H is missing");
  require_text_run_works(run, "instances after a filtered run()");
}

// A Run that failed reports its own error from run(), not the refusal.
void failed_stage_reports_own_error() {
  auto gate = std::make_shared<DropGate>();
  gate->fail_on = "boom";
  Run run = make_gate_run(gate, OutputOptions::EveryFrame(128), {});
  require(run.push("in", text_sample("A")), "failed stage: push refused");
  require(run.push("in", text_sample("boom")), "failed stage: push refused");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGuardMs);
  while (run.last_error().empty() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  require(!run.last_error().empty(), "failed stage: no error was recorded");
  try {
    (void)run.run(text_sample("run"), kTimeoutMs);
  } catch (const std::runtime_error& error) {
    require(std::string(error.what()).find("have not been pulled") == std::string::npos,
            std::string("run() raised the refusal instead of the recorded error: ") + error.what());
    return;
  }
  require(false, "failed stage: run() on a failed Run should throw");
}

// Outputs that leave without a number switch the Run to counting one pulled output per push.
void unnumbered_outputs() {
  auto gate = std::make_shared<DropGate>();
  gate->strip = true;
  Run run = make_gate_run(gate, OutputOptions::EveryFrame(128), {});
  require(run.push("in", text_sample("A")) && run.push("in", text_sample("B")),
          "unnumbered: push refused");
  Sample first;
  PullError error;
  require(run.pull("out", kTimeoutMs, first, &error) == PullStatus::Ok, "unnumbered: A is missing");
  require(first.orig_input_seq < 0, "unnumbered: the output still carries a number");
  require(text_run_is_refused(run), "unnumbered: run() must be refused while B is unpulled");
  require(pulled_text(run) == "B", "unnumbered: B is missing");
  require_text_run_works(run, "unnumbered");
}

// Pushes a 64x48 frame, then two 32x32 frames, caller-numbered. The input holds the first 32x32
// frame until the second confirms the new size, then replaces it: that input has no output.
template <class Push> void push_size_change(Run& run, const std::string& label, Push push) {
  require(push(run, frame_sample(0x11, 1001)) && push(run, small_sample(0x12, 1002)) &&
              push(run, small_sample(0x13, 1003)),
          label + ": push was not accepted");
}

// Once every output is pulled, run() with a frame of the new size must return its own output.
void require_small_run_works(Run& run, const std::string& label) {
  try {
    const Sample got = run.run(small_sample(0x33), kTimeoutMs);
    require(first_byte(tensors_from_sample(got, true), label + ": run()") == 0x33,
            label + ": run() returned another input's output");
  } catch (const std::runtime_error& error) {
    require(false, label + ": run() was refused: " + error.what());
  }
  require(run.last_error().empty(), label + ": the Run recorded an error");
}

// The app's on_input_drop calls; the callback runs on the Run's input thread.
struct DropCalls {
  std::mutex mu;
  int count = 0;
  InputDropInfo last;
};

void size_change_single() {
  const std::string label = "size change single";
  auto calls = std::make_shared<DropCalls>();
  Graph graph;
  graph.add(nodes::Input(rgb_input()));
  graph.add(nodes::Output(OutputOptions::EveryFrame(128)));
  RunOptions options;
  options.queue_depth = 16;
  options.overflow_policy = OverflowPolicy::Block;
  options.on_input_drop = [calls](const InputDropInfo& info) {
    std::lock_guard<std::mutex> lock(calls->mu);
    ++calls->count;
    calls->last = info;
  };
  Run run = graph.build(TensorList{frame(0x01)}, options);
  push_size_change(run, label, [](Run& r, const Sample& s) { return r.push(s); });
  require(pulled_or_none(run) == 0x11, label + ": the first output is missing");
  require(pulled_or_none(run) == 0x13, label + ": the confirming frame's output is missing");
  require(run.pull_tensors(0).empty(), label + ": the replaced frame produced an output");
  {
    std::lock_guard<std::mutex> lock(calls->mu);
    require(calls->count == 1,
            label + ": expected one on_input_drop call, got " + std::to_string(calls->count));
    require(calls->last.reason == "pending_regime_overwrite",
            label + ": unexpected drop reason " + calls->last.reason);
    require(calls->last.width == 32 && calls->last.height == 32,
            label + ": the drop does not describe the 32x32 frame");
  }
  require_small_run_works(run, label);
}

// The one segment takes the default input and ends at the default Output.
void size_change_named() {
  const std::string label = "size change named";
  Run run = make_named_run();
  push_size_change(run, label, [](Run& r, const Sample& s) { return r.push("image", s); });
  require(pulled_named_or_none(run) == 0x11, label + ": the first output is missing");
  require(pulled_named_or_none(run) == 0x13, label + ": the confirming frame's output is missing");
  require(run.pull_tensors(0).empty(), label + ": the replaced frame produced an output");
  require_small_run_works(run, label);
}

// Stage that forwards every sample unchanged.
class PassStage final : public graph::StageExecutor {
public:
  void set_ports(const graph::StagePorts& ports) override {
    out_ = ports.out_port("out");
  }

  void on_input(graph::StageMsg&& msg, std::vector<graph::StageOutMsg>& out) override {
    out.push_back(graph::StageOutMsg{.out_port = out_, .sample = std::move(msg.sample)});
  }

private:
  graph::PortId out_ = graph::kInvalidPort;
};

// Graph runtime: Input("in") -> identity -> PassStage -> Output("out"). The segment that takes the
// default input has its own input stream and does not end at the default Output.
Run make_pass_stage_run() {
  using graph::PortDesc;
  Graph graph;
  const auto in = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Input>(std::string("in"), rgb_input()));
  const auto identity = graph.append_pipeline_vertex_for_internal_graph_(nodes::Custom("identity"));
  graph::nodes::StageNode::StageExecutorFactory factory = [] {
    return std::make_unique<PassStage>();
  };
  const auto stage =
      graph.append_runtime_vertex_for_internal_graph_(std::make_shared<graph::nodes::StageNode>(
          "Pass", std::move(factory), std::vector<PortDesc>{PortDesc{.name = "in"}},
          std::vector<PortDesc>{PortDesc{.name = "out"}}, "sink",
          graph::nodes::StageNode::OutputSpecFn{}, graph::nodes::StageNodeOptions{}));
  const auto out = graph.append_pipeline_vertex_for_internal_graph_(
      std::make_shared<Output>(std::string("out"), OutputOptions::EveryFrame(128)));
  graph.connect_runtime_port_for_internal_graph_(in, "out", identity, "in");
  graph.connect_runtime_port_for_internal_graph_(identity, "out", stage, "in");
  graph.connect_runtime_port_for_internal_graph_(stage, "out", out, "in");
  return graph.build(TensorList{frame(0x01)});
}

// The size changes in the segment that takes the default input but does not end at the Output.
void size_change_stage() {
  const std::string label = "size change stage";
  Run run = make_pass_stage_run();
  push_size_change(run, label, [](Run& r, const Sample& s) { return r.push("in", s); });
  require(pulled_or_none(run) == 0x11, label + ": the first output is missing");
  const auto& input = graph_runtime(run, label).plan.default_input;
  require(input.has_value(), label + ": no default input");
  const runtime::PipelineSegmentRuntime& pipe = segment_of(run, input->node, label);
  require(!pipe.seg.boundary.direct_graph_source,
          label + ": fixture: the default input's segment has no input stream of its own");
  require_forward(run, input->node, label + " default input");
  require(pulled_or_none(run) == 0x13, label + ": the confirming frame's output is missing");
  require(run.pull_tensors(0).empty(), label + ": the replaced frame produced an output");
  require_small_run_works(run, label);
}

// Two instances make the Run count by output number: the output the Latest sink discards settles
// its push by that number.
void latest_sink_by_number() {
  const std::string label = "latest sink by number";
  auto gate = std::make_shared<DropGate>();
  graph::nodes::StageNodeOptions stage_options;
  stage_options.instances = 2;
  Run run = make_gate_run(gate, OutputOptions::Latest(), stage_options);
  require(run.push("in", text_sample("A")) && run.push("in", text_sample("B")),
          label + ": push refused");
  const auto core = run_internal::core(run);
  require(bool(core), label + ": Run lost its Core owner");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGuardMs);
  while (core->push_items_settled.load() < 1 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(core->push_items_settled.load() == 1,
          label + ": the discarded output did not settle its push");
  require(pulled_text(run) != "<none>", label + ": the newest output never arrived");
  require_text_run_works(run, label);
}

// A pull that holds a Latest sink's only slot makes it drop newer outputs as they arrive. The
// test holds that slot itself, as a pull does until its loan is attached, so both drops happen.
void latest_sink_drops_newest() {
  const std::string label = "dropped newest";
  Run run = make_core_stage_run(CoreRoute::Pass, OutputOptions::Latest());
  const auto core = run_internal::core(run);
  require(bool(core), label + ": Run lost its Core owner");
  runtime::ExecutionGraphRuntime& execution = graph_runtime(run, label);
  require(execution.plan.default_output.has_value(), label + ": no default output");
  const graph::NodeId out = execution.plan.default_output->node;
  require(execution.direct_sink_nodes.count(out) == 1,
          label + ": fixture: the Output is not a direct graph sink");
  // Core's FanOut keeps push order, so this Run compares output numbers.
  const auto refused = [&] {
    return is_refusal([&] { (void)run.run(text_sample("x"), kTimeoutMs); }, "later pushed input");
  };

  require(run.push("in", text_sample("A")), label + ": push refused");
  std::chrono::steady_clock::time_point held_stamp;
  auto held = core->graph_pull_msg(out, kTimeoutMs, &held_stamp);
  require(held.has_value() && sample_text(held->sample) == "A", label + ": A was not held");
  const std::uint64_t drops = core->core_drops.load();
  require(run.push("in", text_sample("B")) && run.push("in", text_sample("C")),
          label + ": push refused");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGuardMs);
  while (core->core_drops.load() < drops + 2 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(core->core_drops.load() >= drops + 2, label + ": B and C were not dropped as incoming");

  // While a pull holds A, or after it puts A back, run() would return A.
  require(refused(), label + ": run() must be refused while A is held");
  require(core->graph_restore_reserved_sink_front(out, std::move(*held), held_stamp),
          label + ": A could not be put back");
  require(refused(), label + ": run() must be refused while A is queued");

  require(pulled_text(run) == "A", label + ": A is missing");
  Sample rest;
  PullError error;
  require(run.pull("out", 0, rest, &error) != PullStatus::Ok,
          label + ": B or C left an output behind");
  require_text_run_works(run, label);
}

// Core's fan-out and combine stages keep push order, so the Run compares numbers: pulling all of
// A's outputs must not let run() pass while B's are unpulled.
void core_stages_compare_numbers(CoreRoute route) {
  const std::string label = route == CoreRoute::RoundRobin ? "core round robin" : "core join";
  Run run = make_core_stage_run(route, OutputOptions::EveryFrame(128));
  require(!graph_runtime(run, label).stage_groups.empty(), label + ": fixture: no stage runs");
  for (const auto& [text, frame_id] : {std::pair{"A", 1}, std::pair{"B", 2}}) {
    Sample sample = text_sample(text);
    sample.frame_id = frame_id;
    require(run.push("in", sample), label + ": push refused");
  }
  if (route == CoreRoute::RoundRobin) {
    require(pulled_text(run) == "A" && pulled_text(run) == "A",
            label + ": A's outputs are missing");
  } else {
    Sample bundle;
    PullError error;
    require(run.pull("out", kTimeoutMs, bundle, &error) == PullStatus::Ok,
            label + ": A's bundle is missing");
    require(bundle.kind == SampleKind::Bundle && bundle.fields.size() == 2U &&
                sample_text(bundle.fields[0]) == "A",
            label + ": the first bundle is not A's");
  }
  require(is_refusal([&] { (void)run.run(text_sample("x"), kTimeoutMs); }, "later pushed input"),
          label + ": run() must be refused while B is unpulled");
}

// Public Branch and Combine graphs lower to one instance of Core's routing stages, so their Runs
// keep comparing numbers.
void public_routes_compare_numbers() {
  const auto require_numbers = [](Graph graph, const std::string& label) {
    Run run = graph.build();
    const runtime::ExecutionGraphRuntime& execution = graph_runtime(run, label);
    require(!execution.stage_groups.empty(), label + ": fixture: no stage runs");
    require(!execution.stage_may_reorder_outputs, label + ": the Run must compare numbers");
  };
  require_numbers(graphs::Branch("in", {"a", "b"}), "public branch");
  require_numbers(graphs::Combine({"a", "b"}, "out", CombinePolicy::RoundRobin), "public rr");
  require_numbers(graphs::Combine({"a", "b"}, "out", CombinePolicy::ByFrame), "public join");
}

// One stage instance can hold an input and emit a later one first. Pulling the later output must
// not let run() pass while the held one is unpulled, or run() returns it.
void single_stage_reorders() {
  const std::string label = "single stage reorder";
  auto gate = std::make_shared<DropGate>();
  gate->defer = "A";
  Run run = make_gate_run(gate, OutputOptions::EveryFrame(128), {});
  require(run.push("in", text_sample("A")) && run.push("in", text_sample("B")),
          label + ": push refused");
  require(pulled_text(run) == "B", label + ": B should overtake the held A");
  std::string got;
  const bool refused = is_refusal([&] { got = sample_text(run.run(text_sample("C"), kTimeoutMs)); },
                                  "rebuild the Run");
  require(refused, label + ": run(C) must be refused while A is unpulled; it returned " + got);
  require(pulled_text(run) == "A", label + ": A is missing");
  require_text_run_works(run, label);
}

} // namespace

RUN_TEST("unit_run_pending_push_regression_test", ([] {
           run_refuses_after_unpulled_push(sima_test::make_async_rgb_run(frame(0x01)),
                                           "single-pipeline");
           run_refuses_after_unpulled_push(make_named_run(), "named graph");
           run_waits_for_every_push(sima_test::make_async_rgb_run(frame(0x01)), "single");
           run_waits_for_every_push(make_named_run(), "named");
           run_works_after_input_evictions(false, false);
           run_works_after_input_evictions(true, false);
           run_works_after_input_evictions(true, true);
           run_works_after_rejected_pushes(false);
           run_works_after_rejected_pushes(true);
           numbers_survive_rejected_caller_numbered_push();
           recorded_error_wins_over_refusal();
           push_overloads();
           threads_single();
           threads_named();
           latest_output_drops(false);
           latest_output_drops(true);
           filtered_input_heals(false);
           filtered_input_heals(true);
           stale_single();
           stale_named();
           refusal_wins_over_recovery();
           range_named();
           stage_latest_sink(false);
           stage_latest_sink(true);
           stage_instances_count_each_pull();
           failed_stage_reports_own_error();
           unnumbered_outputs();
           size_change_single();
           size_change_named();
           size_change_stage();
           latest_sink_by_number();
           latest_sink_drops_newest();
           core_stages_compare_numbers(CoreRoute::RoundRobin);
           core_stages_compare_numbers(CoreRoute::Join);
           public_routes_compare_numbers();
           single_stage_reorders();
         }));
