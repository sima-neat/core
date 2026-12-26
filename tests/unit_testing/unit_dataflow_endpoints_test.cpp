// The Dataflow backend's graphs of several public Inputs and Outputs, on the
// public API only: the process runs on the Dataflow backend (--backend=dataflow, set_backend), and
// no runtime type is named.
//
// Covers: two inputs feeding two outputs (named verbs, each input bound by its own first push and
// enforced, the unnamed verbs' "no unambiguous default" errors, unknown names, can_push/can_pull,
// order per output, input_seq per input and orig_input_seq the Run's push counter, close_input of
// every input); fan-out by handle reuse (one push, one slot leased
// by every output: the same bytes and stamp, no copy per output); each Output's own depth and drop
// policy on its link (blocking push waits for room on every link, try_push refused only when every
// link refuses, KeepLatest never refused, Output drop beside a blocking output under Block, the
// mix the runtime cannot serve refused at build); stop with a push blocked on one link of a
// fan-out; per-endpoint pull timeouts; on_output per output; the counters across endpoints; public
// boundaries elided as GStreamer elides them (a Branch helper, connected fragments); seeds; a
// frame format that only the Sample names; alloc on a named input; the errors of fan-in and Combine
// and a shared endpoint name; the pushed Stamp's identity, time, clock and flags on the result, by
// every verb and form of a push.

#include "graph/nodes/Map.h"
#include "graphs/Fragments.h"
#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/ImageDecode.h"
#include "nodes/common/JpegDecode.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/groups/ImageInputGroup.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaArgMax.h"
#include "nodes/sima/SimaDecode.h"
#include "nodes/sima/SimaEncode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"
#include "support/stamp_rows.h"
#include "support/graph_validate.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

RunOptions dataflow(int queue_depth = 4, OverflowPolicy policy = OverflowPolicy::Block) {
  RunOptions opt;
  opt.queue_depth = queue_depth;
  opt.overflow_policy = policy;
  return opt;
}

// The build of `g`, and Graph::validate before it, refuse the graph with `code`.
template <class... Texts> void require_refused(Graph& g, const char* code, const Texts&... texts) {
  (void)sima_test::validated(g, code, "the refused graph");
  require_neat_error([&] { (void)g.build(dataflow()); }, code, texts...);
}

std::int64_t ms_since(Clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

// An RGB tensor whose bytes encode `tag` and their position.
Tensor rgb(std::uint8_t tag, int w = 32, int h = 24) {
  Tensor t = make_color_tensor(w, h, ImageSpec::PixelFormat::RGB, tag);
  auto map = t.storage->map(MapMode::Write);
  auto* bytes = static_cast<std::uint8_t*>(map.data);
  for (std::size_t i = 0; i < map.size_bytes; ++i) {
    bytes[i] = static_cast<std::uint8_t>(tag + i * 7U);
  }
  return t;
}

Tensor floats(float value) {
  return Tensor::from_vector(std::vector<float>(6, value), {2, 3}, TensorMemory::CPU);
}

Tensor framed(const Tensor& t, std::int64_t frame_id) {
  Stamp proposal;
  proposal.frame_id = frame_id;
  return t.with_stamp(proposal);
}

std::vector<std::uint8_t> bytes_of(const Tensor& t) {
  return t.copy_dense_bytes_tight();
}

// One item of `output`, which must be there within `timeout`.
Tensor pull_one(Run& run, const std::string& output, std::chrono::milliseconds timeout,
                const std::string& what) {
  Result<TensorList> r = run.pull(output, timeout);
  require(r.ok(), what + ": pull(\"" + output + "\") status " +
                      std::to_string(static_cast<int>(r.status())) + " " + r.error().message);
  require(r->size() == 1U, what + ": one tensor expected");
  return r->front();
}

// One item of `output` through the Sample surface (pull(name, int, Sample&, PullError*)).
Sample pull_sample(Run& run, const std::string& output, int timeout_ms, const std::string& what) {
  Sample s;
  PullError err;
  const PullStatus st = run.pull(output, timeout_ms, s, &err);
  require(st == PullStatus::Ok, what + ": pull(\"" + output + "\") status " +
                                    std::to_string(static_cast<int>(st)) + " " + err.message);
  return s;
}

PullStatus poll(Run& run, const std::string& output) {
  return run.pull(output, 0ms).status();
}

// Every item queued for `output` now, by frame_id.
std::vector<std::int64_t> drain(Run& run, const std::string& output) {
  std::vector<std::int64_t> frames;
  for (;;) {
    Result<TensorList> r = run.pull(output, 0ms);
    if (!r.ok()) {
      return frames;
    }
    frames.push_back(r->front().stamp().frame_id);
  }
}

std::string frames_text(const std::vector<std::int64_t>& frames) {
  std::string out = "[";
  for (std::size_t i = 0; i < frames.size(); ++i) {
    out += (i ? ", " : "") + std::to_string(frames[i]);
  }
  return out + "]";
}

void require_runtime_error(const std::function<void()>& fn, const std::vector<std::string>& needles,
                           const std::string& what) {
  try {
    fn();
  } catch (const std::exception& e) {
    for (const std::string& needle : needles) {
      require_contains(std::string(e.what()), needle, what);
    }
    return;
  }
  throw std::runtime_error(what + ": expected an exception");
}

// A fan-out of one Input "image" to Outputs "a" and "b", each with its own options.
Graph fan_out(OutputOptions a, OutputOptions b) {
  Graph g;
  g.add(nodes::Input("image"));
  g.add(nodes::Output("a", a));
  g.add(nodes::Output("b", b));
  g.connect("image", "a");
  g.connect("image", "b");
  return g;
}

OutputOptions out_options(int max_buffers, bool drop = false) {
  OutputOptions out;
  out.max_buffers = max_buffers;
  out.drop = drop;
  return out;
}

// Run `fn` on its own thread; past `budget` the process reports and exits (a hang is a failure,
// not a ctest timeout).
template <class T> struct Async {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  T value{};
  std::string error;
};

template <class T> std::shared_ptr<Async<T>> start(std::function<T()> fn) {
  auto state = std::make_shared<Async<T>>();
  std::thread([state, fn = std::move(fn)] {
    T value{};
    std::string error;
    try {
      value = fn();
    } catch (const std::exception& e) {
      error = e.what();
    }
    std::lock_guard<std::mutex> lock(state->mu);
    state->value = value;
    state->error = error;
    state->done = true;
    state->cv.notify_all();
  }).detach();
  return state;
}

template <class T>
bool finished_within(const std::shared_ptr<Async<T>>& state, std::chrono::milliseconds budget) {
  std::unique_lock<std::mutex> lock(state->mu);
  return state->cv.wait_for(lock, budget, [&] { return state->done; });
}

template <class T>
void await(const std::shared_ptr<Async<T>>& state, std::chrono::milliseconds budget,
           const std::string& what) {
  if (!finished_within(state, budget)) {
    std::cerr << "[FAIL] unit_dataflow_endpoints_test: " << what << " did not return within "
              << budget.count() << " ms\n";
    std::_Exit(1);
  }
}

void two_inputs_two_outputs() {
  Graph g;
  const Graph::Handle left = g.input("left");
  const Graph::Handle right = g.input("right");
  g.output("left_out", left);
  g.output("right_out", right);
  Run run = g.build(dataflow());
  require(run.input_names() == std::vector<std::string>({"left", "right"}), "input names");
  require(run.output_names() == std::vector<std::string>({"left_out", "right_out"}),
          "output names");
  require(!run.can_push() && !run.can_pull(), "no default input or output");

  // A pull waits for its own input's first push.
  require(run.pull("left_out", 30ms).status() == PullStatus::Timeout, "pull before any push");
  require(run.push("left", {framed(rgb(1), 10)}), "first push into left binds left");
  require(poll(run, "right_out") == PullStatus::Timeout, "right is not bound by left's push");
  const Tensor l = pull_one(run, "left_out", 2000ms, "left round trip");
  require(bytes_of(l) == bytes_of(rgb(1)) && l.stamp().frame_id == 10, "left bytes and frame_id");
  require(l.stamp().stream_name == "left", "left's default stream is its name");
  require(run.push("right", {floats(2.0F)}), "first push into right binds right");
  const Tensor r = pull_one(run, "right_out", 2000ms, "right round trip");
  require(r.dtype == TensorDType::Float32 && r.shape == std::vector<std::int64_t>({2, 3}),
          "right keeps its own spec");
  require(r.stamp().stream_name == "right", "right's default stream is its name");

  // Each binding is enforced on its own input.
  require_neat_error([&] { (void)run.push("left", {floats(1.0F)}); }, error_codes::kInputShape);
  require_neat_error([&] { (void)run.push("right", {rgb(2)}); }, error_codes::kInputShape);

  // The unnamed verbs and unknown names, with GStreamer's texts.
  require_runtime_error([&] { (void)run.push({rgb(3)}); },
                        {"no unambiguous default input", "Available inputs: [left, right]"},
                        "unnamed push");
  {
    Sample s;
    PullError err;
    require(run.pull(10, s, &err) == PullStatus::Error, "unnamed pull is an error");
    require_contains(err.message, "no unambiguous default output", "unnamed pull");
    require_contains(err.message, "Available outputs: [left_out, right_out]", "unnamed pull");
  }
  require_runtime_error([&] { (void)run.push("middle", {rgb(3)}); },
                        {"unknown input", "Available inputs: [left, right]"}, "unknown input");
  require(run.pull("middle", 10ms).status() == PullStatus::Error, "unknown output");
  require_contains(run.pull("middle", 10ms).error().message, "Available outputs",
                   "unknown output text");

  // Interleaved pushes keep each output's order; input_seq counts per input, orig_input_seq the
  // Run's pushes (GStreamer's graph ingress counter): left 10 was 0, right 1, then 2..7 below.
  for (int i = 0; i < 3; ++i) {
    require(run.push("left", {framed(rgb(static_cast<std::uint8_t>(20 + i)), 20 + i)}),
            "left push " + std::to_string(i));
    require(run.push("right", {framed(floats(static_cast<float>(i)), 30 + i)}),
            "right push " + std::to_string(i));
  }
  require(drain(run, "right_out") == std::vector<std::int64_t>({30, 31, 32}), "right order");
  {
    const Sample s = pull_sample(run, "left_out", 2000, "left Sample");
    require(s.frame_id == 20 && s.input_seq == 1 && s.orig_input_seq == 2 && s.stream_id == "left",
            "left Sample identity: frame_id " + std::to_string(s.frame_id) + ", input_seq " +
                std::to_string(s.input_seq) + ", orig_input_seq " +
                std::to_string(s.orig_input_seq) + ", stream_id " + s.stream_id);
  }
  require(drain(run, "left_out") == std::vector<std::int64_t>({21, 22}), "left order");

  // A pushed orig_input_seq is kept and not counted (GStreamer's rule); the next push counts on.
  {
    Sample s;
    s.kind = SampleKind::Tensor;
    s.tensor = rgb(50);
    s.orig_input_seq = 500;
    require(run.push("left", Sample{s}), "a Sample with its own orig_input_seq");
    require(run.push("right", {floats(5.0F)}), "a counted push");
    const Sample first = pull_sample(run, "left_out", 2000, "pushed orig");
    require(first.orig_input_seq == 500 && first.input_seq == 4,
            "the pushed orig_input_seq is kept, and the input_seq counts on");
    require(pull_sample(run, "right_out", 2000, "counted").orig_input_seq == 8,
            "the counter skipped the push that carried its own orig_input_seq");
    s.input_seq = 7;
    require(run.push("left", Sample{s}), "a Sample with two unlike numbers");
    const Sample both = pull_sample(run, "left_out", 2000, "two numbers");
    require(both.orig_input_seq == 500 && both.input_seq == 7, "both are kept");
    // One that a message has no room for.
    s.input_seq = -1;
    s.orig_input_seq = std::int64_t{1} << 62;
    require(run.push("left", Sample{s}), "a Sample with a very large orig_input_seq");
    const Sample large = pull_sample(run, "left_out", 2000, "a large number");
    require(large.orig_input_seq == s.orig_input_seq && large.input_seq == 6,
            "a large orig_input_seq is kept, and the input_seq counts on");
  }
  // close_input closes every input: what is queued stays, then each output is Closed.
  require(run.push("left", {framed(rgb(40), 40)}), "queued before close_input");
  run.close_input();
  require(!run.push("right", {floats(9.0F)}), "push after close_input");
  require(pull_one(run, "left_out", 2000ms, "queued").stamp().frame_id == 40, "queued item kept");
  require(run.pull("left_out", 2000ms).status() == PullStatus::Closed, "left Closed");
  require(run.pull("right_out", 2000ms).status() == PullStatus::Closed, "right Closed");
  require(run.running(), "a Run of several outputs does not stop itself at a closed output");
  run.close();
}

// Of several Samples in one push, one that the input does not take fails the call before any is
// queued: whatever the input feeds or is bound by, waiting or not, on a named input or the only
// one. After close_input every push answers false, before the item is looked at.
void refused_pushes() {
  const auto sample = [](const Tensor& t, std::int64_t frame_id) {
    Sample s = sample_from_tensors(TensorList{t});
    s.frame_id = frame_id;
    return s;
  };
  InputOptions tensors;
  tensors.payload_type = PayloadType::Tensor;
  InputOptions declared = tensors;
  declared.dtype = TensorDType::Float32;
  declared.shape = {2, 3};
  InputOptions device = declared;
  device.memory_policy = sima_test::legacy_input_policy::Cma;
  const Tensor other = Tensor::from_vector(std::vector<float>(7, 1.0F), {7}, TensorMemory::CPU);
  struct Row {
    std::string what;
    std::vector<std::string> outputs;
    InputOptions input;
    TensorMemory memory = TensorMemory::CPU;
  };
  for (const Row& row :
       {Row{"one Output", {"a"}, declared}, Row{"two Outputs", {"a", "b"}, declared},
        Row{"bound by its first push", {"a"}, tensors},
        Row{"device memory", {"a"}, device, TensorMemory::DSP}}) {
    Graph g;
    const auto in = nodes::Input("in", row.input);
    for (const std::string& name : row.outputs) {
      g.connect(in, nodes::Output(name, OutputOptions::EveryFrame(8)));
    }
    Run run = g.build(dataflow());
    const auto good = [&row, &sample](std::int64_t frame_id) {
      return sample(Tensor::from_vector(std::vector<float>(6, 1.0F), {2, 3}, row.memory), frame_id);
    };
    const Sample bad = sample(Tensor::from_vector(std::vector<float>(7, 1.0F), {7}, row.memory), 2);
    MeasureScope scope = run.start_measurement();
    for (const auto& push : std::vector<std::function<bool(const Sample&)>>{
             [&run](const Sample& s) { return run.push(s); },
             [&run](const Sample& s) { return run.try_push(s); },
             [&run](const Sample& s) { return run.push("in", s); },
             [&run](const Sample& s) { return run.try_push("in", s); }}) {
      require_runtime_error([&] { (void)push(make_bundle_sample({good(1), bad, good(3)})); },
                            {"misconfig.input_shape"}, row.what + ": the second Sample");
    }
    require(run.push("in", make_bundle_sample({good(4), good(5)})), row.what + ": a good Bundle");
    for (const std::string& name : row.outputs) {
      require(pull_sample(run, name, 2000, row.what).frame_id == 4 &&
                  pull_sample(run, name, 2000, row.what).frame_id == 5 &&
                  poll(run, name) == PullStatus::Timeout,
              row.what + ": \"" + name + "\" gets the good Bundle and nothing before it");
    }
    require(scope.stop().counters.inputs_pushed == 2U, row.what + ": two items pushed");
    run.close_input();
    for (const Sample& s : {good(6), bad, make_bundle_sample({bad, good(7)})}) {
      require(!run.push(s) && !run.try_push("in", s), row.what + ": a Sample after close_input");
    }
    require(!run.push({other}) && !run.try_push("in", {other}),
            row.what + ": a list after close_input");
    require_contains(run.last_error(), "input is closed", row.what);
    run.close();
  }
}

void fan_out_by_handle_reuse() {
  Graph g;
  const Graph::Handle image = g.input("image");
  g.output("preview", image);
  g.output("model", image);
  Run run = g.build(dataflow());
  require(run.can_push() && !run.can_pull(), "one input, two outputs");
  require(run.output_names() == std::vector<std::string>({"model", "preview"}), "output names");
  const Tensor t = framed(rgb(7), 77);
  require(run.push({t}), "the unnamed push reaches the only input");
  const Tensor a = pull_one(run, "preview", 2000ms, "preview");
  const Tensor b = pull_one(run, "model", 2000ms, "model");
  require(bytes_of(a) == bytes_of(t) && bytes_of(b) == bytes_of(t), "both outputs get the bytes");
  require(a.stamp().frame_id == 77 && b.stamp().frame_id == 77, "both carry the frame_id");
  require(a.stamp().seq == b.stamp().seq, "one message: one seq");
  require(a.storage && b.storage && a.storage->data == b.storage->data,
          "one slot leased by both outputs: no copy per output");
  // The old surface, the same message.
  require(run.push(Sample{[] {
    Sample s;
    s.kind = SampleKind::Tensor;
    s.tensor = rgb(8);
    s.frame_id = 88;
    return s;
  }()}),
          "Sample push");
  const Sample sa = pull_sample(run, "preview", 2000, "preview Sample");
  const Sample sb = pull_sample(run, "model", 2000, "model Sample");
  require(sa.frame_id == 88 && sb.frame_id == 88, "Sample identity on both");
  require(sa.stream_id == "image" && sb.stream_id == "image", "stream_id is the input's name");
  require(sa.input_seq == 1 && sb.input_seq == 1, "input_seq per input");
  run.close();
}

// Blocking push into a fan-out waits for room on every link; each output keeps its own depth.
void fan_out_blocking_push_waits_for_every_link() {
  // queue_depth 1: link a = max(1, 2), link b = max(1, 4).
  Graph g = fan_out(out_options(2), out_options(4));
  Run run = g.build(dataflow(1));
  require(run.push({framed(rgb(1), 1)}) && run.push({framed(rgb(2), 2)}), "two fit both links");
  auto blocked = start<bool>([&run] { return run.push({framed(rgb(3), 3)}); });
  require(!finished_within(blocked, 300ms), "the third push waits: link a is full, b has room");
  require(pull_one(run, "a", 2000ms, "free a").stamp().frame_id == 1, "a's oldest");
  await(blocked, 2000ms, "the push after a pull on a");
  require(blocked->error.empty() && blocked->value, "the waiting push published");
  require(drain(run, "a") == std::vector<std::int64_t>({2, 3}), "a: nothing dropped");
  require(drain(run, "b") == std::vector<std::int64_t>({1, 2, 3}), "b: everything, in order");
  run.close();
}

// try_push into a fan-out: refused only when every link refuses (DropIncoming); a link that took
// it makes it accepted and the other's refusal is that output's drop. Under Block a full link
// refuses the push for all (it never drops). KeepLatest never refuses.
void fan_out_try_push_policies() {
  {
    Graph g = fan_out(out_options(2), out_options(4));
    Run run = g.build(dataflow(1, OverflowPolicy::DropIncoming));
    MeasureScope scope = run.start_measurement();
    std::vector<bool> accepted;
    for (int i = 1; i <= 5; ++i) {
      accepted.push_back(run.try_push({framed(rgb(static_cast<std::uint8_t>(i)), i)}));
    }
    const MeasureCounters c = scope.stop().counters;
    require(accepted == std::vector<bool>({true, true, true, true, false}),
            "DropIncoming: refused only when a and b are both full");
    require(c.inputs_dropped == 1U,
            "one input drop (the fifth), got " + std::to_string(c.inputs_dropped));
    require(c.outputs_dropped == 2U, "a refused the third and fourth while b took them, got " +
                                         std::to_string(c.outputs_dropped));
    require(c.inputs_pushed == 4U && c.outputs_ready == 6U,
            "four items published, six deliveries; got " + std::to_string(c.inputs_pushed) + " / " +
                std::to_string(c.outputs_ready));
    require(drain(run, "a") == std::vector<std::int64_t>({1, 2}), "a keeps the first two");
    require(drain(run, "b") == std::vector<std::int64_t>({1, 2, 3, 4}), "b keeps four");
    run.close();
  }
  {
    Graph g = fan_out(out_options(2), out_options(4));
    Run run = g.build(dataflow(1, OverflowPolicy::Block));
    require(run.try_push({framed(rgb(1), 1)}) && run.try_push({framed(rgb(2), 2)}), "two fit");
    require(!run.try_push({framed(rgb(3), 3)}), "Block: a full link refuses the push for all");
    require(drain(run, "b") == std::vector<std::int64_t>({1, 2}), "b got nothing more");
    run.close();
  }
  {
    Graph g = fan_out(out_options(2), out_options(4));
    Run run = g.build(dataflow(1, OverflowPolicy::KeepLatest));
    for (int i = 1; i <= 6; ++i) {
      require(run.try_push({framed(rgb(static_cast<std::uint8_t>(i)), i)}),
              "KeepLatest never refuses: " + std::to_string(i));
    }
    require(drain(run, "a") == std::vector<std::int64_t>({5, 6}), "a keeps the newest two");
    require(drain(run, "b") == std::vector<std::int64_t>({3, 4, 5, 6}), "b keeps the newest four");
    run.close();
  }
  // Under KeepLatest the drops are the input's: the accepted frames that the Output which missed
  // most did not get.
  struct Row {
    std::string what;
    int depth_a;
    int depth_b;
    bool read_b;
    std::uint64_t dropped;
  };
  for (const Row& row : {Row{"both keep one", 1, 1, false, 19}, Row{"b keeps six", 2, 6, false, 18},
                         Row{"b is read", 1, 1, true, 19}}) {
    Graph g = fan_out(out_options(row.depth_a), out_options(row.depth_b));
    Run run = g.build(dataflow(1, OverflowPolicy::KeepLatest));
    MeasureScope scope = run.start_measurement();
    for (int i = 1; i <= 20; ++i) {
      require(run.try_push({framed(rgb(static_cast<std::uint8_t>(i)), i)}), row.what);
      if (row.read_b) {
        require(pull_one(run, "b", 2000ms, row.what).stamp().frame_id == i, row.what);
      }
    }
    const MeasureReport report = scope.stop();
    const MeasureCounters& c = report.counters;
    require(c.inputs_dropped == row.dropped && c.outputs_dropped == 0U &&
                report.input.dropped_frames == row.dropped && c.inputs_pushed == 20U,
            row.what + ": " + std::to_string(row.dropped) + " expected, got inputs_dropped " +
                std::to_string(c.inputs_dropped) + ", outputs_dropped " +
                std::to_string(c.outputs_dropped) + ", dropped_frames " +
                std::to_string(report.input.dropped_frames));
    run.close();
  }
}

// Output drop = true beside a blocking output, under Block: the blocking push evicts on the lossy
// output and waits for the other. Under a dropping try_push policy that mix is refused at build.
void fan_out_mixed_drop() {
  {
    Graph g = fan_out(out_options(2, /*drop=*/true), out_options(3));
    Run run = g.build(dataflow(1));
    for (int i = 1; i <= 3; ++i) {
      require(run.push({framed(rgb(static_cast<std::uint8_t>(i)), i)}),
              "push " + std::to_string(i) + " never waits on the lossy output");
    }
    auto blocked = start<bool>([&run] { return run.push({framed(rgb(4), 4)}); });
    require(!finished_within(blocked, 300ms), "the fourth push waits for b");
    require(pull_one(run, "b", 2000ms, "free b").stamp().frame_id == 1, "b's oldest");
    await(blocked, 2000ms, "the push after a pull on b");
    require(blocked->value, "published");
    require(drain(run, "a") == std::vector<std::int64_t>({3, 4}), "a keeps the newest two");
    require(drain(run, "b") == std::vector<std::int64_t>({2, 3, 4}), "b lost nothing");
    run.close();
  }
  {
    Graph g = fan_out(out_options(2, /*drop=*/true), out_options(3));
    require_neat_error([&] { (void)g.build(dataflow(1, OverflowPolicy::DropIncoming)); },
                       error_codes::kOptionOutOfRange, "OutputOptions::drop");
  }
}

// A push blocked on one link of a fan-out (the other has room) ends with stop, within 1 s.
void stop_with_push_blocked_on_one_link() {
  Graph g = fan_out(out_options(2), out_options(8));
  Run run = g.build(dataflow(1));
  require(run.push({rgb(1)}) && run.push({rgb(2)}), "link a full");
  auto blocked = start<bool>([&run] { return run.push({rgb(3)}); });
  require(!finished_within(blocked, 300ms), "blocked on a while b has room");
  const auto t0 = Clock::now();
  run.stop();
  await(blocked, 1000ms, "the blocked push after stop");
  require(ms_since(t0) < 1000, "stop is bounded");
  require(!blocked->value, "the blocked push is not accepted after stop: " + blocked->error);
  require(!run.push({rgb(4)}), "a push after stop is refused");
  require(run.pull("b", 1000ms).status() == PullStatus::Closed, "b is Closed after stop");
  run.close();
}

// One output's pull times out while another output of the Run has data.
void per_endpoint_pull_timeouts() {
  {
    Graph g = fan_out(out_options(4), out_options(4));
    Run run = g.build(dataflow());
    require(run.push({framed(rgb(1), 1)}), "push");
    (void)pull_one(run, "a", 2000ms, "a");
    const auto t0 = Clock::now();
    const Result<TensorList> r = run.pull("a", 120ms);
    const auto waited = ms_since(t0);
    require(r.status() == PullStatus::Timeout, "a is empty");
    require(waited >= 100 && waited < 1000, "a's timeout is its own: " + std::to_string(waited));
    require_contains(r.error().message, "Run::pull(\"a\")", "the timeout names its output");
    require(poll(run, "b") == PullStatus::Ok, "b still had the message");
    run.close();
  }
  {
    Graph g;
    g.output("left_out", g.input("left"));
    g.output("right_out", g.input("right"));
    Run run = g.build(dataflow());
    require(run.push("left", {rgb(1)}), "left push");
    // right was never pushed: its pull waits for its first push, and times out on its own.
    const auto t0 = Clock::now();
    require(run.pull("right_out", 120ms).status() == PullStatus::Timeout, "right times out");
    require(ms_since(t0) >= 100, "right waited its timeout");
    require(poll(run, "left_out") == PullStatus::Ok, "left was not affected");
    run.close();
  }
}

void on_output_per_endpoint() {
  Graph g = fan_out(out_options(8), out_options(8));
  Run run = g.build(dataflow());
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::int64_t> got_a;
  std::vector<std::int64_t> got_b;
  run.on_output("a", [&](TensorList t) {
    std::lock_guard<std::mutex> lock(mu);
    got_a.push_back(t.front().stamp().frame_id);
    cv.notify_all();
  });
  run.on_output("b", [&](TensorList t) {
    std::lock_guard<std::mutex> lock(mu);
    got_b.push_back(t.front().stamp().frame_id);
    cv.notify_all();
  });
  require(run.pull("a", 10ms).status() == PullStatus::Error, "a belongs to its callback");
  for (int i = 1; i <= 5; ++i) {
    require(run.push({framed(rgb(static_cast<std::uint8_t>(i)), i)}), "push " + std::to_string(i));
  }
  {
    std::unique_lock<std::mutex> lock(mu);
    require(cv.wait_for(lock, 3s, [&] { return got_a.size() == 5U && got_b.size() == 5U; }),
            "each callback receives every item");
    require(got_a == std::vector<std::int64_t>({1, 2, 3, 4, 5}) && got_b == got_a,
            "in order on both: " + frames_text(got_a) + " " + frames_text(got_b));
  }
  run.stop();
  run.close();
}

// Public boundaries inside the graph are elided as GStreamer elides them: a Branch helper's and a
// connected route fragment's Input and Output declarations are not endpoints.
void elided_boundaries() {
  {
    Graph source("image");
    source.add(nodes::Input("image"));
    Graph branch = graphs::Branch("image", {"preview", "model"});
    Graph preview("preview");
    preview.add(nodes::Output("preview"));
    Graph model("model");
    model.add(nodes::Output("model"));
    Graph app;
    app.connect(source, branch);
    app.connect(branch, preview);
    app.connect(branch, model);
    Run run = app.build(dataflow());
    require(run.input_names() == std::vector<std::string>({"image"}), "Branch: one input");
    require(run.output_names() == std::vector<std::string>({"model", "preview"}),
            "Branch: two outputs");
    require(run.push("image", {framed(rgb(5), 5)}), "Branch push");
    const Tensor a = pull_one(run, "preview", 2000ms, "Branch preview");
    const Tensor b = pull_one(run, "model", 2000ms, "Branch model");
    require(a.storage->data == b.storage->data && a.stamp().frame_id == 5, "one message, shared");
    run.close();
  }
  {
    Graph source("image");
    source.add(nodes::Input("raw"));
    Graph route("route");
    route.add(nodes::Input("image"));
    route.add(nodes::Output("classes"));
    route.connect("image", "classes");
    Graph sink("classes");
    sink.add(nodes::Output("classes"));
    Graph app;
    app.connect(source, route);
    app.connect(route, sink);
    Run run = app.build(dataflow());
    require(run.can_push() && run.can_pull(), "a linear chain through elided boundaries");
    require(run.push("raw", {rgb(6)}), "connected fragments push");
    require(bytes_of(pull_one(run, "classes", 2000ms, "connected fragments")) == bytes_of(rgb(6)),
            "connected fragments round trip");
    run.close();
  }
}

void seeds() {
  {
    Graph g = fan_out(out_options(4), out_options(4));
    Run run = g.build(TensorList{rgb(1, 16, 8)}, dataflow());
    require_neat_error([&] { (void)run.push({rgb(1)}); }, error_codes::kInputShape,
                       "out of bounds");
    require(run.push({rgb(2, 16, 8)}), "the seed bound the one input");
    require(poll(run, "a") == PullStatus::Ok && poll(run, "b") == PullStatus::Ok, "both outputs");
    run.close();
  }
  {
    Graph g;
    g.output("left_out", g.input("left"));
    g.output("right_out", g.input("right"));
    // A mistake both backends refuse: GStreamer's own error, not a refusal of the Dataflow
    // backend.
    bool threw = false;
    try {
      (void)g.build(TensorList{rgb(1)}, dataflow());
    } catch (const std::exception& e) {
      threw = true;
      require_contains(e.what(), "graph has no unambiguous default input",
                       "a seed for a graph of several Inputs is GStreamer's error");
    }
    require(threw, "a seed for a graph of several Inputs fails the build");
  }
}

// A frame's format said only by its Sample, over a tensor without an ImageSpec: the first frame
// binds the input as that format, and a later frame of another one is refused as a tensor that
// says so itself is. Every other name (a dtype, an encoded or planar format, none) is not read,
// and a tensor's own ImageSpec counts before its Sample's name.
void format_named_by_the_sample() {
  using Format = ImageSpec::PixelFormat;
  const auto named = [](const std::string& format, bool spec = false) {
    Sample s;
    s.kind = SampleKind::TensorSet;
    s.tensors = {rgb(3)};
    if (!spec) {
      s.tensors.front().semantic.image.reset();
    }
    s.format = format;
    s.frame_id = 1;
    return s;
  };
  const auto pulled = [](Run& run, const char* output, Format want, const std::string& what) {
    Sample out;
    PullError error;
    require(run.pull(output, 5000, out, &error) == PullStatus::Ok, what + ": " + error.message);
    require(out.tensors.size() == 1U && out.tensors.front().semantic.image &&
                out.tensors.front().semantic.image->format == want,
            what + ": the frame comes back in its format, not " + out.format);
  };
  const auto refused = [](const std::function<void()>& push) {
    require_neat_error(push, error_codes::kInputShape, "BGR frames (the Sample's format)");
    require_neat_error(push, error_codes::kInputShape, "push RGB frames");
  };
  Sample tagged = named("");
  tagged.payload_tag = "BGR";
  Sample one = named("BGR");
  one.kind = SampleKind::Tensor;
  one.tensor = one.tensors.front();
  one.tensors.clear();
  for (const Sample& first : {named("BGR"), named("bgr"), tagged, one}) {
    Graph g;
    g.add(nodes::Input()).add(nodes::Output("out"));
    Run run = g.build(first, dataflow());
    require(run.push(first), "a frame like the seed");
    pulled(run, "out", Format::BGR, "seed named by its Sample");
    run.close();
  }
  {
    Graph g;
    g.add(nodes::Input()).add(nodes::Output("out"));
    Run run = g.build(TensorList{rgb(1)}, dataflow());
    refused([&] { (void)run.push(named("BGR")); });
    refused([&] { (void)run.try_push(tagged); });
    for (const char* other : {"RGB", "rgb", "", "UINT8", "BBOX", "H264", "NV12", "ENCODED"}) {
      require(run.push(named(other)), std::string("a Sample that says '") + other + "'");
      pulled(run, "out", Format::RGB, std::string("a Sample that says '") + other + "'");
    }
    require(run.push(named("BGR", /*spec=*/true)), "the tensor says RGB itself");
    pulled(run, "out", Format::RGB, "the tensor's own format counts");
    run.close();
  }
  {
    // Named inputs: each bound by its first push.
    Graph g;
    g.output("a_out", g.input("a"));
    g.output("b_out", g.input("b"));
    Run run = g.build(dataflow());
    require(run.push("a", named("RGB")) && run.push("b", named("BGR")), "first pushes");
    pulled(run, "a_out", Format::RGB, "input a");
    pulled(run, "b_out", Format::BGR, "input b");
    refused([&] { (void)run.push("a", named("BGR")); });
    run.close();
  }
  {
    // Inputs of a Combine, which bind by their declaration.
    InputOptions in;
    in.payload_type = PayloadType::Image;
    in.format = FormatTag::RGB;
    in.width = 32;
    in.height = 24;
    in.depth = 3;
    OutputOptions pair;
    pair.combine_policy = CombinePolicy::ByFrame;
    Graph g;
    const auto out = nodes::Output("pair", pair);
    g.connect(nodes::Input("a", in), out);
    g.connect(nodes::Input("b", in), out);
    Run run = g.build(dataflow());
    require(run.push("a", named("RGB")), "a Combine's input");
    refused([&] { (void)run.push("b", named("BGR")); });
    run.close();
  }
}

// The caps of a pulled Sample are its own item's when the frame size changes within a Run.
void caps_follow_the_frame() {
  InputOptions in;
  in.format = FormatTag::RGB;
  in.max_width = 64;
  in.max_height = 48;
  Graph g;
  g.add(nodes::Input(in)).add(nodes::Output("out"));
  Run run = g.build(TensorList{rgb(1, 64, 48)}, dataflow());
  for (const auto& [w, h] : {std::pair{64, 48}, {32, 24}, {32, 24}, {24, 32}, {64, 48}}) {
    require(run.push(TensorList{rgb(1, w, h)}), "a frame within the bound");
    Sample out;
    PullError error;
    require(run.pull("out", 5000, out, &error) == PullStatus::Ok, error.message);
    require_contains(out.caps_string,
                     "width=(int)" + std::to_string(w) + ", height=(int)" + std::to_string(h),
                     "the caps of a frame of another size than the one before");
  }
  run.close();
}

// A tensor that says its detection format: the caps say it too, beside the tensor's dtype, as
// GStreamer's do. An item of several tensors, and a format GStreamer has no name for, say the
// dtype.
void caps_say_the_detection_format() {
  const auto boxes = [](TensorDType dtype, const std::string& format) {
    Tensor t =
        dtype == TensorDType::UInt8
            ? Tensor::from_vector(std::vector<std::uint8_t>(232, 7), {232}, TensorMemory::CPU)
            : Tensor::from_vector(std::vector<float>(232, 7.0F), {232}, TensorMemory::CPU);
    if (!format.empty()) {
      t.semantic.detection = DetectionSpec{format};
    }
    return t;
  };
  struct Case {
    TensorDType dtype;
    std::string says, format, caps_dtype;
    std::size_t tensors = 1;
  };
  const auto bytes = TensorDType::UInt8, floats = TensorDType::Float32;
  for (const Case& c : std::vector<Case>{
           {bytes, "", "UINT8", "UINT8"},
           {bytes, "BBOX", "BBOX", "UINT8"},
           {bytes, "bbox_pose", "BBOX_POSE", "UINT8"},
           {bytes, "BBOX_SEGMENTATION", "BBOX_SEGMENTATION", "UINT8"},
           {bytes, "BBOX_SEGMENTATION_POSE", "BBOX_SEGMENTATION_POSE", "UINT8"},
           {bytes, "BBOX_OBB_V1", "UINT8", "UINT8"},
           {bytes, "BBOX", "UINT8", "UINT8", 2},
           {floats, "", "EVXX_FLOAT32", "EVXX_FLOAT32"},
           {floats, "BBOX", "BBOX", "FP32"},
       }) {
    const TensorList item(c.tensors, boxes(c.dtype, c.says));
    Graph g;
    g.add(nodes::Input()).add(nodes::Output("out"));
    Run run = g.build(item, dataflow());
    for (int push = 0; push < 2; ++push) {
      const std::string what = c.says + " push " + std::to_string(push);
      require(run.push(item), what);
      const Sample out = pull_sample(run, "out", 5000, what.c_str());
      require_contains(out.caps_string, "format=(string)" + c.format + ",", what);
      require_contains(out.caps_string, "dtype=(string)" + c.caps_dtype, what);
      const auto& detection = out.tensors.front().semantic.detection;
      require((detection ? detection->format : std::string()) == c.says, what + ": its label");
      require(bytes_of(out.tensors.front()) == bytes_of(item.front()), what + ": its bytes");
    }
    run.close();
  }
}

void alloc_on_named_inputs() {
  Graph g;
  g.output("a_out", g.input("a", {2, 4}, TensorDType::UInt8));
  g.output("b_out", g.input("b", {3}, TensorDType::Float32));
  Run run = g.build(dataflow());
  Tensor ta = run.alloc("a");
  Tensor tb = run.alloc("b");
  require(ta.shape == std::vector<std::int64_t>({2, 4}) && tb.dtype == TensorDType::Float32,
          "each input's declaration");
  {
    auto map = ta.storage->map(MapMode::Write);
    std::memset(map.data, 0x5A, map.size_bytes);
  }
  require(run.push("a", {ta}), "commit a's slot");
  const Tensor out = pull_one(run, "a_out", 2000ms, "a's slot");
  require(bytes_of(out) == std::vector<std::uint8_t>(8, 0x5A), "a's bytes");
  require(poll(run, "b_out") == PullStatus::Timeout, "nothing on b");
  run.close();
}

// What a push proposes (Tensor::with_stamp) is on the result, by every verb and form.
void stamps_come_back() {
  const std::vector<sima_test::StampRow> rows = sima_test::stamp_rows();
  {
    Graph g;
    g.output("out", g.input("in"));
    Run run = g.build(dataflow());
    for (const sima_test::StampRow& row : rows) {
      const Tensor t = rgb(1).with_stamp(row.stamp);
      const auto check = [&](const Tensor& pulled, const char* verb) {
        sima_test::require_stamp(pulled.stamp(), row.stamp, std::string(verb) + " " + row.name);
      };
      require(run.push("in", {t}), "push");
      const Tensor first = pull_one(run, "out", 2000ms, "push");
      check(first, "push");
      require(run.push("in", {first}), "a pulled tensor pushed again");
      check(pull_one(run, "out", 2000ms, "again"), "a pulled tensor pushed again");
      require(run.try_push("in", {t}), "try_push");
      check(pull_one(run, "out", 2000ms, "try_push"), "try_push");
      check(run.run(TensorList{t}, 2000).front(), "run");
      // The Sample form of a pull: the time without its clock, which its tensor's stamp names.
      require(run.push("in", {t}), "push for a Sample pull");
      const Sample s = pull_sample(run, "out", 2000, "Sample pull");
      require(s.pts_ns == (row.stamp.source_time.valid() ? row.stamp.source_time.ns : -1),
              "Sample::pts_ns " + row.name);
      check(s.tensors.front(), "Sample pull");
    }
    // A pushed Sample names no clock: its pts_ns is a time of the source's own.
    Sample s;
    s.kind = SampleKind::Tensor;
    s.tensor = rgb(2);
    s.pts_ns = 77;
    require(run.push("in", s), "push(Sample)");
    require(pull_one(run, "out", 2000ms, "push(Sample)").stamp().source_time ==
                TimePoint{77, ClockId::SensorLocal},
            "a pushed Sample's pts_ns is on SensorLocal");
    run.close();
  }
  {
    // Two inputs, each on its own clock; a record on one, a slot of the Run on the other.
    Graph g;
    g.output("left_out", g.input("left"));
    g.output("right_out", g.input("right", {2, 3}, TensorDType::Float32));
    Run run = g.build(dataflow());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const sima_test::StampRow& left = rows[i];
      const sima_test::StampRow& right = rows[(i + 1U) % rows.size()];
      const Tensor record = Tensor::record({floats(1.0F), floats(2.0F)});
      require(run.push("left", {record.with_stamp(left.stamp)}), "push a record");
      const Tensor slot = run.alloc("right");
      {
        const auto map = slot.storage->map(MapMode::Write);
        std::memset(map.data, 0, map.size_bytes);
      }
      require(run.push("right", {slot.with_stamp(right.stamp)}), "push an allocated tensor");
      const Result<TensorList> fields = run.pull("left_out", 2000ms);
      require(fields.ok() && fields->size() == 2U, "the record's two fields");
      for (const Tensor& field : *fields) {
        sima_test::require_stamp(field.stamp(), left.stamp, "a record's field, " + left.name);
      }
      sima_test::require_stamp(pull_one(run, "right_out", 2000ms, "right").stamp(), right.stamp,
                               "the other input, " + right.name);
    }
    run.close();
  }
}

// What the program gets to read: which Node or option it is, and a way out that this backend runs.
void refusals_name_a_way_out() {
  const auto refused = [](const std::shared_ptr<Node>& node, const char* subject,
                          const char* fact) {
    Graph g;
    g.add(nodes::Input());
    g.add(node);
    g.add(nodes::Output());
    require_refused(g, error_codes::kPipelineShape,
                    std::string("Graph::build: node ") + subject +
                        " is not carried by the Dataflow backend: " + fact);
  };
  InputOptions floats_in;
  floats_in.shape = {16};
  floats_in.dtype = TensorDType::Float32;
  const char* const converts =
      "it is a GStreamer converter: use nodes::ColorConvert to change the format and "
      "nodes::Resize to change the size; both run on the EV74";
  const char* const reads =
      "this backend reads the H.264 video of MP4 and MOV files (nodes::groups::VideoInputGroup) "
      "and "
      "the Motion JPEG of an HTTP camera (nodes::groups::HttpMjpegDecodedInput), each up to its "
      "decoder, no other file and no other HTTP address: put another video file's H.264 into an "
      "MP4 file (ffmpeg -i input -c copy output.mp4), or read an image in the program (cv::imread) "
      "and push it, "
      "Tensor::from_cv_mat, into an Input";
  const char* const decodes =
      "this backend decodes the stream of a camera and the H.264 video of an MP4 or MOV file "
      "(nodes::groups::VideoInputGroup) only: decode in the program (cv::imdecode for a JPEG) and "
      "push each frame, Tensor::from_cv_mat, into an Input";
  const char* const sends =
      "this backend sends a camera's own H.264 or H.265 stream (groups::RtspEncodedInput into a "
      "groups::VideoSender made with VideoSenderOptions::Passthrough) and the video that it "
      "encodes itself, on the hardware encoder, from a camera's decoded frames or from frames "
      "pushed into an Input (VideoSenderOptions::FromRaw): use one of these, or end the graph in "
      "an Output";
  refused(nodes::VideoConvert(), "VideoConvert", converts);
  refused(nodes::VideoScale(), "VideoScale", converts);
  refused(nodes::VideoRate(), "VideoRate",
          "it limits a camera's decoded frames, right behind the decoder (or its Queue): push "
          "fewer frames, or pull only the newest one (OutputOptions::Latest())");
  refused(nodes::JpegDecode(), "JpegDecode", decodes);
  refused(nodes::ImageDecode(), "ImageDecode", decodes);
  // Encoded pictures that the program pushes: the parser of each codec (H.265 has none but a
  // fragment) and the decoder.
  refused(nodes::H264Parse(), "H264Parse", decodes);
  refused(nodes::JpegParse(), "JpegParse", decodes);
  refused(nodes::SimaDecode(), "SimaDecode", decodes);
  refused(nodes::Custom("h265parse"), "CustomNode 'h265parse'",
          "it is a GStreamer fragment, and this backend runs no GStreamer element");
  refused(nodes::FileInput("a.jpg"), "FileInput 'a.jpg'", reads);
  {
    nodes::groups::ImageInputGroupOptions image;
    image.path = "a.jpg";
    Graph g;
    g.add(nodes::groups::ImageInputGroup(image));
    g.add(nodes::Output());
    require_refused(g, error_codes::kPipelineShape,
                    std::string("node FileInput 'a.jpg' is not carried by the Dataflow backend: ") +
                        reads,
                    "To run this program on the GStreamer backend");
  }
  refused(nodes::SimaEncode(), "SimaEncode",
          "this backend encodes video to send it, in one line of nodes, and right behind node "
          "SimaEncode it takes a H264Parse and nothing else: use groups::VideoSender");
  refused(nodes::H264EncodeSima(640, 480, 30), "H264EncodeSima",
          "this backend encodes video to send it, in one line of nodes, and right behind node "
          "H264EncodeSima it takes a H264Parse and nothing else: use groups::VideoSender");
  refused(nodes::UdpOutput(), "UdpOutput", sends);
  {
    Graph g;
    g.add(nodes::Input());
    require_refused(g, error_codes::kPipelineShape,
                    "it has no public Output: add nodes::Output() as its last node");
  }
  {
    Graph g;
    const std::size_t stage =
        g.append_runtime_vertex_for_internal_graph_(graph::nodes::Map([](Sample&) {}, "stage"));
    (void)stage;
    require_refused(
        g, error_codes::kPipelineShape,
        "step Map with other nodes in its Graph is not carried by the Dataflow backend: "
        "build the GenAI fragment as a Graph of its own");
  }
  {
    Graph from("from");
    from.add(nodes::Input("in", floats_in));
    Graph to("to");
    to.add(nodes::Output("out"));
    Graph g;
    GraphLinkOptions link;
    link.stream_id = "cam0";
    g.connect(from, to, link);
    Run run = g.build(dataflow());
    Stamp stamp;
    stamp.stream_name = "mine";
    const Tensor own =
        Tensor::from_vector(std::vector<float>(16), {16}, TensorMemory::CPU).with_stamp(stamp);
    require(run.push("in", {own}) && run.push("in", {own}), "push over a link with a stream_id");
    require(pull_sample(run, "out", 2000, "link stream_id").stream_id == "cam0",
            "the link's stream_id is every result's");
    require(pull_one(run, "out", 2000ms, "link stream_id").stamp().stream_name == "cam0",
            "of a TensorList too");
  }
  // Two Inputs that the program gave no name: not a name it never wrote.
  Graph g;
  g.connect(nodes::Input(floats_in), nodes::Output("x"));
  g.connect(nodes::Input(floats_in), nodes::Output("y"));
  // The build's error has no code: validate gives the one of a graph's shape.
  (void)sima_test::validated(g, error_codes::kPipelineShape, "two Inputs without a name");
  std::string said;
  try {
    (void)g.build(dataflow());
  } catch (const std::exception& e) {
    said = e.what();
  }
  require_contains(said, "the graph has 2 Inputs without a name: give each a name",
                   "two Inputs without a name");
}

void graphs_not_carried() {
  // Fan-in: two Inputs into one Output, which both backends refuse.
  {
    Graph g;
    g.add(nodes::Input("left"));
    g.add(nodes::Input("right"));
    g.add(nodes::Output("combined"));
    g.connect("left", "combined");
    g.connect("right", "combined");
    require_neat_error(
        [&] { (void)g.build(dataflow()); }, error_codes::kPipelineShape,
        "Output \"combined\" has multiple producers, and nothing says which of their items belong "
        "together.\nHint: set OutputOptions::combine_policy to CombinePolicy::ByFrame or "
        "CombinePolicy::ByPts, or OutputOptions::match_within");
  }
  // A Combine that forwards the items one by one: ByFrame and ByPts run.
  {
    Graph join = graphs::Combine({"left", "right"}, "combined", CombinePolicy::RoundRobin);
    require_refused(join, error_codes::kPipelineShape,
                    "Output \"combined\" is not carried by the Dataflow backend: its "
                    "CombinePolicy::RoundRobin forwards the items of its inputs one by one: "
                    "give each input an Output of its own");
  }
  // Links that keep the newest item only (GraphLinkPolicy::RealtimeLatestByStream): from pushed
  // Inputs into one Output, and beside another link into a Node.
  {
    GraphLinkOptions latest;
    latest.policy = GraphLinkPolicy::RealtimeLatestByStream;
    const auto one = [](const std::string& name, const std::shared_ptr<Node>& node) {
      Graph graph(name);
      graph.add(node);
      return graph;
    };
    const Graph out = one("out", nodes::Output("out"));
    Graph join;
    join.connect(one("left", nodes::Input("left")), out, latest);
    join.connect(one("right", nodes::Input("right")), out, latest);
    require_refused(join, error_codes::kPipelineShape,
                    "2 links join in it with GraphLinkPolicy::RealtimeLatestByStream, and this "
                    "backend joins cameras so, not pushed Inputs: push all of the streams into one "
                    "Input, each item with its Sample::stream_id");
    InputOptions scores;
    scores.payload_type = PayloadType::Tensor;
    scores.dtype = TensorDType::Float32;
    scores.shape = {4, 8};
    const Graph in = one("in", nodes::Input("in", scores));
    Graph classes = one("classes", nodes::SimaArgMax({}));
    classes.add(nodes::Output("classes"));
    Graph fork;
    fork.connect(in, one("raw", nodes::Output("raw")), latest);
    fork.connect(in, classes, latest);
    require_refused(fork, error_codes::kPipelineShape,
                    "beside other links, by one with GraphLinkPolicy::RealtimeLatestByStream, and "
                    "this backend drops frames so in front of Outputs only: connect it without "
                    "options, and drop at the push (RunOptions::overflow_policy = KeepLatest)");
  }
  // An Input that feeds nothing.
  {
    Graph g;
    g.add(nodes::Input("left"));
    g.add(nodes::Input("right"));
    g.add(nodes::Output("out"));
    g.connect("left", "out");
    require_refused(g, error_codes::kPipelineShape, "connected to no Output");
  }
  // Two Outputs sharing one public name.
  {
    Graph input("image");
    input.add(nodes::Input());
    Graph a("classes");
    a.add(nodes::Output());
    Graph b("classes");
    b.add(nodes::Output());
    Graph app;
    app.connect(input, a);
    app.connect(input, b);
    // A mistake both backends refuse: GStreamer's own error (ExecutionGraphCompiler), not a
    // refusal of the Dataflow backend.
    bool threw = false;
    try {
      (void)app.build(dataflow());
    } catch (const std::exception& e) {
      threw = true;
      require_contains(e.what(), "' is used by more than one output",
                       "a name two Outputs share is GStreamer's error");
      require(std::string(e.what()).find("Dataflow") == std::string::npos,
              std::string("a name two Outputs share names no backend: ") + e.what());
    }
    require(threw, "a name two Outputs share fails the build");
  }
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_endpoints_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   two_inputs_two_outputs();
                   refused_pushes();
                   fan_out_by_handle_reuse();
                   fan_out_blocking_push_waits_for_every_link();
                   fan_out_try_push_policies();
                   fan_out_mixed_drop();
                   stop_with_push_blocked_on_one_link();
                   per_endpoint_pull_timeouts();
                   on_output_per_endpoint();
                   elided_boundaries();
                   seeds();
                   format_named_by_the_sample();
                   caps_follow_the_frame();
                   caps_say_the_detection_format();
                   alloc_on_named_inputs();
                   stamps_come_back();
                   refusals_name_a_way_out();
                   graphs_not_carried();
                 }));
