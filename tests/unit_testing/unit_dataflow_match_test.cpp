// Matching by capture time on the Dataflow backend (OutputOptions::match_within, reuse_last), with
// pushed Inputs as branches, on the public API only. The times are the pushed stamps', so every
// row says exactly which items meet.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr auto kSoon = 5000ms; // for an item that is on its way
constexpr auto kNone = 30ms;   // for one that is not

std::int64_t now_ns() {
  return std::chrono::steady_clock::now().time_since_epoch().count();
}

RunOptions options(int queue_depth = 4, OverflowPolicy policy = OverflowPolicy::Block) {
  RunOptions opt;
  opt.queue_depth = queue_depth;
  opt.overflow_policy = policy;
  return opt;
}

InputOptions vector_input(std::int64_t count = 4) {
  InputOptions input;
  input.shape = {count};
  input.dtype = TensorDType::Float32;
  return input;
}

// A graph whose Inputs all go to Output "scene".
Graph scene_of(const std::vector<std::string>& branches, OutputOptions scene) {
  Graph app;
  const auto output = nodes::Output("scene", std::move(scene));
  for (const std::string& branch : branches) {
    app.connect(nodes::Input(branch, vector_input()), output);
  }
  return app;
}

// An item of value `value`, captured at `ms`; its frame_id is its value.
Tensor item(float value, double ms, ClockId clock = ClockId::Monotonic, std::int64_t count = 4) {
  Stamp stamp;
  stamp.frame_id = static_cast<std::int64_t>(value);
  stamp.source_time = {static_cast<std::int64_t>(ms * 1e6), clock};
  return Tensor::from_vector(std::vector<float>(static_cast<std::size_t>(count), value), {count},
                             TensorMemory::CPU)
      .with_stamp(stamp);
}

float value_of(const Tensor& tensor) {
  const auto map = tensor.storage->map(MapMode::Read);
  return *reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(map.data) +
                                         tensor.byte_offset);
}

// "objects cloud": the values of the next result, by branch; "-" when none comes.
std::string next(Run& run, const std::vector<std::string>& branches,
                 std::chrono::milliseconds wait = kSoon) {
  const Result<TensorList> result = run.pull("scene", wait);
  if (!result.ok()) {
    return "-";
  }
  require(result->size() == branches.size(), "a tensor per branch");
  std::string out;
  for (const std::string& branch : branches) {
    const Tensor& tensor = result[branch];
    require(tensor.stamp().frame_id == static_cast<std::int64_t>(value_of(tensor)),
            "each tensor has the stamp of its own item");
    out += (out.empty() ? "" : " ") + std::to_string(tensor.stamp().frame_id);
  }
  return out;
}

void require_same(const std::string& actual, const std::string& expected, const std::string& what) {
  require(actual == expected, what + ": expected '" + expected + "', got '" + actual + "'");
}

std::string timeout_text(Run& run, std::chrono::milliseconds wait = kNone) {
  const Result<TensorList> result = run.pull("scene", wait);
  require(result.status() == PullStatus::Timeout, "a pull with nothing to match times out");
  return result.error().message;
}

// Pulls until the reason is `text`: what was pushed reaches the match on its own thread.
void await_text(Run& run, const std::string& text, const std::string& what) {
  const std::int64_t end = now_ns() + std::chrono::nanoseconds(kSoon).count();
  std::string got = timeout_text(run);
  while (got.find(text) == std::string::npos && now_ns() < end) {
    got = timeout_text(run);
  }
  require_contains(got, text, what);
}

void push(Run& run, const std::string& input, const Tensor& tensor) {
  require(run.push(input, {tensor}), "push(\"" + input + "\"): " + run.last_error());
}

const std::vector<std::string> kPair{"objects", "cloud"};

void pairs() {
  Run run = scene_of(kPair, {.match_within = 20ms}).build(options());
  // One of each: a result at once, in the order the branches were connected, in either push order.
  push(run, "cloud", item(1, 105));
  push(run, "objects", item(2, 100));
  Result<TensorList> first = run.pull("scene", kSoon);
  require(first.ok() && first->size() == 2U, "the first match: " + first.error().message);
  require(value_of((*first)[0]) == 2 && value_of((*first)[1]) == 1, "the branches' order");
  require(first["cloud"].stamp().source_time == TimePoint{105'000'000, ClockId::Monotonic},
          "the item's own capture time, clock and nanoseconds");
  require_same(timeout_text(run, 0ms), "", "a poll has no text");
  for (const char* wrong : {"clouds", ""}) {
    try {
      (void)first[wrong];
      throw std::runtime_error("another name is refused");
    } catch (const std::out_of_range& e) {
      require_contains(e.what(), "its branches are \"objects\", \"cloud\"", "the branches listed");
    }
  }
  // The closest ones, each once: cloud 4 (133) beats cloud 3 (120) for objects 5 (135).
  for (const auto& [value, ms] : {std::pair{3, 120}, {4, 133}, {6, 166}}) {
    push(run, "cloud", item(static_cast<float>(value), ms));
  }
  push(run, "objects", item(5, 135));
  push(run, "objects", item(7, 168));
  require_same(next(run, kPair), "5 4", "the closest pair");
  push(run, "cloud", item(8, 200));
  push(run, "objects", item(9, 240)); // 40 ms from cloud 8: no partner
  require_same(next(run, kPair), "7 6", "the next pair");
  push(run, "cloud", item(10, 241));
  push(run, "cloud", item(11, 280));
  require_same(next(run, kPair), "9 10",
               "an item without a partner is dropped, the next match follows");
  // What an item says of itself comes back with it, not what the one before it said.
  for (const int k : {12, 13, 14}) {
    Tensor scaled = item(static_cast<float>(k), 400 + 100 * k);
    scaled.semantic.quant = QuantSpec{1.0F / static_cast<float>(k), k};
    push(run, "objects", scaled);
    push(run, "cloud", item(static_cast<float>(k), 400 + 100 * k));
    const Result<TensorList> match = run.pull("scene", kSoon);
    require(match.ok() && match["objects"].semantic.quant &&
                match["objects"].semantic.quant->zero_point == k && !match["cloud"].semantic.quant,
            "each branch's item has its own quantization");
  }
  run.close();
}

void reuse() {
  const std::vector<std::string> branches{"objects", "cloud", "position"};
  {
    // One place in front of the match: a push returns once the item before it was taken.
    Run run = scene_of(branches, {.match_within = 20ms, .reuse_last = {{"position", 50ms}}})
                  .build(options(1));
    push(run, "position", item(1, 90));
    push(run, "position", item(2, 99));
    push(run, "position", item(3, 104)); // after objects 4: not for its result
    push(run, "cloud", item(4, 101));
    push(run, "objects", item(4, 100));
    require_same(next(run, branches), "4 4 2", "the last one captured before the others");
    push(run, "position", item(4, 1000));
    push(run, "cloud", item(5, 140));
    push(run, "objects", item(5, 141));
    require_same(next(run, branches), "5 5 3", "a later one");
    push(run, "cloud", item(6, 150));
    push(run, "objects", item(6, 150));
    require_same(next(run, branches), "6 6 3", "used again");
    push(run, "cloud", item(7, 190));
    push(run, "objects", item(7, 190));
    await_text(run,
               "\"position\" has no item captured at most 50 ms before the others': 1 result was "
               "given up",
               "too old: no result");
    run.close();
  }
  Run run = scene_of(branches, {.match_within = 20ms,
                                .reuse_last = {{"position", std::chrono::milliseconds::max()}}})
                .build(options());
  push(run, "position", item(1, 1));
  for (const int k : {1000, 100'000}) {
    push(run, "cloud", item(static_cast<float>(k), k));
    push(run, "objects", item(static_cast<float>(k), k));
    require_same(next(run, branches), std::to_string(k) + " " + std::to_string(k) + " 1",
                 "any age");
  }
  run.close();
}

// A reused branch whose items are large keeps 16 of them. What arrives when that many were kept
// does not replace the one the last result used: the next result never has an older one.
void reuse_never_goes_back() {
  constexpr std::int64_t kLarge = 2048; // floats: 8 KiB
  const auto scene =
      nodes::Output("scene", {.match_within = 500ms, // older positions stay for it
                              .reuse_last = {{"position", std::chrono::milliseconds::max()}}});
  Graph app;
  app.connect(nodes::Input("objects", vector_input()), scene);
  app.connect(nodes::Input("cloud", vector_input()), scene);
  app.connect(nodes::Input("position", vector_input(kLarge)), scene);
  Run run = app.build(options(1)); // as in reuse()
  const auto result = [&](std::int64_t time, std::int64_t position) {
    push(run, "objects", item(static_cast<float>(time), time));
    push(run, "cloud", item(static_cast<float>(time), time));
    const std::string value = std::to_string(time);
    require_same(next(run, {"objects", "cloud", "position"}),
                 value + " " + value + " " + std::to_string(position), "the last position before");
  };
  const auto position = [&](std::int64_t time) {
    push(run, "position", item(static_cast<float>(time), time, ClockId::Monotonic, kLarge));
  };
  for (std::int64_t round = 0; round < 10; ++round) {
    const std::int64_t start = 1000 * round;
    for (int k = 1; k <= 16; ++k) { // as many as are kept of large items
      position(start + 10 * k);
    }
    result(start + 165, start + 160);
    position(start + 200); // after both results
    result(start + 180, start + 160);
  }
  run.close();
}

// Nobody pulls, and a try_push drops: whatever was dropped, the results that are left are in order
// and the newest is one of them.
void queues() {
  for (const bool latest : {true, false}) {
    OutputOptions scene = latest ? OutputOptions::Latest() : OutputOptions::EveryFrame(2);
    scene.match_within = 0ms;
    Run run = scene_of(kPair, scene).build(options(4, OverflowPolicy::KeepLatest));
    constexpr int kItems = 60;
    for (int k = 1; k <= kItems; ++k) {
      const auto value = static_cast<float>(k);
      for (const std::string& branch : kPair) {
        require(run.try_push(branch, {item(value, k)}), "KeepLatest takes every item");
      }
      std::this_thread::sleep_for(1ms);
    }
    std::int64_t seen = 0;
    int results = 0;
    while (seen != kItems) {
      const Result<TensorList> result = run.pull("scene", kSoon);
      require(result.ok(), "up to the newest: " + result.error().message);
      require(result["cloud"].stamp().frame_id == result["objects"].stamp().frame_id &&
                  result["cloud"].stamp().frame_id > seen,
              "in order");
      seen = result["cloud"].stamp().frame_id;
      ++results;
    }
    require(results <= 8, "only what waits in the queues: " + std::to_string(results));
    run.close();
  }
}

// A branch keeps 16 items while the other one is behind: of 40, the oldest 15 and the newest. The
// first match makes room: when it comes before item 40 has been taken in, item 39 stays as well.
void one_branch_ahead() {
  OutputOptions scene = OutputOptions::EveryFrame(64);
  scene.match_within = 0ms;
  Run run = scene_of(kPair, scene).build(options(1)); // as in reuse()
  for (const std::string& branch : kPair) {
    for (int k = 1; k <= 40; ++k) {
      push(run, branch, item(static_cast<float>(k), k));
    }
  }
  run.close_input();
  for (int k = 1; k <= 15; ++k) {
    require_same(next(run, kPair), std::to_string(k) + " " + std::to_string(k), "the oldest");
  }
  std::string newest = next(run, kPair);
  if (newest == "39 39") {
    newest = next(run, kPair);
  }
  require_same(newest, "40 40", "the newest");
  require(run.pull("scene", kSoon).status() == PullStatus::Closed, "then the end");
  run.close();
}

void surfaces() {
  // A Sample pull: a Bundle, a field per branch.
  Run run = scene_of(kPair, {.match_within = 20ms}).build(options());
  push(run, "objects", item(1, 100));
  push(run, "cloud", item(2, 90));
  Sample bundle;
  PullError err;
  require(run.pull("scene", 5000, bundle, &err) == PullStatus::Ok, "a Sample pull: " + err.message);
  require(bundle.kind == SampleKind::Bundle && bundle.fields.size() == 2U, "a Bundle");
  require(bundle.fields[1].stream_label == "cloud" && bundle.fields[1].port_name == "cloud" &&
              bundle.fields[1].frame_id == 2 && bundle.fields[1].pts_ns == 90'000'000,
          "a field is its branch's item");
  require(bundle.frame_id == 1 && bundle.pts_ns == 90'000'000,
          "the Bundle: the first branch's frame_id, the oldest time");
  // A Sample push names no clock: its time is on another one than the items before it.
  require_neat_error(
      [&] { (void)run.push("cloud", Sample(bundle.fields[1])); }, error_codes::kInputShape,
      "Run::push(\"cloud\"): this item's time is on ClockId::SensorLocal, and Output "
      "\"scene\" matches on ClockId::Monotonic");
  require_neat_error([&] { (void)run.push("cloud", {item(1, 1).with_stamp(Stamp{})}); },
                     error_codes::kInputShape,
                     "Run::push(\"cloud\"): Output \"scene\" matches this input by capture time, "
                     "and this item has none");
  // on_output takes the list, and refused pushes cost nothing.
  std::atomic<int> sum{0};
  run.on_output("scene", [&sum](TensorList tensors) {
    sum += static_cast<int>(value_of(tensors.at(0)) * 10 + value_of(tensors.at(1)));
  });
  push(run, "objects", item(3, 200));
  push(run, "cloud", item(4, 200));
  push(run, "objects", item(9, 300)); // makes the match of 200 final
  for (int k = 0; k < 500 && sum == 0; ++k) {
    std::this_thread::sleep_for(10ms);
  }
  require(sum == 34, "on_output: " + std::to_string(sum));
  run.close();
}

// Copies outlive the Run; a kept result keeps its items' buffers and nothing of the match.
void results_kept() {
  RunOptions opt = options();
  opt.output_memory = OutputMemory::Owned;
  Run owned = scene_of(kPair, {.match_within = 20ms}).build(opt);
  push(owned, "objects", item(1, 100));
  push(owned, "cloud", item(2, 100));
  const Result<TensorList> copy = owned.pull("scene", kSoon);
  owned.close();
  require(value_of(copy["objects"]) == 1 && value_of(copy["cloud"]) == 2, "OutputMemory::Owned");

  Run run = scene_of(kPair, {.match_within = 0ms}).build(options());
  std::vector<Tensor> kept;
  std::string text;
  for (int k = 1; k <= 200 && text.empty(); ++k) {
    const auto value = static_cast<float>(k);
    // Slots of the pool, not the program's own buffers.
    for (const char* branch : {"objects", "cloud"}) {
      if (!run.try_push(branch, {item(value, k)})) {
        text = "full";
      }
    }
    Result<TensorList> result = run.pull("scene", k == 1 ? kSoon : 200ms);
    if (result.ok()) {
      kept.push_back(std::move(result)["cloud"]);
    }
  }
  require(value_of(kept.front()) == 1, "a kept item keeps its bytes");
  run.close();
}

void timeouts() {
  Run run = scene_of(kPair, {.match_within = 20ms}).build(options(8));
  require_contains(timeout_text(run),
                   "timeout waiting for output: \"objects\" has given no item yet",
                   "nothing pushed");
  const double now = static_cast<double>(now_ns()) / 1e6;
  push(run, "objects", item(1, now - 61));
  await_text(run, "\"cloud\" has given no item yet", "one silent branch");
  push(run, "cloud", item(1, now));
  await_text(run, "\"objects\" gave its last item ", "too far apart");
  for (int k = 1; k <= 20; ++k) { // 21 with the first, and a branch keeps 16
    push(run, "cloud", item(1, now + k));
  }
  await_text(run, " ago; 5 items of \"cloud\" found no partner since the build",
             "a silent branch, and what waited for it");
  run.close();

  // Both give items, 61 ms apart (of times to come, so that neither is silent).
  Run apart = scene_of(kPair, {.match_within = 20ms}).build(options(8));
  push(apart, "objects", item(1, now + 60'000));
  push(apart, "cloud", item(1, now + 60'061));
  await_text(apart,
             "every branch gives items, but the last ones of \"cloud\" and \"objects\" are "
             "61 ms apart and match_within is 20 ms",
             "too far apart");
  apart.close();

  Run sensors = scene_of(kPair, {.match_within = 20ms}).build(options(8));
  for (int k = 0; k < 5; ++k) {
    push(sensors, "objects", item(1, 5000 + 100 * k, ClockId::SensorLocal));
  }
  push(sensors, "cloud", item(1, 1000, ClockId::SensorLocal));
  await_text(sensors, "\"cloud\" gave its last item 4.4 s before \"objects\"", "on another clock");
  sensors.close();
}

void ends() {
  Run run = scene_of(kPair, {.match_within = 20ms}).build(options());
  push(run, "objects", item(1, 100));
  push(run, "cloud", item(1, 100));
  run.close_input();
  require_same(next(run, kPair), "1 1", "what is matched is pulled first");
  for (int k = 0; k < 2; ++k) {
    const Result<TensorList> end = run.pull("scene", kSoon);
    require(end.status() == PullStatus::Closed, "then the output is closed");
    require_contains(end.error().message, "\"objects\" was closed", "each pull names a branch");
  }
  run.close();

  // A stop with stores full of items that found no partner, and a pull waiting.
  Run stopped = scene_of(kPair, {.match_within = 0ms}).build(options());
  for (int k = 0; k < 40; ++k) {
    push(stopped, "objects", item(1, k));
  }
  Result<TensorList> cut;
  std::thread waiting([&] { cut = stopped.pull("scene", -1ms); });
  std::this_thread::sleep_for(20ms);
  stopped.stop();
  waiting.join();
  require(cut.status() == PullStatus::Closed, "a stop ends a waiting pull");
  require(cut.error().message.find("was closed") == std::string::npos,
          "no branch ended it: " + cut.error().message);
}

// Two threads push at their own pace; two matches share an Input, which has an Output of its own.
void two_matches() {
  Graph app;
  const auto left = nodes::Input("left", vector_input());
  const auto right = nodes::Input("right", vector_input());
  const auto cloud = nodes::Input("cloud", vector_input());
  OutputOptions every = OutputOptions::EveryFrame(64);
  const auto raw = nodes::Output("raw", every);
  every.match_within = 1ms;
  const auto both = nodes::Output("both", every);
  const auto third = nodes::Output("third", every);
  app.connect(left, both).connect(right, both).connect(right, third).connect(cloud, third);
  app.connect(right, raw);
  Run run = app.build(options(64));
  MeasureScope counted = run.start_measurement();
  constexpr int kItems = 12; // fewer than a branch keeps while another one is behind
  const auto push_all = [&run](const char* input) {
    for (int k = 1; k <= kItems; ++k) {
      push(run, input, item(static_cast<float>(k), 10 * k));
    }
  };
  std::thread a([&] { push_all("left"); });
  std::thread b([&] { push_all("right"); });
  push_all("cloud");
  a.join();
  b.join();
  run.close_input();
  for (const char* output : {"both", "third", "raw"}) {
    for (int k = 1; k <= kItems; ++k) {
      const Result<TensorList> result = run.pull(output, kSoon);
      require(result.ok(), std::string(output) + ": " + result.error().message);
      for (const Tensor& tensor : *result) {
        require(tensor.stamp().frame_id == k, std::string(output) + ": every item, in order");
      }
    }
    require(run.pull(output, kSoon).status() == PullStatus::Closed, "then the end");
  }
  const std::uint64_t ready = counted.stop().counters.outputs_ready;
  require(ready == 3U * kItems, "every result of every Output counts: " + std::to_string(ready));
  const Result<TensorList> none = run.pull("raw", 0ms);
  require_neat_error([&] { (void)none["raw"]; }, error_codes::kRuntimePull, "no value (Closed)");
  require_neat_error([&] { (void)run.pull("raw", 0ms)["raw"]; }, error_codes::kRuntimePull,
                     "no value (Closed)");
  run.close();
}

// The matches go on into the Outputs behind "scene", each with its own options; a branch is named
// by the last Output or Input it passes.
void behind_the_match() {
  Graph lidar;
  lidar.connect(nodes::Input("points", vector_input()), nodes::Output("cloud"));
  const auto scene = nodes::Output("scene", {.match_within = 20ms});
  Graph app;
  app.connect(nodes::Input("objects", vector_input()), scene).connect(lidar, scene);
  app.connect(scene, nodes::Output("newest", OutputOptions::Latest()));
  app.connect(scene, nodes::Output("all"));
  Run run = app.build(options());
  require(run.output_names() == std::vector<std::string>({"all", "newest"}), "the Outputs behind");
  push(run, "points", item(2, 100));
  push(run, "objects", item(1, 100));
  for (const char* output : {"newest", "all"}) {
    const Result<TensorList> result = run.pull(output, kSoon);
    require(value_of(result["cloud"]) == 2 && value_of(result["objects"]) == 1, "each has it");
  }
  run.close();
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_match_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   pairs();
                   reuse();
                   reuse_never_goes_back();
                   queues();
                   one_branch_ahead();
                   surfaces();
                   results_kept();
                   timeouts();
                   ends();
                   two_matches();
                   behind_the_match();
                 }));
