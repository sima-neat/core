// What CombinePolicy::ByFrame and ByPts do on the Dataflow backend alone: what a push refuses, how
// many frames wait, what is counted and what a pull says; the graphs that are refused; no copy of
// an item that waits; and threads against the end. What both backends do alike is compared by
// unit_combine_test, and the waiting frames with small limits are
// unit_dataflow_combine_frames_test.

#include "dmabuf_identity.h"
#include "nodes/common/Output.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Cast.h"
#include "nodes/sima/SimaArgMax.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"
#include "support/graph_validate.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kSoonMs = 10000;

Sample item(std::int64_t frame, float value = 0, std::int64_t pts = -1) {
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor = Tensor::from_vector(std::vector<float>(4, value), {4}, TensorMemory::CPU);
  sample.frame_id = frame;
  sample.pts_ns = pts;
  return sample;
}

float value_of(const Sample& field) {
  const auto bytes = field.tensor.value().copy_payload_bytes();
  float value = 0;
  std::memcpy(&value, bytes.data(), sizeof value);
  return value;
}

InputOptions tensor_input() {
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  return input;
}

Graph pair(OutputOptions output = {}, CombinePolicy policy = CombinePolicy::ByFrame) {
  Graph app;
  output.combine_policy = policy;
  const auto out = nodes::Output("pair", output);
  app.connect(nodes::Input("left", tensor_input()), out);
  app.connect(nodes::Input("right", tensor_input()), out);
  return app;
}

void push(Run& run, const char* input, const Sample& sample) {
  require(run.push(input, sample), std::string("push into ") + input + ": " + run.last_error());
}

Sample pull(Run& run) {
  Sample bundle;
  PullError error;
  require(run.pull("pair", kSoonMs, bundle, &error) == PullStatus::Ok, "pull: " + error.message);
  return bundle;
}

void require_pull(Run& run, PullStatus status, const std::string& text) {
  Sample bundle;
  PullError error;
  require(run.pull("pair", 20, bundle, &error) == status, "the pull's status: " + error.message);
  require_contains(error.message, text, "the pull says why");
}

void require_push(Run& run, const Sample& sample, const char* code, const char* text) {
  require_neat_error([&] { (void)run.push("left", sample); }, code, text);
}

// A pull says which input is behind; the end, what was left over. A push without a number is
// refused and the Run goes on.
void what_waits() {
  Run run = pair().build();
  MeasureScope scope = run.start_measurement();
  require_pull(run, PullStatus::Timeout, "timeout waiting for output");
  push(run, "left", item(7));
  require_pull(run, PullStatus::Timeout,
               "\"right\" has given no item yet; 1 frame of \"left\" waits");
  push(run, "right", item(6));
  push(run, "left", item(8));
  require_pull(
      run, PullStatus::Timeout,
      "\"right\" has not given frame 7; 2 frames of \"left\" and 1 frame of \"right\" wait");
  require_push(run, item(-1), error_codes::kInputShape,
               "Run::push(\"left\"): JoinBundle: missing frame_id for strict ByFrame combine");
  require_push(run, make_bundle_sample({item(20), item(-1)}), error_codes::kInputShape,
               "JoinBundle: missing frame_id"); // and leaves nothing of the first
  push(run, "left", item(8, 5));                // takes the place of the first
  push(run, "right", item(8));
  require(value_of(pull(run).fields[0]) == 5, "the later item of a frame_id");
  run.close_input();
  require_pull(run, PullStatus::Closed,
               "stream closed: 1 frame of \"left\" and 1 frame of \"right\" found no partner");
  require(!run.push("left", item(-1)) && !run.try_push("left", item(9)),
          "a push after close_input");
  const std::uint64_t dropped = scope.stop().counters.inputs_dropped;
  require(dropped == 3U, "the replaced item and the two left over: " + std::to_string(dropped));

  Run by_time = pair({}, CombinePolicy::ByPts).build();
  require_push(by_time, item(1), error_codes::kInputShape,
               "JoinBundle: missing pts_ns for strict ByPts combine");
  push(by_time, "left", item(1, 0, 100));
  push(by_time, "right", item(2, 0, 50));
  require_pull(by_time, PullStatus::Timeout, "\"right\" has not given pts_ns 100");
}

// 4096 frames wait. The next push fails where the other input is only behind, and nothing is
// lost; where it has passed them, the oldest makes room and is counted.
void the_limit() {
  Run run = pair().build();
  MeasureScope scope = run.start_measurement();
  for (int frame = 0; frame < 4096; ++frame) {
    push(run, "left", item(frame));
  }
  require_push(run, item(4096), error_codes::kInputCapacity,
               "Run::push(\"left\"): 4096 frames wait for \"right\", which has given no item yet, "
               "and a Combine keeps at most 4096 frames and 1 GiB");
  require(!run.try_push("left", item(4096)), "try_push says no");
  push(run, "right", item(100));
  require(pull(run).frame_id == 100, "frame 100");
  push(run, "left", item(4096));
  push(run, "left", item(4097));
  require(scope.stop().counters.inputs_dropped == 1U, "frame 0 made room");
}

// A Combine's matches into processing Nodes: what this backend does not carry, and what to write
// instead.
void refused_nodes() {
  const auto node = [] { return nodes::SimaArgMax({}); };
  const auto left = nodes::Input("left", tensor_input());
  const auto right = nodes::Input("right", tensor_input());
  const auto out = nodes::Output("result");
  const auto refused = [](Graph& app, const std::string& text) {
    (void)sima_test::validated(app, error_codes::kPipelineShape, text);
    require_neat_error([&] { (void)app.build(); }, error_codes::kPipelineShape, text);
  };
  const auto pair_of = [&](OutputOptions options) {
    const auto pair = nodes::Output("pair", options);
    Graph app;
    app.connect(left, pair).connect(right, pair);
    return std::pair{std::move(app), pair};
  };
  const OutputOptions by_frame{.combine_policy = CombinePolicy::ByFrame};
  {
    auto [app, pair] = pair_of({.match_within = std::chrono::milliseconds(5)});
    const auto first = node();
    app.connect(pair, first).connect(first, out);
    refused(app, "Output \"pair\" matches by capture time, and its matches go on into node ");
    refused(app, "end in Output \"pair\", and push what you pull from it into a Graph with that "
                 "Node");
  }
  {
    auto [app, pair] = pair_of(by_frame);
    const auto first = node();
    app.connect(pair, first).connect(first, out).connect(pair, nodes::Output("beside"));
    refused(app, " and into Output \"beside\", and on this backend they go to Outputs, or into "
                 "one line of Nodes");
  }
  {
    auto [app, pair] = pair_of(by_frame);
    const auto first = node();
    const auto second = node();
    app.connect(pair, first).connect(first, out);
    app.connect(pair, second).connect(second, nodes::Output("second"));
    refused(app, ", and on this backend they go to Outputs, or into one line of Nodes");
  }
  {
    auto [app, pair] = pair_of(by_frame);
    const auto outer = nodes::Output("outer", by_frame);
    const auto first = node();
    app.connect(pair, outer).connect(nodes::Input("third", tensor_input()), outer);
    app.connect(outer, first).connect(first, out);
    refused(app, "its matches go on into Output \"outer\" (another match): join all of their "
                 "inputs in one graphs::Combine");
  }
  {
    // A branch that is the results of another Node.
    const auto pair = nodes::Output("pair", by_frame);
    const auto cast = nodes::Cast(CastOptions{});
    const auto first = node();
    Graph app;
    app.connect(left, cast).connect(cast, pair).connect(right, pair);
    app.connect(pair, first).connect(first, out);
    refused(app, "pull these items, and push them into an Input with the frame_id of their frame");
  }
}

void refused_graphs() {
  const auto refused = [](Graph app, const char* code, const char* text,
                          const RunOptions& options = {}) {
    if (options.overflow_policy == RunOptions{}.overflow_policy) {
      (void)sima_test::validated(app, code, text);
    }
    require_neat_error([&] { (void)app.build(options); }, code, text);
  };
  refused(pair({}, CombinePolicy::RoundRobin), error_codes::kPipelineShape,
          "Output \"pair\" is not carried by the Dataflow backend: its CombinePolicy::RoundRobin "
          "forwards the items of its inputs one by one");
  RunOptions newest;
  newest.overflow_policy = OverflowPolicy::KeepLatest;
  refused(pair(), error_codes::kOptionOutOfRange, "OutputOptions::Latest()", newest);
  {
    Graph app;
    const auto left = nodes::Input("left", tensor_input());
    const auto out = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    app.connect(left, out);
    app.connect(nodes::Input("right", tensor_input()), out);
    app.connect(left, nodes::Output("raw"));
    refused(std::move(app), error_codes::kPipelineShape,
            "Input \"left\" feeds something else beside the Combine \"pair\"");
  }
  {
    CameraInputOptions camera;
    camera.camera_name = "cam0";
    Graph app;
    const auto out = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    const auto frames = nodes::Output("frames", OutputOptions::EveryFrame(4));
    app.connect(nodes::CameraInput(camera), frames).connect(frames, out);
    app.connect(nodes::Input("right", tensor_input()), out);
    refused(std::move(app), error_codes::kPipelineShape, "number their frames separately");
  }
  {
    const auto input = nodes::Input("in", tensor_input());
    const auto left = nodes::Output("left");
    const auto out = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    Graph app;
    app.connect(input, left).connect(left, out).connect(input, out);
    refused(std::move(app), error_codes::kInputShape,
            "it declares no shape, and an Input of a match is bound when the graph is built");
  }
  Run run = pair().build();
  require_neat_error([&] { (void)run.alloc("left"); }, error_codes::kInputShape,
                     "the input is one of a Combine");
}

// An item that waits is the pushed one: a bundle's fields are the pushed buffers. Bytes that the
// program may change after its push are copied.
void what_is_copied() {
  constexpr int kFrames = 100;
  Run run = pair(OutputOptions::EveryFrame(kFrames)).build();
  std::vector<const void*> pushed;
  for (int frame = 0; frame < kFrames; ++frame) {
    const Sample left = item(frame);
    pushed.push_back(left.tensor->storage->data);
    push(run, "left", left);
  }
  for (int frame = 0; frame < kFrames; ++frame) {
    push(run, "right", item(frame));
  }
  for (int frame = 0; frame < kFrames; ++frame) {
    const Sample bundle = pull(run);
    require(bundle.frame_id == frame && bundle.fields[0].tensor->storage->data == pushed[frame],
            "frame " + std::to_string(frame) + " is the pushed buffer");
  }
  RunOptions copy;
  copy.advanced.copy_input = true;
  Run copies = pair().build(copy);
  Sample left = item(1, 3);
  push(copies, "left", left);
  std::memset(left.tensor->storage->data, 0, 4 * sizeof(float));
  push(copies, "right", item(1));
  require(value_of(pull(copies).fields[0]) == 3, "copy_input: the bytes at the push");
}

// Device memory that waits: a device input gives the pushed DMA-BUF, a host input its bytes.
void device_memory() {
  for (const InputMemoryPolicy memory :
       {sima_test::legacy_input_policy::Cma, sima_test::legacy_input_policy::SystemMemory}) {
    const bool device = memory == sima_test::legacy_input_policy::Cma;
    const auto image = [](std::int64_t frame, int value) {
      Sample sample;
      sample.kind = SampleKind::Tensor;
      sample.tensor =
          Tensor::from_vector(std::vector<std::uint8_t>(48 * 64, static_cast<std::uint8_t>(value)),
                              {48, 64}, TensorMemory::DSP);
      sample.frame_id = frame;
      return sample;
    };
    InputOptions input = tensor_input();
    input.memory_policy = memory;
    Graph app;
    const auto out = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    app.connect(nodes::Input("left", input), out);
    app.connect(nodes::Input("right", input), out);
    Run run = app.build();
    std::vector<std::uint64_t> pushed(3);
    for (const int frame : {2, 0, 1}) {
      const Sample left = image(frame, 10 + frame);
      pushed[frame] = sima_test::dmabuf_inode(*left.tensor);
      require(pushed[frame] != 0U, "the pushed tensor is device memory");
      push(run, "left", left);
    }
    for (const int frame : {0, 1, 2}) {
      push(run, "right", image(frame, 20 + frame));
      const Sample bundle = pull(run);
      const std::string name =
          (device ? "device" : "host") + std::string(" input, frame ") + std::to_string(frame);
      require(bundle.frame_id == frame, name);
      for (int k = 0; k < 2; ++k) {
        const auto bytes = bundle.fields[k].tensor->copy_payload_bytes();
        require(bytes == std::vector<std::uint8_t>(48 * 64, 10 + 10 * k + frame), name + ": bytes");
      }
      require(!device || sima_test::dmabuf_inode(*bundle.fields[0].tensor) == pushed[frame],
              name + ": the pushed DMA-BUF");
    }
  }
}

// A refused push changes nothing: the frame goes out later, whole and with its attributes.
void a_full_output() {
  Run run = pair(OutputOptions::EveryFrame(1)).build();
  int frame = 0;
  Sample right;
  for (;; ++frame) {
    require(frame < 100, "the Output fills");
    push(run, "left", item(frame, 1));
    right = item(frame, 2);
    right.attributes = {{"frame", std::to_string(frame)}};
    if (!run.try_push("right", right)) {
      std::this_thread::sleep_for(50ms); // what is on its way settles
      if (!run.try_push("right", right)) {
        break;
      }
    }
  }
  for (int i = 0; i < 100; ++i) {
    require(!run.try_push("right", right), "still full");
  }
  for (int i = 0; i <= frame; ++i) {
    if (i == frame) {
      push(run, "right", right);
    }
    const Sample bundle = pull(run);
    require(bundle.frame_id == i && bundle.fields[1].attributes.at("frame") == std::to_string(i),
            "frame " + std::to_string(i));
  }
}

// Frames in any order from a thread per input, a pull beside them, and the end at any moment.
void threads() {
  std::mt19937 rng(3);
  for (int round = 0; round < 30; ++round) {
    Run run = pair(OutputOptions::EveryFrame(2)).build();
    std::atomic<int> pushing{2};
    std::atomic<bool> failed{false};
    std::vector<std::thread> all;
    for (const char* input : {"left", "right"}) {
      all.emplace_back([&, input, step = input[0] == 'l' ? 1 : 3] {
        try {
          for (int frame = 0;; ++frame) { // each four frames, in the input's own order
            Sample sample = item(frame / 4 * 4 + frame * step % 4);
            if (sample.frame_id % 3 == 0) {
              sample.attributes = {{"frame", std::to_string(sample.frame_id)}};
            }
            if (!run.push(input, sample)) {
              break;
            }
          }
        } catch (const std::exception&) { // the end, or the other input is far behind
        }
        --pushing;
      });
    }
    all.emplace_back([&] {
      Sample bundle;
      for (;;) {
        const PullStatus status = run.pull("pair", 100, bundle, nullptr);
        if (status == PullStatus::Ok) {
          for (const Sample& field : bundle.fields) {
            const bool has = field.attributes.count("frame") != 0U;
            if (field.frame_id != bundle.frame_id || has != (field.frame_id % 3 == 0) ||
                (has && field.attributes.at("frame") != std::to_string(field.frame_id))) {
              failed = true;
            }
          }
        } else if (status != PullStatus::Timeout || pushing == 0) {
          break;
        }
      }
    });
    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 20000));
    if (round % 2 == 0) {
      run.stop();
    } else {
      run.close_input();
    }
    for (std::thread& thread : all) {
      thread.join();
    }
    require(!failed, "every field is of its bundle's frame, with its own attributes");
    run.stop();
  }
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_combine_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   const auto row = [](const char* name, void (*test)()) {
                     test();
                     std::cout << "[row] " << name << ": ok" << std::endl;
                   };
                   row("what waits", what_waits);
                   row("the limit", the_limit);
                   row("refused graphs", refused_graphs);
                   row("refused Nodes", refused_nodes);
                   row("what is copied", what_is_copied);
                   row("device memory", device_memory);
                   row("a full output", a_full_output);
                   row("threads", threads);
                 }))
