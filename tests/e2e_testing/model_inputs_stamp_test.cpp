// What a Model of several inputs gives back of the Stamp a program pushes (Tensor::with_stamp on
// the frame's first tensor), on the decoder of the Model Browser's RF-DETR Small: two Float32
// inputs, made here. No accuracy is checked. One frame at a time is pushed as a TensorList and its
// result pulled as one; every tensor of a result carries the same stamp. Run once per backend:
//   --backend=dataflow   the stamp comes back as it was pushed: frame_id, stream_name, source_time
//                        (nanoseconds and clock) and flags
//   --backend=gstreamer  frame_id and stream_name come back; a time is on ClockId::SensorLocal and
//                        there are no flags. The nanoseconds are printed, not checked: a Model's
//                        own Input has InputOptions::do_timestamp on, so the source may write its
//                        running time there.
// Then the same Model with RouteOptions::match_within: an Input per input, each pushed alone, and
// every result is, byte for byte, the one Model::build gives for the tensors that belong together.
// GStreamer refuses that build. And without match_within, on both backends: the items of one
// frame_id are a frame, in whatever order they are pushed.
// A missing package fails the test; nothing here skips.
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "support/backend_selection.h"
#include "support/stamp_rows.h"
#include "test_utils.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr std::chrono::milliseconds kTimeout{60000};

std::string decoder_package() {
  const char* path = std::getenv("SIMA_RF_DETR_DECODER_TAR");
  if (!path || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error(
        "RF-DETR Small decoder MPK is missing: '" + std::string(path ? path : "") +
        "'. Set SIMA_RF_DETR_DECODER_TAR to the file that scripts/ci/"
        "prepare_model_browser_fixture.py --id rf_detr_small --variant w8a16_w16a16 --component "
        "decoder --output <dir> prints");
  }
  return path;
}

// One Float32 tensor per input, in the DSP's memory, which the decoder's first stage reads; the
// values are in [0, 1) and the same in every run of one `lcg`.
TensorList frame_of(const std::vector<TensorSpec>& specs, std::uint32_t lcg = 12345U) {
  TensorList frame;
  for (const TensorSpec& spec : specs) {
    std::size_t count = 1;
    for (const std::int64_t dim : spec.shape) {
      count *= static_cast<std::size_t>(dim);
    }
    std::vector<float> values(count);
    for (float& value : values) {
      lcg = lcg * 1664525U + 1013904223U;
      value = static_cast<float>((lcg >> 8) & 0xFFFFU) / 65536.0F;
    }
    frame.push_back(Tensor::from_vector(values, spec.shape, TensorMemory::DSP));
  }
  return frame;
}

void check(const Stamp& pulled, const Stamp& pushed, const std::string& what) {
  std::cout << "[" << sima_test::backend_name() << "] " << what << ": pushed "
            << sima_test::stamp_text(pushed) << "; pulled " << sima_test::stamp_text(pulled)
            << "\n";
  if (sima_test::on_dataflow()) {
    sima_test::require_stamp(pulled, pushed, what);
    return;
  }
  require(pulled.frame_id == pushed.frame_id && pulled.stream_name == pushed.stream_name,
          what + ": the frame_id and the stream_name are not the pushed ones");
  require(!pushed.source_time.valid() || pulled.source_time.clock == ClockId::SensorLocal,
          what + ": a pushed time does not come back on SensorLocal");
  require(pulled.flags == StampFlags::None, what + ": flags on GStreamer");
}

using Bytes = std::vector<std::vector<std::uint8_t>>;

Bytes bytes_of(const TensorList& tensors) {
  Bytes out;
  for (const Tensor& tensor : tensors) {
    out.push_back(tensor.copy_payload_bytes());
  }
  return out;
}

Tensor at(const Tensor& tensor, std::int64_t ms, std::int64_t frame_id, const std::string& stream) {
  Stamp stamp;
  stamp.frame_id = frame_id;
  stamp.stream_name = stream;
  stamp.source_time = {1'000'000'000 + ms * 1'000'000, ClockId::Monotonic};
  return tensor.with_stamp(stamp);
}

// The Model behind an Input per input, connected from the last one when `reversed`.
Graph matched(const Graph& model, bool reversed) {
  std::vector<std::string> names = model.inputs();
  if (reversed) {
    std::reverse(names.begin(), names.end());
  }
  Graph app;
  for (const std::string& name : names) {
    app.connect(nodes::Input(name), model);
  }
  app.connect(model, nodes::Output("results"));
  return app;
}

Model::RouteOptions within_10ms() {
  Model::RouteOptions route;
  route.match_within = std::chrono::milliseconds{10};
  return route;
}

// The result that comes next is `expected`, with the stamp `first` and the time `oldest`.
void check_result(Run& run, const Bytes& expected, const Tensor& first, const Tensor& oldest,
                  const std::string& what) {
  const Result<TensorList> out = run.pull("results", kTimeout);
  require(out.ok(), what + ": " + (out.ok() ? "" : out.error().message));
  require(bytes_of(*out) == expected, what + ": not the bytes that Model::build gives");
  Stamp stamp = first.stamp();
  stamp.source_time = oldest.stamp().source_time;
  sima_test::require_stamp(out->front().stamp(), stamp, what);
}

void check_error(const Result<TensorList>& out, const std::string& text) {
  require(!out.ok(), "a result instead of: " + text);
  require_contains(out.error().message, text, text);
}

void matched_inputs(Model& model) {
  constexpr std::size_t kFrames = 4;
  const std::vector<TensorSpec> specs = model.input_specs();
  std::vector<TensorList> frames;
  std::vector<Bytes> expected; // per frame; then of the frames' first tensors with frame 0's second
  {
    Model::Runner runner = model.build(frame_of(specs));
    const auto run = [&](const TensorList& frame) {
      require(runner.push(frame), "a frame of all inputs");
      const Result<TensorList> out = internal::ModelAccess::run(runner).pull(kTimeout);
      require(out.ok(), "a frame of all inputs: its result");
      expected.push_back(bytes_of(*out));
    };
    for (std::uint32_t f = 0; f < kFrames; ++f) {
      frames.push_back(frame_of(specs, 7U + f));
      run(frames.back());
    }
    for (const TensorList& frame : frames) {
      run({frame[0], frames[0][1]});
    }
    runner.close();
  }
  require(expected[0] != expected[1] && expected[1] != expected[kFrames + 1U],
          "the frames, and their second tensors, change the result");

  for (const bool reversed : {false, true}) {
    // Each input from a thread of its own, the second one captured 4 ms after the first.
    const Graph graph = model.graph(within_10ms());
    const std::vector<std::string> names = graph.inputs();
    Run run = matched(graph, reversed).build(RunOptions{});
    constexpr int kPushed = 40;
    const auto item = [&](std::size_t input, int k) {
      return at(frames[static_cast<std::size_t>(k) % kFrames][input], 33 * k + (input ? 4 : 0),
                100 * static_cast<int>(input + 1U) + k, names[input]);
    };
    // A thread stays within the items that a match keeps of one input.
    std::atomic<int> pulled{0};
    std::atomic<int> refused{0};
    std::vector<std::thread> threads;
    for (const std::size_t input : {0U, 1U}) {
      threads.emplace_back([&, input] {
        for (int k = 0; k < kPushed; ++k) {
          while (k >= pulled + 8) {
            std::this_thread::yield();
          }
          refused += run.push(names[input], TensorList{item(input, k)}) ? 0 : 1;
        }
      });
    }
    std::exception_ptr failed;
    try {
      for (int k = 0; k < kPushed; ++k, ++pulled) {
        check_result(run, expected[static_cast<std::size_t>(k) % kFrames],
                     item(reversed ? 1U : 0U, k), item(0, k),
                     (reversed ? "last input first, item " : "item ") + std::to_string(k));
      }
    } catch (...) {
      failed = std::current_exception();
      pulled = kPushed;
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    if (failed) {
      std::rethrow_exception(failed);
    }
    require(refused == 0, "every push is taken");

    // An item whose partner never comes gives no result; a pull says what it waits for.
    run.push(names[0], TensorList{item(0, kPushed)});
    run.push(names[0], TensorList{item(0, kPushed + 1)});
    run.push(names[1], TensorList{item(1, kPushed + 1)});
    check_result(run, expected[1], item(reversed ? 1U : 0U, kPushed + 1), item(0, kPushed + 1),
                 "behind an item without a partner");
    check_error(run.pull("results", std::chrono::milliseconds{50}), "\"" + names[0] + "\"");
    require_neat_error([&] { run.push(names[0], TensorList{frames[0][0]}); },
                       error_codes::kInputShape,
                       "matches this input by capture time, and this item has none");
    run.close_input();
    check_error(run.pull("results", kTimeout), "\" was closed");
    run.close();
  }

  // The second input's last item again, for every item of the first one.
  Model::RouteOptions route = within_10ms();
  const std::vector<std::string> names = model.graph(route).inputs();
  route.reuse_last = {{names[1], std::chrono::milliseconds::max()}};
  Run run = matched(model.graph(route), true).build(RunOptions{});
  run.push(names[1], TensorList{at(frames[0][1], 0, 5, "kept")});
  for (std::size_t f = 0; f < kFrames; ++f) {
    const Tensor first = at(frames[f][0], 1000 * static_cast<std::int64_t>(f + 1U), 50, "first");
    run.push(names[0], TensorList{first});
    check_result(run, expected[kFrames + f], first, first, "a reused item " + std::to_string(f));
  }
  run.close();

  // The first input goes to an Output as well, where its items come out as pushed. A result has the
  // attributes of the item that gives its frame_id: here not those of the branch connected first.
  const Graph graph = model.graph(route);
  const auto seen = nodes::Input(names[0]);
  Graph app;
  app.connect(nodes::Input(names[1]), graph);
  app.connect(seen, graph).connect(seen, nodes::Output("seen"));
  app.connect(graph, nodes::Output("results"));
  Run both = app.build(RunOptions{});
  const auto push = [&both](const std::string& name, const Tensor& tensor,
                            const std::string& note) {
    Sample sample = make_tensor_sample(name, tensor);
    sample.frame_id = tensor.stamp().frame_id;
    sample.pts_ns = tensor.stamp().source_time.ns;
    sample.attributes = {{"note", note}};
    require(both.push(name, sample), "a push into " + name);
  };
  push(names[1], at(frames[0][1], 0, 5, "kept"), "kept");
  for (std::size_t f = 0; f < kFrames; ++f) {
    const std::string what = "beside an Output, item " + std::to_string(f);
    push(names[0], at(frames[f][0], 1000 * static_cast<std::int64_t>(f + 1U), 50, "first"), what);
    const std::map<std::string, Bytes> outputs{{"seen", bytes_of({frames[f][0]})},
                                               {"results", expected[kFrames + f]}};
    for (const auto& [output, bytes] : outputs) {
      Sample out;
      PullError error;
      require(both.pull(output, static_cast<int>(kTimeout.count()), out, &error) == PullStatus::Ok,
              what + ", " + output + ": " + error.message);
      require(out.attributes == decltype(out.attributes){{"note", what}} && out.frame_id == 50,
              what + ", " + output + ": the frame_id and the attributes of the first input's item");
      require(bytes_of(tensors_from_sample(out)) == bytes, what + ", " + output + ": its bytes");
    }
  }
  both.close();
}

// An Input per input and no match_within: the items of one frame_id run together.
void inputs_of_one_frame_id(Model& model) {
  constexpr std::size_t kFrames = 4;
  const std::vector<TensorSpec> specs = model.input_specs();
  std::vector<TensorList> frames;
  std::vector<Bytes> expected;
  Model::Runner runner = model.build(frame_of(specs));
  for (std::uint32_t f = 0; f < kFrames; ++f) {
    frames.push_back(frame_of(specs, 7U + f));
    require(runner.push(frames.back()), "a frame of all inputs");
    const Result<TensorList> out = internal::ModelAccess::run(runner).pull(kTimeout);
    require(out.ok(), "a frame of all inputs: its result");
    expected.push_back(bytes_of(*out));
  }
  runner.close();
  const Graph graph = model.graph();
  const std::vector<std::string> names = graph.inputs();
  Run run = matched(graph, /*reversed=*/true).build(RunOptions{});
  const auto push = [&](std::size_t input, std::size_t f) {
    const auto id = static_cast<std::int64_t>(50U + f);
    require(
        run.push(names[input], TensorList{at(frames[f][input], input ? 0 : 7, id, names[input])}),
        "a push into " + names[input] + ": " + run.last_error());
  };
  const auto check_frame = [&](std::size_t f) {
    const std::string what = "by frame_id, frame " + std::to_string(f);
    const Result<TensorList> out = run.pull("results", kTimeout);
    require(out.ok(), what + ": " + (out.ok() ? "" : out.error().message));
    require(bytes_of(*out) == expected[f], what + ": not the bytes that Model::build gives");
    const Stamp& stamp = out->front().stamp();
    std::cout << "[" << sima_test::backend_name() << "] " << what << ": "
              << sima_test::stamp_text(stamp) << "\n";
    require(stamp.frame_id == static_cast<std::int64_t>(50U + f), what + ": its frame_id");
    if (sima_test::on_dataflow()) { // the first input's, and the oldest capture time
      sima_test::require_stamp(stamp, at(frames[f][0], 0, stamp.frame_id, names[0]).stamp(), what);
    }
  };
  push(0, 0); // its partner never comes
  for (const std::size_t f : {1U, 2U, 3U}) {
    push(0, f);
  }
  for (const std::size_t f : {3U, 1U, 2U}) { // in the order in which the frames become whole
    push(1, f);
    check_frame(f);
  }
  run.close_input();
  const Result<TensorList> none = run.pull("results", kTimeout);
  require(!none.ok(), "a result of half a frame");
  run.close();
}

} // namespace

RUN_BACKEND_TEST("model_inputs_stamp_test", [] {
  Model model(decoder_package());
  const std::vector<TensorSpec> specs = model.input_specs();
  require(specs.size() == 2U,
          "the decoder has " + std::to_string(specs.size()) + " inputs, expected 2");
  const TensorList frame = frame_of(specs);
  Model::Runner runner = model.build(frame);
  Run& run = internal::ModelAccess::run(runner);
  for (const sima_test::StampRow& row : sima_test::stamp_rows()) {
    TensorList stamped = frame;
    stamped.front() = stamped.front().with_stamp(row.stamp);
    require(runner.push(stamped), row.name + ": the push returned false");
    const Result<TensorList> out = run.pull(kTimeout);
    require(out.ok(), row.name + ": " + (out.ok() ? "" : out.error().message));
    require(out->size() == model.output_specs().size(),
            row.name + ": " + std::to_string(out->size()) + " tensors in the result");
    check(out->front().stamp(), row.stamp, row.name);
    for (const Tensor& tensor : *out) {
      sima_test::require_stamp(tensor.stamp(), out->front().stamp(),
                               row.name + ": the tensors of one result");
    }
  }
  runner.close();
  inputs_of_one_frame_id(model);
  if (sima_test::on_dataflow()) {
    matched_inputs(model);
  } else {
    require_neat_error(
        [&] { (void)matched(model.graph(within_10ms()), false).build(RunOptions{}); },
        error_codes::kPipelineShape,
        "sets match_within, and matching by capture time runs on the Dataflow backend",
        "remove set_backend(RunBackend::GStreamer)");
  }
})
