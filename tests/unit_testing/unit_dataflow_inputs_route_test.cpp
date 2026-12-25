// A model of several inputs on the Dataflow backend, on the public API only: Model::build with
// the model's tensors and its Runner, as the catalogue's applications drive such a model. One
// push is one frame: its tensors, one per input in the model's declared order. A process runs on
// one backend (set_backend): the test runs twice, --backend=gstreamer --reference=<file>
// recording what the comparison rows pull, then --backend=dataflow --reference=<file> running
// every row and comparing. No runtime type is named.
// It needs a compiled model package of a model of several Float32 inputs: --model-package
// <X_mpk.tar.gz>, or SIMA_TEST_INPUTS_MODEL_PACKAGE. Without one the test is skipped (it
// downloads nothing). LightGlue (four inputs, a pre stage of four invocations on the EV74, an MLA
// stage of four input buffers) is the one it was written with; the EV74 runs the Kernels firmware.
// Rows:
//   frames       four frames of other inputs in rotation, 24 pushes, each through Runner::run:
//                every output tensor's dtype, shape and bytes, per frame
//   forms        one frame pushed as a TensorList, as one Sample of its tensors and as a Bundle
//                of one Sample per tensor: one output each, the frame's
//   run          Model::run with the frame's tensors: the frame's output
//   preprocess   Model::preprocess() alone between the Input and the Output: every tensor it
//                publishes, its place in the pulled message included; alone with --row=preprocess
//                it needs no MLA, and with --target=CPU (behind an Input in system memory) no
//                device at all
//   refused      what the Model refuses at a push, with its text: a tensor too few, one too many,
//                a tensor of another shape, the frame's tensors in another order (where two
//                inputs differ in shape); the Run takes the next frame after each. And a
//                frame whose first tensor is in CPU memory, into a Runner of its own:
//                refused with the words of GStreamer's guard of a device-visible route
//   threads      two threads push frames of two inputs sets through one Runner while a third
//                pulls: every output is one of the two frames' outputs and each comes as often
//                as it was pushed (a frame's tensors are never mixed with another's)
//   free         RunOptions{queue_depth 4, Block}: a pusher and a puller, 200 frames: every
//                output in order, each its frame's
//   keep_latest  RunOptions{queue_depth 1, KeepLatest}: try_push as fast as the calls return,
//                400 frames: every pulled output is a whole frame's
//   memory       frames whose first tensor, then whose every tensor, is in the MLA's memory
//                where the others are in the EV74's (the route's first stage reads the one or
//                both: a tensor it reads is taken by its descriptor, another is copied): each
//                frame's output
//   try_push     RunOptions{queue_depth 1, Block}: try_push as fast as the calls return, 400
//                frames: a refused frame leaves nothing behind (as many outputs as accepted
//                pushes, each the accepted frame's, in order)
//   two_runners  two Runners of the Model alive at once, frames in turn: each output its frame's
// On either backend:
//   mats         a frame pushed and run as a cv::Mat per input, a region of a larger Mat among
//                them, whose Input is in device memory: the frame's output, and a Mat too few is
//                refused. By a Runner built from the tensors, which makes tensors of the Mats
//                itself, and by one built from a Sample, whose Run takes the Mats
// And on either backend (what a dropping policy leaves is compared by its relations, not by its
// counts, which follow the timing):
//   drop_incoming  RunOptions{queue_depth 1, DropIncoming}: 1,200 frames, each stamped with its
//                number, try_push every 2 ms (several times faster than the model): every output
//                is the frame's that it names (Sample::frame_id), in order; as many outputs as
//                pushes that returned true; the Run's counters and input statistics are printed,
//                and on Dataflow the refused pushes are its inputs_dropped and its statistics'
//                dropped_frames (none a push_failure; a frame of several tensors once), the
//                pushes that returned true its push_count and the outputs its pull_count, as
//                they are for a model of one input (unit_dataflow_model_route_test, policies)
//   keep_latest_frames  RunOptions{queue_depth 1, KeepLatest}: the same frames pushed with
//                push, with try_push, and 20,000 with try_push as fast as the calls return, at
//                queue_depth 1 and at 4: every push and every try_push returns true (KeepLatest
//                refuses no frame while the Run is open: it drops an older one);
//                every output is the frame's that it names, in order (a frame the queue dropped
//                is dropped whole); on Dataflow the accepted frames without an output are the
//                input statistics' dropped_frames and the Run's inputs_dropped once the Run is at
//                rest (a frame the first stage's pairing drops counts as one an eviction drops);
//                push_count and pull_count are the pushes that returned true and the outputs
//   frame_ids    the id an output names for what the push proposed, under Block, KeepLatest and
//                DropIncoming: a proposed frame_id comes back as it was pushed (repeated and
//                falling ones too), and a frame pushed without one takes the next of the
//                process's input frame ids
//   attributes   (Dataflow) Sample::attributes under the three policies: each output has its own
//                frame's and the frame_id that frame proposed, and none for a frame without
//   stamps       what the first tensor's Stamp proposes, on the result: the frame_id, the
//                stream_name and the time's nanoseconds on both backends; on Dataflow the time's
//                clock and the flags too, by push, try_push, run and a record of the tensors. A
//                pushed Sample's pts_ns is a time of the source's own (ClockId::SensorLocal)

#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/NeatError.h"
#include "pipeline/Run.h"
#include "cli_utils.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"
#include "support/stamp_rows.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kSets = 4;
constexpr int kTimeoutMs = 20000;

// The inputs of frame `set`: one Float32 tensor per input spec, in EV74 memory (as the catalogue's
// scripts make them) unless `memory` says another, values in [-1, 1) that differ per input and
// per set.
TensorList frame_of(const std::vector<TensorSpec>& specs, int set,
                    TensorMemory memory = TensorMemory::DSP) {
  TensorList frame;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    std::size_t count = 1;
    for (const std::int64_t dim : specs[i].shape) {
      count *= static_cast<std::size_t>(dim);
    }
    std::vector<float> values(count);
    std::uint32_t lcg =
        12345U + static_cast<std::uint32_t>(i) * 7919U + static_cast<std::uint32_t>(set) * 104729U;
    for (float& value : values) {
      lcg = lcg * 1664525U + 1013904223U;
      value = static_cast<float>((lcg >> 8) & 0xFFFFU) / 32768.0F - 1.0F;
    }
    frame.push_back(Tensor::from_vector(values, specs[i].shape, memory));
  }
  return frame;
}

// What a pull returned, as one text: every tensor's dtype, shape and bytes.
void describe(const Sample& sample, std::string& out) {
  const auto add = [&out](const Tensor& tensor) {
    out += "{" + sima_test::text(tensor.dtype) + " " + sima_test::text(tensor.shape) + " " +
           sima_test::bytes_digest(tensor.copy_dense_bytes_tight()) + "}";
  };
  if (sample.kind == SampleKind::Bundle) {
    for (const Sample& field : sample.fields) {
      describe(field, out);
    }
    return;
  }
  if (sample.tensor) {
    add(*sample.tensor);
  }
  for (const Tensor& tensor : sample.tensors) {
    add(tensor);
  }
}
std::string digest(const Sample& sample) {
  std::string out;
  describe(sample, out);
  require(!out.empty(), "a pull returned no tensor");
  return out;
}
std::string digest(const TensorList& tensors) {
  Sample sample;
  sample.kind = SampleKind::TensorSet;
  sample.tensors = tensors;
  return digest(sample);
}

struct Fixture {
  std::string archive;
  std::vector<TensorSpec> specs;
  std::vector<TensorList> frames;   // kSets
  std::vector<std::string> outputs; // per set: the digest of its output, from row `frames`
};

Model model_of(const Fixture& fx) {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  return Model(fx.archive, options);
}

Sample pulled(Model::Runner& runner) {
  Sample out = runner.pull(kTimeoutMs);
  require(!out.empty(), "a pull returned nothing within " + std::to_string(kTimeoutMs) + " ms");
  return out;
}

void frames(Fixture& fx, sima_test::Reference& ref) {
  Model model = model_of(fx);
  Model::Runner runner = model.build(fx.frames[0]);
  fx.outputs.assign(kSets, std::string());
  for (int i = 0; i < 24; ++i) {
    const int set = i % kSets;
    const std::string got =
        digest(runner.run(fx.frames[static_cast<std::size_t>(set)], kTimeoutMs));
    if (fx.outputs[static_cast<std::size_t>(set)].empty()) {
      fx.outputs[static_cast<std::size_t>(set)] = got;
      ref.equal("frames.set" + std::to_string(set), got);
    }
    require(got == fx.outputs[static_cast<std::size_t>(set)],
            "frame " + std::to_string(i) + " is not its inputs' output");
  }
  for (int a = 0; a < kSets; ++a) {
    for (int b = a + 1; b < kSets; ++b) {
      require(fx.outputs[static_cast<std::size_t>(a)] != fx.outputs[static_cast<std::size_t>(b)],
              "two frames of other inputs give one output: the rows below tell nothing apart");
    }
  }
  runner.close();
}

// The first stage of a model of several inputs, whose kernels write a buffer each.
void preprocess(const Fixture& fx, const std::string& target, sima_test::Reference& ref) {
  const bool system_memory = target == "CPU";
  Model model = model_of(fx);
  GraphOptions options;
  options.processcvu_requested_run_target = target;
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  in.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                     "storage=(string)tensorbuffer";
  if (system_memory) {
    in.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  }
  Graph g(options);
  g.add(nodes::Input("in", in));
  g.add(model.preprocess());
  g.add(nodes::Output("out"));
  const TensorMemory memory = system_memory ? TensorMemory::CPU : TensorMemory::DSP;
  Run run = g.build(frame_of(fx.specs, 0, memory));
  std::vector<Sample> kept;
  std::vector<std::string> pulled;
  for (int set = 0; set < kSets; ++set) {
    const std::string at = "preprocess." + std::to_string(set);
    require(run.push("in", frame_of(fx.specs, set, memory)), at + ": push");
    PullError error;
    Sample& out = kept.emplace_back();
    require(run.pull("out", kTimeoutMs, out, &error) == PullStatus::Ok, at + ": " + error.message);
    std::string got = pulled.emplace_back(digest(out)) + out.stream_label + " " + out.caps_string;
    for (const Tensor& tensor : tensors_from_sample(out, true)) {
      got += " " + tensor.route.name + "@" + std::to_string(tensor.byte_offset);
    }
    std::cout << "[preprocess] " << got << "\n";
    ref.equal(at, got);
  }
  for (std::size_t set = 0; set < kept.size(); ++set) {
    require(digest(kept[set]) == pulled[set], "a later frame wrote into a kept output");
  }
  run.close();
}

// The text of what `call` throws, without the lines that follow its first (a hint names the
// backend); "" when it does not throw.
std::string thrown(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& error) {
    const std::string text = error.what();
    return text.substr(0, text.find('\n'));
  }
  return {};
}

void forms(const Fixture& fx) {
  Model model = model_of(fx);
  Model::Runner runner = model.build(fx.frames[0]);
  const auto check = [&](int set, const char* form) {
    require(digest(pulled(runner)) == fx.outputs[static_cast<std::size_t>(set)],
            std::string("a frame pushed as ") + form + " is not its inputs' output");
  };
  require(runner.push(fx.frames[1]), "push(TensorList)");
  check(1, "a TensorList");
  Sample set;
  set.kind = SampleKind::TensorSet;
  set.tensors = fx.frames[2];
  require(runner.push(set), "push(Sample of the tensors)");
  check(2, "one Sample of its tensors");
  Sample bundle;
  for (const Tensor& tensor : fx.frames[3]) {
    Sample field;
    field.kind = SampleKind::Tensor;
    field.tensor = tensor;
    bundle.push_back(std::move(field));
  }
  require(runner.push(bundle), "push(Bundle of a Sample per tensor)");
  check(3, "a Bundle of one Sample per tensor");
  runner.close();
}

void mats(const Fixture& fx) {
  Model model = model_of(fx);
  const std::vector<InputOptions> inputs = model.input_appsrc_options_list(true);
  std::vector<cv::Mat> images;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const InputOptions& in = inputs[i];
    const std::vector<std::uint8_t> bytes = fx.frames[1][i].copy_dense_bytes_tight();
    if (in.depth > CV_CN_MAX ||
        static_cast<std::size_t>(in.width) * in.height * in.depth * sizeof(float) != bytes.size()) {
      std::cout << "[mats] no cv::Mat holds input " << i << "\n";
      return;
    }
    images.emplace_back(in.height, in.width, CV_32FC(in.depth));
    std::memcpy(images.back().data, bytes.data(), bytes.size());
  }
  std::vector<cv::Mat> region = images;
  cv::Mat larger(images[0].rows + 2, images[0].cols + 2, images[0].type());
  region[0] = larger(cv::Rect(1, 1, images[0].cols, images[0].rows));
  images[0].copyTo(region[0]);
  std::vector<cv::Mat> fewer(images.begin(), images.end() - 1);
  const auto check = [&](Model::Runner runner, const std::string& built) {
    require(runner.push(images), built + "push(a cv::Mat per input)");
    require(digest(pulled(runner)) == fx.outputs[1],
            built + "a cv::Mat per input is another frame");
    require(runner.push(region), built + "push(a region of a larger cv::Mat)");
    require(digest(pulled(runner)) == fx.outputs[1], built + "a region is another frame");
    require(digest(runner.run(images, kTimeoutMs)) == fx.outputs[1],
            built + "run(a cv::Mat per input) gives another frame's output");
    const std::string text = thrown([&] { (void)runner.push(fewer); });
    require_contains(text, "expected exactly " + std::to_string(images.size()),
                     built + "a Mat too few");
    require_contains(text, "got " + std::to_string(fewer.size()), built + "a Mat too few");
    runner.close();
  };
  // A Runner built from the tensors holds every cv::Mat to the first input's bounds, on both
  // backends; one built from a Sample holds each to its own input's.
  const InputOptions& first = inputs.front();
  const auto larger_input = std::find_if(inputs.begin(), inputs.end(), [&](const auto& in) {
    return in.width > first.max_width || in.height > first.max_height || in.depth > first.max_depth;
  });
  if (larger_input == inputs.end()) {
    check(model.build(fx.frames[0]), "built from the tensors: ");
  } else {
    std::cout << "[mats] a Runner built from the tensors takes no cv::Mat for input "
              << larger_input - inputs.begin() << ", which is larger than input 0\n";
  }
  check(model.build(sample_from_tensors(fx.frames[0])), "built from a Sample: ");
}

void run_once(const Fixture& fx) {
  Model model = model_of(fx);
  for (const int set : {2, 0, 2}) {
    require(digest(model.run(fx.frames[static_cast<std::size_t>(set)], kTimeoutMs)) ==
                fx.outputs[static_cast<std::size_t>(set)],
            "Model::run's output is not its inputs'");
  }
}

void refused(const Fixture& fx, sima_test::Reference& ref) {
  Model model = model_of(fx);
  Model::Runner runner = model.build(fx.frames[0]);
  const auto still_runs = [&](const char* after) {
    require(digest(runner.run(fx.frames[1], kTimeoutMs)) == fx.outputs[1],
            std::string("the Run does not take a frame after ") + after);
  };
  {
    TensorList fewer(fx.frames[0].begin(), fx.frames[0].end() - 1);
    const std::string text = thrown([&] { (void)runner.push(fewer); });
    require(!text.empty(), "a frame of one tensor too few is pushed");
    ref.equal("refused.fewer", text);
    still_runs("a frame of one tensor too few");
  }
  {
    TensorList more = fx.frames[0];
    more.push_back(fx.frames[0].front());
    const std::string text = thrown([&] { (void)runner.push(more); });
    require(!text.empty(), "a frame of one tensor too many is pushed");
    ref.equal("refused.more", text);
    still_runs("a frame of one tensor too many");
  }
  {
    // The first input with one element fewer along its last axis.
    TensorSpec shorter = fx.specs[0];
    shorter.shape.back() -= 1;
    TensorList wrong = fx.frames[0];
    wrong[0] = frame_of({shorter}, 0).front();
    const std::string text = thrown([&] { (void)runner.push(wrong); });
    require(!text.empty(), "a frame whose first tensor has another shape is pushed");
    ref.equal("refused.shape", text);
    still_runs("a tensor of another shape");
  }
  for (std::size_t i = 1; i < fx.specs.size(); ++i) {
    if (fx.specs[i].shape == fx.specs[0].shape) {
      continue;
    }
    TensorList swapped = fx.frames[0];
    std::swap(swapped[0], swapped[i]);
    const std::string text = thrown([&] { (void)runner.push(swapped); });
    require(!text.empty(), "a frame with two tensors of other shapes exchanged is pushed");
    ref.equal("refused.order", text);
    still_runs("two tensors exchanged");
    break;
  }
  runner.close();
  {
    // Frame 0 with its first tensor in CPU memory, the same values, into a Runner of its own:
    // GStreamer's guard of a device-visible route refuses it (without the process's switch for
    // the copy), and Dataflow refuses it with the guard's words. On GStreamer the refusal comes
    // from the push; whichever call says it, the words are the guard's.
    Model::Runner guarded = model.build(fx.frames[0]);
    TensorList cpu = fx.frames[0];
    cpu[0] = frame_of({fx.specs[0]}, 0, TensorMemory::CPU).front();
    std::string text = thrown([&] { (void)guarded.push(cpu); });
    if (text.empty()) {
      text = thrown([&] { (void)pulled(guarded); });
    }
    require(text.find("CPU-backed Tensor pushed into a device-visible DSP/DMS route") !=
                std::string::npos,
            "a frame whose first tensor is in CPU memory is not refused with the guard's words: " +
                text);
    guarded.close();
  }
}

void threads(const Fixture& fx) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 4;
  options.overflow_policy = OverflowPolicy::Block;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  constexpr int kEach = 150;
  std::atomic<int> failed{0};
  const auto pusher = [&](int set) {
    for (int i = 0; i < kEach; ++i) {
      if (!runner.push(fx.frames[static_cast<std::size_t>(set)])) {
        failed.fetch_add(1);
        return;
      }
    }
  };
  std::thread first(pusher, 1), second(pusher, 3);
  std::map<std::string, int> seen;
  for (int i = 0; i < 2 * kEach; ++i) {
    ++seen[digest(pulled(runner))];
  }
  first.join();
  second.join();
  require(failed.load() == 0, "a push from one of two threads returned false");
  require(seen.size() == 2U && seen[fx.outputs[1]] == kEach && seen[fx.outputs[3]] == kEach,
          "two threads' frames: " + std::to_string(seen.size()) + " distinct outputs, " +
              std::to_string(seen[fx.outputs[1]]) + " and " + std::to_string(seen[fx.outputs[3]]) +
              " of the two frames' (a frame's tensors mixed with another's)");
  runner.close();
}

void memory(const Fixture& fx) {
  Model model = model_of(fx);
  Model::Runner runner = model.build(fx.frames[0]);
  for (int round = 0; round < 3; ++round) {
    for (int set = 0; set < kSets; ++set) {
      // The same values as frame `set`: its first tensor from the MLA's heap, then every one.
      TensorList first = fx.frames[static_cast<std::size_t>(set)];
      first[0] = frame_of({fx.specs[0]}, set, TensorMemory::MLA).front();
      require(digest(runner.run(first, kTimeoutMs)) == fx.outputs[static_cast<std::size_t>(set)],
              "a frame whose first tensor is in the MLA's memory is not its inputs' output");
      const TensorList every = frame_of(fx.specs, set, TensorMemory::MLA);
      require(digest(runner.run(every, kTimeoutMs)) == fx.outputs[static_cast<std::size_t>(set)],
              "a frame whose tensors are in the MLA's memory is not its inputs' output");
      require(digest(runner.run(fx.frames[static_cast<std::size_t>(set)], kTimeoutMs)) ==
                  fx.outputs[static_cast<std::size_t>(set)],
              "a frame in the EV74's memory after them is not its inputs' output");
    }
  }
  runner.close();
}

void try_push(const Fixture& fx) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = OverflowPolicy::Block;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  constexpr int kFrames = 400;
  std::atomic<bool> done{false};
  std::mutex mu;
  std::vector<int> accepted; // the sets of the frames whose try_push returned true, in order
  std::thread pusher([&] {
    for (int i = 0; i < kFrames; ++i) {
      const int set = i % kSets;
      if (runner.try_push(fx.frames[static_cast<std::size_t>(set)])) {
        std::lock_guard<std::mutex> lock(mu);
        accepted.push_back(set);
      }
    }
    done.store(true);
  });
  std::vector<std::string> got;
  while (true) {
    const Sample out = runner.pull(done.load() ? 500 : 2000);
    if (out.empty()) {
      if (done.load()) {
        break;
      }
      continue;
    }
    got.push_back(digest(out));
  }
  pusher.join();
  std::cout << "[try_push] " << kFrames << " try_push calls, " << accepted.size()
            << " returned true, " << got.size() << " outputs pulled\n";
  require(!accepted.empty() && got.size() == accepted.size(),
          std::to_string(got.size()) + " outputs for " + std::to_string(accepted.size()) +
              " accepted pushes");
  int wrong = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    wrong += got[i] == fx.outputs[static_cast<std::size_t>(accepted[i])] ? 0 : 1;
  }
  require(wrong == 0, std::to_string(wrong) + " of " + std::to_string(got.size()) +
                          " outputs are not their accepted frame's, in order");
  runner.close();
}

// The frame a pulled output names (Sample::frame_id, which either backend fills with the pushed
// frame_id); -1 when it names none.
std::int64_t frame_of_output(const Sample& sample) {
  if (sample.frame_id >= 0) {
    return sample.frame_id;
  }
  if (sample.kind == SampleKind::Bundle && !sample.fields.empty()) {
    return frame_of_output(sample.fields.front());
  }
  return -1;
}

// A Run whose policy drops (RunOptions::queue_depth `depth`), fed several times faster than the
// model runs: `frames` frames, a pause of `pause_ms` after each (0: as fast as the calls
// return), pushed with try_push (`tries`) or with push. Frame i is set i % kSets with its number in
// its tensors' stamps, and neighbouring frames differ in every input: an output made of two frames'
// tensors is no set's. An output names its frame (Sample::frame_id) and is checked against that
// frame's set, in order; one that named none would be checked against the sets. Every output must
// name its frame, on either backend. `strict`: the counters' relations are required (Dataflow);
// otherwise they are printed. The relations, read when the Run is at rest (every output pulled):
//   DropIncoming  as many outputs as pushes that returned true; the refused pushes are the
//                 dropped frames
//   KeepLatest    every push returned true (on either backend: the policy drops an older
//                 frame, never the one pushed); the accepted frames without an output are
//                 the dropped frames
// and under both the dropped frames are the input statistics' dropped_frames and the Run's
// inputs_dropped alike (MeasureReport::input, MeasureReport::counters), with no push failure.
void dropping(const Fixture& fx, OverflowPolicy policy, const char* name, bool strict, bool tries,
              int frames, int pause_ms, int depth = 1) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = depth;
  options.overflow_policy = policy;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  Run& run = internal::ModelAccess::run(runner);
  MeasureScope scope = run.start_measurement(MeasureOptions{});
  const bool incoming = policy == OverflowPolicy::DropIncoming;
  std::atomic<bool> done{false};
  std::atomic<int> accepted{0};
  std::thread pusher([&] {
    for (int i = 0; i < frames; ++i) {
      TensorList frame;
      for (const Tensor& tensor : fx.frames[static_cast<std::size_t>(i % kSets)]) {
        Stamp stamp;
        stamp.frame_id = i;
        frame.push_back(tensor.with_stamp(stamp));
      }
      accepted.fetch_add((tries ? runner.try_push(frame) : runner.push(frame)) ? 1 : 0);
      if (pause_ms != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
      }
    }
    done.store(true);
  });
  int pulls = 0, named = 0, wrong = 0, disordered = 0;
  std::int64_t last = -1;
  while (true) {
    const Sample out = runner.pull(done.load() ? 500 : 2000);
    if (out.empty()) {
      if (done.load()) {
        break;
      }
      continue;
    }
    ++pulls;
    const auto got = digest(out);
    if (const std::int64_t id = frame_of_output(out); id >= 0 && id < frames) {
      ++named;
      disordered += id <= last ? 1 : 0;
      last = id;
      wrong += got == fx.outputs[static_cast<std::size_t>(id % kSets)] ? 0 : 1;
    } else {
      // An output that names no frame: one frame's output is one of the sets'.
      wrong += std::find(fx.outputs.begin(), fx.outputs.end(), got) != fx.outputs.end() ? 0 : 1;
    }
  }
  pusher.join();
  const MeasureReport report = scope.stop();
  const int trues = accepted.load();
  std::cout << "[" << name << "] queue_depth " << depth << ", " << frames
            << (tries ? " try_push" : " push") << " calls, a pause of " << pause_ms
            << " ms after each: " << trues << " returned true, " << pulls << " outputs checked ("
            << named << " name their frame and are checked against it, " << (pulls - named)
            << " against the sets; " << wrong << " wrong, " << disordered << " out of order), "
            << (frames - trues) << " frames refused, " << (trues - pulls)
            << " accepted frames without an output; counters: inputs_pushed "
            << report.counters.inputs_pushed << " inputs_dropped " << report.counters.inputs_dropped
            << " outputs_dropped " << report.counters.outputs_dropped << " outputs_pulled "
            << report.counters.outputs_pulled << "; input: push_count " << report.input.push_count
            << " push_failures " << report.input.push_failures << " dropped_frames "
            << report.input.dropped_frames << " pull_count " << report.input.pull_count << "\n";
  require(pulls > 0 && wrong == 0 && disordered == 0,
          std::to_string(wrong) + " of " + std::to_string(pulls) +
              " outputs are not their own frame's, " + std::to_string(disordered) +
              " are out of order");
  require(named == pulls, std::to_string(pulls - named) + " outputs do not name their frame");
  if (incoming) {
    require(pulls == trues, std::to_string(pulls) + " outputs for " + std::to_string(trues) +
                                " accepted pushes under DropIncoming");
  } else {
    require(trues == frames, std::to_string(frames - trues) + " of " + std::to_string(frames) +
                                 " pushes returned false under KeepLatest, which refuses none");
    require(pulls <= trues, "more outputs than accepted pushes");
  }
  if (strict) {
    require(report.input.push_count == static_cast<std::uint64_t>(trues) &&
                report.input.pull_count == static_cast<std::uint64_t>(pulls),
            "the input statistics count " + std::to_string(report.input.push_count) +
                " pushes and " + std::to_string(report.input.pull_count) + " pulls where " +
                std::to_string(trues) + " pushes returned true and " + std::to_string(pulls) +
                " outputs were pulled");
    // The frames the policy dropped, each once: the Run's counter and its input statistics say
    // the same number, and none is a push failure.
    const int want = incoming ? frames - trues : trues - pulls;
    require(report.input.dropped_frames == static_cast<std::uint64_t>(want) &&
                report.counters.inputs_dropped == report.input.dropped_frames &&
                report.input.push_failures == 0U,
            "the Run counts " + std::to_string(report.counters.inputs_dropped) +
                " dropped inputs, its input statistics " +
                std::to_string(report.input.dropped_frames) + " dropped frames and " +
                std::to_string(report.input.push_failures) + " push failures where " +
                std::to_string(want) + " frames were dropped");
  }
  runner.close();
}

// The id an output names for what its push proposed: `ids` in turn, one lockstep frame each (-1:
// the push proposes none), the proposal on the frame's first tensor. A proposed id comes back as
// it was pushed, whatever the ids before it were; a frame pushed without one takes the next of
// the process's input frame ids, which the proposed ones do not advance. On either backend.
void frame_ids(const Fixture& fx, OverflowPolicy policy, const char* name) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  const std::int64_t ids[] = {-1, -1, 7, 7, 3, 100, -1, 2, -1};
  std::int64_t own = -1; // the last id the process gave
  std::string seen;
  for (std::size_t i = 0; i < std::size(ids); ++i) {
    TensorList frame = fx.frames[i % kSets];
    if (ids[i] >= 0) {
      Stamp stamp;
      stamp.frame_id = ids[i];
      frame.front() = frame.front().with_stamp(stamp);
    }
    require(runner.push(frame), "frame_ids: a push returned false");
    const Sample out = pulled(runner);
    seen += (i == 0 ? "" : " ") + std::to_string(out.frame_id);
    if (ids[i] >= 0) {
      require(out.frame_id == ids[i], std::string(name) + ": frame " + std::to_string(i) +
                                          " proposed " + std::to_string(ids[i]) + " and names " +
                                          std::to_string(out.frame_id));
    } else {
      require(out.frame_id >= 0 && (own < 0 || out.frame_id == own + 1),
              std::string(name) + ": frame " + std::to_string(i) + " proposed none and names " +
                  std::to_string(out.frame_id) + " after " + std::to_string(own));
      own = out.frame_id;
    }
    require(digest(out) == fx.outputs[i % kSets], "frame_ids: an output is not its frame's");
  }
  std::cout << "[frame_ids] " << name << ": proposed -1 -1 7 7 3 100 -1 2 -1, named " << seen
            << "\n";
  runner.close();
}

void attributes(const Fixture& fx, OverflowPolicy policy) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  const std::int64_t ids[] = {-1, 7, 7, 3, 0, -1, 100, 2};
  std::int64_t first = -1; // the first frame's input_seq: the build may push a seed
  for (std::size_t i = 0; i < std::size(ids); ++i) {
    Sample frame;
    frame.kind = SampleKind::TensorSet;
    frame.tensors = fx.frames[i % kSets];
    frame.frame_id = ids[i];
    if (i % 3 != 2) {
      frame.attributes = {{"frame", std::to_string(i)}};
    }
    require(runner.push(frame), "attributes: a push returned false");
    const Sample out = pulled(runner);
    require(out.attributes == frame.attributes,
            "attributes: output " + std::to_string(i) + " has not its frame's");
    require(ids[i] >= 0 ? out.frame_id == ids[i] : out.frame_id >= 0,
            "attributes: frame " + std::to_string(i) + " names " + std::to_string(out.frame_id));
    // With attributes or without: the frames of a Run of one input are counted by their pushes.
    first = i == 0 ? out.input_seq : first;
    require(out.input_seq == first + static_cast<std::int64_t>(i) &&
                out.orig_input_seq == out.input_seq,
            "attributes: frame " + std::to_string(i) + " has orig_input_seq " +
                std::to_string(out.orig_input_seq) + ", input_seq " +
                std::to_string(out.input_seq));
  }
  runner.close();
}

void stamps(const Fixture& fx, sima_test::Reference& ref) {
  Model model = model_of(fx);
  Model::Runner runner = model.build(fx.frames[0]);
  Run& run = internal::ModelAccess::run(runner);
  const auto pulled_stamp = [&run](const std::string& what) {
    const Result<TensorList> out = run.pull(std::chrono::milliseconds(kTimeoutMs));
    require(out.ok() && !out->empty(),
            what + ": " + (out.ok() ? "no tensor" : out.error().message));
    for (const Tensor& tensor : *out) {
      sima_test::require_stamp(tensor.stamp(), out->front().stamp(),
                               what + ": one item, one stamp");
    }
    return out->front().stamp();
  };
  for (const sima_test::StampRow& row : sima_test::stamp_rows()) {
    TensorList frame = fx.frames[1];
    frame.front() = frame.front().with_stamp(row.stamp);
    require(runner.push(frame), "stamps: push");
    const Stamp pushed = pulled_stamp("push " + row.name);
    ref.equal("stamps." + row.name + ".frame_id", pushed.frame_id);
    ref.equal("stamps." + row.name + ".stream_name", pushed.stream_name);
    ref.note("stamps." + row.name + ".clock", static_cast<int>(pushed.source_time.clock));
    if (row.stamp.source_time.valid()) {
      ref.equal("stamps." + row.name + ".ns", pushed.source_time.ns);
    }
    if (!sima_test::on_dataflow()) {
      continue; // GStreamer's buffers name no clock and carry no flags
    }
    sima_test::require_stamp(pushed, row.stamp, "push " + row.name);
    require(runner.try_push(frame), "stamps: try_push");
    sima_test::require_stamp(pulled_stamp("try_push"), row.stamp, "try_push " + row.name);
    sima_test::require_stamp(runner.run(frame, kTimeoutMs).front().stamp(), row.stamp,
                             "run " + row.name);
    const Tensor record = Tensor::record(fx.frames[1]);
    require(run.push({record.with_stamp(row.stamp)}), "stamps: a record");
    sima_test::require_stamp(pulled_stamp("record"), row.stamp, "a record, " + row.name);
  }
  if (sima_test::on_dataflow()) {
    Sample sample;
    sample.kind = SampleKind::TensorSet;
    sample.tensors = fx.frames[1];
    sample.pts_ns = 77;
    require(runner.push(sample), "stamps: a Sample");
    const TimePoint time = pulled_stamp("Sample").source_time;
    require(time == TimePoint{77, ClockId::SensorLocal},
            "a pushed Sample's pts_ns is on SensorLocal: clock " +
                std::to_string(static_cast<int>(time.clock)));
  }
  runner.close();
}

void free_running(const Fixture& fx) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 4;
  options.overflow_policy = OverflowPolicy::Block;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  constexpr int kFrames = 200;
  std::atomic<bool> push_failed{false};
  std::thread pusher([&] {
    for (int i = 0; i < kFrames; ++i) {
      if (!runner.push(fx.frames[static_cast<std::size_t>(i % kSets)])) {
        push_failed.store(true);
        return;
      }
    }
  });
  int wrong = 0;
  for (int i = 0; i < kFrames; ++i) {
    wrong += digest(pulled(runner)) == fx.outputs[static_cast<std::size_t>(i % kSets)] ? 0 : 1;
  }
  pusher.join();
  require(!push_failed.load(), "a blocking push returned false");
  require(wrong == 0, std::to_string(wrong) + " of " + std::to_string(kFrames) +
                          " free-running outputs are not their frame's, in order");
  runner.close();
}

void keep_latest(const Fixture& fx) {
  Model model = model_of(fx);
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = OverflowPolicy::KeepLatest;
  Model::Runner runner = model.build(fx.frames[0], Model::RouteOptions{}, options);
  constexpr int kFrames = 400;
  std::atomic<bool> done{false};
  std::atomic<int> accepted{0};
  std::thread pusher([&] {
    for (int i = 0; i < kFrames; ++i) {
      accepted.fetch_add(runner.try_push(fx.frames[static_cast<std::size_t>(i % kSets)]) ? 1 : 0);
    }
    done.store(true);
  });
  int pulls = 0, whole = 0;
  while (true) {
    const Sample out = runner.pull(done.load() ? 500 : 2000);
    if (out.empty()) {
      if (done.load()) {
        break;
      }
      continue;
    }
    ++pulls;
    const std::string got = digest(out);
    for (const std::string& expected : fx.outputs) {
      whole += got == expected ? 1 : 0;
    }
  }
  pusher.join();
  std::cout << "[keep_latest] " << kFrames << " try_push calls, " << accepted.load()
            << " returned true, " << pulls << " outputs pulled\n";
  require(pulls > 0 && whole == pulls, std::to_string(pulls - whole) + " of " +
                                           std::to_string(pulls) +
                                           " outputs under KeepLatest are no whole frame's");
  require(pulls <= accepted.load(), "more outputs than accepted pushes");
  runner.close();
}

void two_runners(const Fixture& fx) {
  Model first_model = model_of(fx);
  Model second_model = model_of(fx);
  Model::Runner first = first_model.build(fx.frames[0]);
  Model::Runner second = second_model.build(fx.frames[0]);
  for (int i = 0; i < 20; ++i) {
    const int a = i % kSets, b = (i + 1) % kSets;
    require(first.push(fx.frames[static_cast<std::size_t>(a)]), "push into the first Runner");
    require(second.push(fx.frames[static_cast<std::size_t>(b)]), "push into the second Runner");
    require(digest(pulled(second)) == fx.outputs[static_cast<std::size_t>(b)],
            "the second Runner's output is not its frame's");
    require(digest(pulled(first)) == fx.outputs[static_cast<std::size_t>(a)],
            "the first Runner's output is not its frame's");
  }
  first.close();
  second.close();
}

} // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  Fixture fx;
  sima_test::get_arg(argc, argv, "--model-package", fx.archive);
  if (const char* staged = std::getenv("SIMA_TEST_INPUTS_MODEL_PACKAGE");
      fx.archive.empty() && staged) {
    fx.archive = staged;
  }
  if (fx.archive.empty() || !file_exists(fx.archive)) {
    return skip_test("unit_dataflow_inputs_route_test needs a model package of a model of "
                     "several inputs: --model-package <X_mpk.tar.gz> or "
                     "SIMA_TEST_INPUTS_MODEL_PACKAGE");
  }
  const std::string only = sima_test::arg_value(argc, argv, "row");
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  return sima_test::run_test("unit_dataflow_inputs_route_test", [&] {
    sima_test::Reference ref = sima_test::Reference::from_args(argc, argv);
    {
      const Model model = model_of(fx);
      fx.specs = model.input_specs();
    }
    require(fx.specs.size() > 1U, "the model has one input: the test is of a model of several");
    for (const TensorSpec& spec : fx.specs) {
      require(!spec.shape.empty() && !spec.dtypes.empty() &&
                  spec.dtypes.front() == TensorDType::Float32,
              "the test makes Float32 inputs of a fixed shape, and the model has another input");
    }
    for (int set = 0; only != "preprocess" && set < kSets; ++set) {
      fx.frames.push_back(frame_of(fx.specs, set));
    }
    std::cout << "[inputs] " << fx.specs.size() << " inputs on " << sima_test::backend_name()
              << "\n";
    // GStreamer: the comparison rows only (their record); Dataflow: every row.
    const bool every_row = sima_test::on_dataflow();
    const auto row = [&](const char* name, const std::function<void()>& body) {
      if (!only.empty() && only != name &&
          (std::string(name) != "frames" || only == "preprocess")) {
        return;
      }
      body();
      std::cout << "[row] " << name << " ok\n";
    };
    row("frames", [&] { frames(fx, ref); });
    row("preprocess",
        [&] { preprocess(fx, sima_test::arg_value(argc, argv, "target", "AUTO"), ref); });
    row("refused", [&] { refused(fx, ref); });
    row("mats", [&] { mats(fx); });
    if (every_row) {
      row("forms", [&] { forms(fx); });
      row("run", [&] { run_once(fx); });
      row("threads", [&] { threads(fx); });
      row("free", [&] { free_running(fx); });
      row("keep_latest", [&] { keep_latest(fx); });
      row("memory", [&] { memory(fx); });
      row("try_push", [&] { try_push(fx); });
      row("two_runners", [&] { two_runners(fx); });
    }
    row("drop_incoming", [&] {
      dropping(fx, OverflowPolicy::DropIncoming, "drop_incoming", every_row, true, 1200, 2);
    });
    row("keep_latest_frames", [&] {
      const OverflowPolicy latest = OverflowPolicy::KeepLatest;
      dropping(fx, latest, "keep_latest_frames push", every_row, false, 1200, 2);
      dropping(fx, latest, "keep_latest_frames try_push", every_row, true, 1200, 2);
      dropping(fx, latest, "keep_latest_frames try_push, no pause", every_row, true, 20000, 0);
      dropping(fx, latest, "keep_latest_frames try_push, no pause", every_row, true, 20000, 0, 4);
    });
    row("frame_ids", [&] {
      frame_ids(fx, OverflowPolicy::Block, "Block");
      frame_ids(fx, OverflowPolicy::KeepLatest, "KeepLatest");
      frame_ids(fx, OverflowPolicy::DropIncoming, "DropIncoming");
    });
    if (sima_test::on_dataflow()) {
      row("attributes", [&] {
        for (const OverflowPolicy policy :
             {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
          attributes(fx, policy);
        }
      });
    }
    row("stamps", [&] { stamps(fx, ref); });
    // GStreamer records what one row alone gives, too; Dataflow meets every record in a full run.
    if (!every_row || only.empty() || only == "preprocess") {
      ref.finish();
    }
  });
}
