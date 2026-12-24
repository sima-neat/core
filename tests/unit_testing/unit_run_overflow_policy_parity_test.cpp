#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "graphs/Fragments.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Dequant.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/Run.h"
#include "pipeline/runtime/RunInternal.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/Graph.h"
#include "test_utils.h"
#include "support/backend_selection.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

enum class PushPath {
  Mat = 0,
  Tensor,
  Sample,
  Holder,
};

struct PolicyProbeResult {
  int attempts = 0;
  int accepted = 0;
  bool saw_false = false;
  std::uint64_t inputs_dropped = 0;
};

simaai::neat::Run make_async_rgb_run_with_policy(const simaai::neat::Tensor& seed,
                                                 simaai::neat::OverflowPolicy overflow_policy,
                                                 int queue_depth = 1) {
  using namespace simaai::neat;

  Graph graph;
  InputOptions src_opt;
  src_opt.payload_type = simaai::neat::PayloadType::Image;
  src_opt.format = simaai::neat::FormatTag::RGB;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  src_opt.max_width = 96;
  src_opt.max_height = 96;
  src_opt.max_depth = 3;
  graph.add(nodes::Input(src_opt));
  graph.add(nodes::Output(OutputOptions::EveryFrame(128)));

  RunOptions run_opt;
  run_opt.queue_depth = queue_depth;
  run_opt.overflow_policy = overflow_policy;
  run_opt.advanced.copy_input = true;

  return graph.build(TensorList{seed}, run_opt);
}

simaai::neat::Sample tensor_to_sample(const simaai::neat::Tensor& tensor) {
  using namespace simaai::neat;
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor = tensor;
  sample.payload_tag = "RGB";
  sample.owned = true;
  return sample;
}

PolicyProbeResult probe_policy(simaai::neat::OverflowPolicy policy, PushPath path) {
  using namespace simaai::neat;

  const Tensor seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x4A);
  Run run = make_async_rgb_run_with_policy(seed, policy, 1);
  cv::Mat mat_seed(48, 64, CV_8UC3, cv::Scalar(40, 100, 180));
  const Sample sample_seed = tensor_to_sample(seed);

  std::shared_ptr<void> holder;
  if (path == PushPath::Holder) {
    const TensorList first = run.run(TensorList{seed}, 1000);
    require(first.size() == 1, "holder parity test: expected one tensor output");
    require(first.front().storage != nullptr, "holder parity test: missing tensor storage");
    require(first.front().storage->holder != nullptr, "holder parity test: missing holder");
    holder = first.front().storage->holder;
  }

  PolicyProbeResult result;
  constexpr int kMaxAttempts = 16384;
  for (int i = 0; i < kMaxAttempts; ++i) {
    ++result.attempts;
    bool ok = false;
    switch (path) {
    case PushPath::Mat:
      ok = sima_test::on_dataflow() // which takes a Mat as the tensor made of it
               ? run.try_push(TensorList{
                     Tensor::from_cv_mat(mat_seed, ImageSpec::PixelFormat::RGB, TensorMemory::CPU)})
               : run.try_push(std::vector<cv::Mat>{mat_seed});
      break;
    case PushPath::Tensor:
      ok = run.try_push(TensorList{seed});
      break;
    case PushPath::Sample:
      ok = run.try_push(Sample{sample_seed});
      break;
    case PushPath::Holder:
      ok = run.try_push_holder(holder);
      break;
    }

    if (ok) {
      ++result.accepted;
      continue;
    }

    result.saw_false = true;
    if (policy != OverflowPolicy::KeepLatest) {
      break;
    }
  }

  result.inputs_dropped = run_internal::stats(run).inputs_dropped;
  run.stop();
  return result;
}

void require_policy_parity(simaai::neat::OverflowPolicy policy, bool expect_backpressure_false,
                           bool expect_drops) {
  const auto mat = probe_policy(policy, PushPath::Mat);
  const auto tensor = probe_policy(policy, PushPath::Tensor);
  const auto sample = probe_policy(policy, PushPath::Sample);
  // A holder is a GstBuffer, so that path is GStreamer's alone.
  const auto holder = sima_test::on_dataflow() ? sample : probe_policy(policy, PushPath::Holder);

  if (expect_backpressure_false) {
    require(mat.saw_false, "Mat path did not report policy backpressure");
    require(tensor.saw_false, "Tensor path did not report policy backpressure");
    require(sample.saw_false, "Sample path did not report policy backpressure");
    require(holder.saw_false, "Holder path did not report policy backpressure");
  } else {
    require(!mat.saw_false, "Mat path unexpectedly reported false under KeepLatest");
    require(!tensor.saw_false, "Tensor path unexpectedly reported false under KeepLatest");
    require(!sample.saw_false, "Sample path unexpectedly reported false under KeepLatest");
    require(!holder.saw_false, "Holder path unexpectedly reported false under KeepLatest");
  }

  require(mat.accepted > 0, "Mat path accepted no input");
  require(tensor.accepted > 0, "Tensor path accepted no input");
  require(sample.accepted > 0, "Sample path accepted no input");
  require(holder.accepted > 0, "Holder path accepted no input");

  if (expect_drops) {
    require(mat.inputs_dropped > 0, "Mat path expected dropped inputs");
    require(tensor.inputs_dropped > 0, "Tensor path expected dropped inputs");
    require(sample.inputs_dropped > 0, "Sample path expected dropped inputs");
    require(holder.inputs_dropped > 0, "Holder path expected dropped inputs");
  } else {
    require(mat.inputs_dropped == 0, "Mat path unexpectedly dropped inputs");
    require(tensor.inputs_dropped == 0, "Tensor path unexpectedly dropped inputs");
    require(sample.inputs_dropped == 0, "Sample path unexpectedly dropped inputs");
    require(holder.inputs_dropped == 0, "Holder path unexpectedly dropped inputs");
  }
}

simaai::neat::Sample make_tensor_pair(int id) {
  using namespace simaai::neat;
  Sample sample;
  sample.kind = SampleKind::TensorSet;
  sample.payload_type = PayloadType::Tensor;
  sample.media_type = "application/vnd.simaai.tensor";
  sample.frame_id = id;
  sample.stream_id = "stream0";
  sample.pts_ns = id * 1000;
  for (int i = 0; i < 2; ++i) {
    Tensor tensor =
        Tensor::from_vector(std::vector<float>{float(id), float(i)}, {2}, TensorMemory::CPU);
    tensor.route.physical_index = 0;
    tensor.route.memory_index = i;
    sample.tensors.push_back(std::move(tensor));
  }
  return sample;
}

simaai::neat::Run make_tensor_pair_run(const simaai::neat::Sample& seed,
                                       simaai::neat::OverflowPolicy policy) {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::FP32;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input(input));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  options.advanced.copy_input = true;
  return graph.build(Sample{seed}, options);
}

void require_tensor_pair(const simaai::neat::TensorList& output, int id) {
  using namespace simaai::neat;
  require(output.size() == 2, "tensor-media graph must forward both members");
  for (std::size_t i = 0; i < output.size(); ++i) {
    require(output[i].dtype == TensorDType::Float32 && output[i].shape == std::vector<int64_t>{2},
            "tensor-media graph changed member type or shape");
    auto mapping = output[i].map_read();
    float values[2]{};
    require(mapping.data && mapping.size_bytes >= sizeof(values), "tensor output is truncated");
    std::memcpy(values, mapping.data, sizeof(values));
    require(values[0] == float(id) && values[1] == float(i),
            "tensor-media graph changed member contents or order");
  }
}

void runner_try_push_preserves_policy_and_ownership(simaai::neat::OverflowPolicy policy,
                                                    bool tensor_list) {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  Run run = make_tensor_pair_run(seed, policy);
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  Model::Runner runner(std::move(run));
  auto submit = [&](const Sample& sample) {
    return tensor_list ? runner.try_push(sample.tensors) : runner.try_push(sample);
  };
  // Unlike the old RGB fixture, these inputs obey the actual downstream contract.
  require(submit(seed), "Runner warmup must accept the tensor pair");
  require_tensor_pair(runner.pull(2000).tensors, 7);

  Sample incompatible = make_tensor_pair(8);
  incompatible.tensors.front() =
      Tensor::from_vector(std::vector<std::uint8_t>{8, 0}, {2}, TensorMemory::CPU);
  const auto before_invalid = core->inputs_enqueued.load();
  bool rejected = false;
  try {
    (void)submit(incompatible);
  } catch (const NeatError& error) {
    require(error.report().error_code == error_codes::kInputShape,
            "incompatible tensor media must have a structured shape rejection");
    rejected = true;
  }
  require(rejected && core->inputs_enqueued.load() == before_invalid &&
              core->inputs_dropped.load() == 0,
          "incompatible media must not enter or consume the queue");
  require(submit(make_tensor_pair(8)), "Runner must accept valid input after media rejection");
  require_tensor_pair(runner.pull(2000).tensors, 8);

  // Park the worker after dequeue so queue occupancy cannot race the assertions.
  std::unique_lock timing_lock(core->latency_mu);
  require(submit(seed), "Runner gate input must be accepted");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool parked = false;
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard queue_lock(core->pipeline.in_mu);
      parked = core->pipeline.in_queue.empty();
    }
    if (parked)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(parked, "Runner input worker must reach the gate");

  Sample old = make_tensor_pair(1);
  std::weak_ptr<TensorBuffer> old_storage = old.tensors[0].storage;
  require(submit(old), "Runner must accept the first pending pair");
  old = {};
  require(!old_storage.expired(), "Queued input must retain its storage");

  Sample latest = make_tensor_pair(2);
  auto pending = std::async(std::launch::async, [&] { return submit(latest); });
  const bool returned = pending.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
  if (!returned)
    runner.close_input();
  const bool accepted = pending.get();
  require(returned, "Runner try_push must not wait for queue space");
  const bool replaces = policy == OverflowPolicy::KeepLatest;
  require(accepted == replaces, "Runner must preserve the configured admission policy");
  require(old_storage.expired() == replaces, "Only replacement may release queued storage");
  require(core->inputs_dropped.load() == (policy == OverflowPolicy::Block ? 0U : 1U),
          "Runner must preserve drop accounting");
  {
    std::lock_guard queue_lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1, "Runner must retain one pending sample");
    const auto& queued = core->pipeline.in_queue.front().msg;
    require(queued.tensors.size() == 2, "Paired inputs must remain together");
    require(queued.tensors[0].route.memory_index == 0 && queued.tensors[1].route.memory_index == 1,
            "Input tensor routes must remain distinct");
    if (replaces) {
      for (int i = 0; i < 2; ++i) {
        require(queued.tensors[i].storage == latest.tensors[i].storage,
                "Runner must not copy tensor payloads");
      }
    }
    if (!tensor_list) {
      require(queued.frame_id == (replaces ? 2 : 1) && queued.stream_id == "stream0" &&
                  queued.pts_ns == (replaces ? 2000 : 1000),
              "Sample identity must stay attached to its pair");
    }
    // Release the inspected pending sample explicitly; actual graph traversal was
    // verified above before parking the worker for deterministic queue assertions.
    core->pipeline.in_queue.clear();
  }
  runner.close_input();
  require(!submit(latest), "Runner must reject input after close_input");
  require(old_storage.expired(), "Removing the queued input must release its storage");
  timing_lock.unlock();
  runner.close();
}

// A tensor-mode Runner from Model::build knows its ingress count, so a TensorList with an extra
// tensor must be refused like Model::build refuses it, and the Runner must stay usable.
void runner_rejects_extra_tensor_inputs() {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::FP32;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input(input));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));
  const Tensor tensor = Tensor::from_vector(std::vector<float>{1.0f, 2.0f}, {2}, TensorMemory::CPU);
  Model::Runner runner(graph.build(TensorList{tensor}), input, {"ifm0"});

  const auto require_count_error = [](const std::string& api, auto&& call) {
    bool rejected = false;
    try {
      call();
    } catch (const NeatError& error) {
      require(error.report().error_code == error_codes::kInputShape &&
                  std::string(error.what()).find("expected exactly 1 ingress tensor inputs") !=
                      std::string::npos,
              api + " must report the ingress count: " + error.what());
      rejected = true;
    }
    require(rejected, api + " must reject two tensors for one ingress");
  };
  const TensorList extra{tensor, tensor};
  require_count_error("Runner::run", [&] { (void)runner.run(extra, 2000); });
  require_count_error("Runner::push", [&] { (void)runner.push(extra); });
  require_count_error("Runner::try_push", [&] { (void)runner.try_push(extra); });

  require(runner.run(TensorList{tensor}, 2000).size() == 1,
          "Runner must accept a valid input after an extra-input rejection");
  runner.close();
}

enum class Topology { Linear, DirectFanout, QueuedFanout };

void named_input_backpressure(simaai::neat::OverflowPolicy policy, Topology topology) {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::FP32;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  auto source = nodes::Input("in", input);
  auto output = nodes::Output("out", OutputOptions::EveryFrame(1));
  Graph graph;
  const bool fanout = topology != Topology::Linear;
  if (topology == Topology::QueuedFanout) {
    const QueueOptions queue{.max_buffers = 1};
    Graph upstream("in");
    upstream.add(source);
    upstream.add(nodes::Queue(queue));
    auto branch = graphs::Branch("in", {"a", "b"});
    graph.connect(upstream, branch);
    for (const auto& [port, name] : {std::pair{"a", "out"}, std::pair{"b", "copy"}}) {
      Graph leg(port);
      leg.add(nodes::Input(port, input));
      leg.add(nodes::Queue(queue));
      leg.add(nodes::Output(name, OutputOptions::EveryFrame(1)));
      graph.connect(branch, leg);
    }
  } else if (fanout) {
    graph.connect(source, output);
    graph.connect(source, nodes::Output("copy", OutputOptions::EveryFrame(1)));
  } else {
    graph.add(source);
    graph.add(output);
  }
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  options.output_memory = OutputMemory::Owned;
  Run run = graph.build(make_tensor_pair(0), options);
  auto measurement = run.start_measurement();
  // Stall both the consumer and the producer. Once push times out, the last accepted sample
  // is still waiting in the one-slot ingress queue.
  int accepted = 0;
  auto retry = make_tensor_pair(accepted);
  auto push_start = std::chrono::steady_clock::now();
  while (accepted < 128) {
    push_start = std::chrono::steady_clock::now();
    if (!run.push(retry))
      break;
    retry = make_tensor_pair(++accepted);
  }
  require(accepted > 0 && accepted < 128, "blocking push must eventually time out on full input");
  require(std::chrono::steady_clock::now() - push_start >= std::chrono::milliseconds(100),
          "push must wait for input space under every overflow policy");
  require(run.last_error().empty(), "input timeout must leave the run usable");
  require(run_internal::stats(run).inputs_dropped == 0, "blocking push must preserve queued work");

  const bool replace = policy == OverflowPolicy::KeepLatest;
  const auto submit_start = std::chrono::steady_clock::now();
  require(run.try_push("in", make_tensor_pair(128)) == replace,
          "try_push must apply the configured policy at named input");
  require(std::chrono::steady_clock::now() - submit_start < std::chrono::seconds(1),
          "try_push must return without waiting for input space");
  const auto drain = [&](int expected) {
    require_tensor_pair(run.pull("out", std::chrono::milliseconds(2000)).value(), expected);
    if (fanout)
      require_tensor_pair(run.pull("copy", std::chrono::milliseconds(2000)).value(), expected);
  };
  // KeepLatest over the frames that wait at the Input. GStreamer's Queue nodes are queues of their
  // own behind that place, and the newest frame of it is replaced. On Dataflow they are part of the
  // same link, whose oldest frame goes: the pulls then begin at a later frame, and end at the
  // newest.
  const bool one_link = topology == Topology::QueuedFanout && sima_test::on_dataflow();
  for (int id = replace && one_link ? 1 : 0; id < accepted; ++id) {
    drain(replace && !one_link && id == accepted - 1 ? 128 : id);
  }
  if (replace && one_link) {
    drain(128);
  }
  require(run.try_push(retry), "input must accept the timed-out sample after draining");
  run.close_input();
  require(!run.try_push("in", make_tensor_pair(130)), "closed input must reject new work");
  drain(accepted);
  Sample out;
  require(run.pull("out", 2000, out) == PullStatus::Closed, "drained output must reach EOS");
  if (fanout)
    require(run.pull("copy", 2000, out) == PullStatus::Closed, "both branches must reach EOS");
  const auto counters = measurement.stop().counters;
  require(counters.inputs_enqueued == static_cast<std::uint64_t>(accepted + replace + 1),
          "only accepted inputs count as enqueued");
  require(counters.inputs_pushed == counters.inputs_enqueued, "graph push counts accepted inputs");
  require(counters.inputs_dropped == (policy == OverflowPolicy::Block ? 0U : 1U),
          "only policy drops count as dropped inputs");
}

// KeepLatest with two Outputs of which one is never read: the frames that it does not get are
// dropped inputs, each counted once, and no Output's drops.
void fan_out_drops_are_the_inputs() {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::FP32;
  const auto source = nodes::Input("in", input);
  Graph graph;
  graph.connect(source, nodes::Output("read", OutputOptions::EveryFrame(1)));
  graph.connect(source, nodes::Output("left", OutputOptions::EveryFrame(1)));
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = OverflowPolicy::KeepLatest;
  Run run = graph.build(options);
  auto measurement = run.start_measurement();
  constexpr std::uint64_t kFrames = 40;
  for (std::uint64_t i = 0; i < kFrames; ++i) {
    const Tensor frame =
        Tensor::from_vector(std::vector<float>(8, static_cast<float>(i)), {8}, TensorMemory::CPU);
    require(run.try_push("in", TensorList{frame}), "KeepLatest accepts every frame");
    (void)run.pull("read", std::chrono::milliseconds(5));
  }
  const auto counters = measurement.stop().counters;
  require(counters.inputs_enqueued == kFrames, "every frame was accepted");
  require(counters.inputs_dropped > 0U && counters.inputs_dropped < kFrames,
          "an Output that is not read drops inputs, each once: " +
              std::to_string(counters.inputs_dropped));
  require(counters.outputs_dropped == 0U,
          "no drop of an Output: " + std::to_string(counters.outputs_dropped));
}

// OutputOptions::drop keeps the newest max_buffers results for a program that pulls late, whatever
// queue_depth is and whatever stands in front of the Output. On Dataflow every frame is counted
// once: pulled, or dropped at the Input or at the Output.
void dropping_output_keeps_the_newest() {
  using namespace simaai::neat;
  struct Row {
    const char* what;
    bool kernel;
    int newest; // max_buffers
    int queue_depth;
    int queue = 0;       // a Queue node in front of the Output
    bool beside = false; // another Output beside it, which keeps every result
    bool tries = false;  // try_push under KeepLatest
  };
  constexpr int kFrames = 20;
  for (const Row& row : {
           Row{.what = "behind the Input", .kernel = false, .newest = 1, .queue_depth = 4},
           Row{.what = "behind a kernel", .kernel = true, .newest = 1, .queue_depth = 4},
           Row{.what = "three", .kernel = true, .newest = 3, .queue_depth = 4},
           Row{.what = "more than wait", .kernel = true, .newest = 6, .queue_depth = 2},
           Row{.what = "a Queue", .kernel = false, .newest = 1, .queue_depth = 4, .queue = 8},
           Row{.what = "KeepLatest", .kernel = true, .newest = 3, .queue_depth = 4, .tries = true},
           Row{.what = "two of the Input",
               .kernel = false,
               .newest = 1,
               .queue_depth = 4,
               .beside = true},
           Row{.what = "two of a kernel",
               .kernel = true,
               .newest = 1,
               .queue_depth = 4,
               .beside = true},
       }) {
    if (!sima_test::on_dataflow() && row.kernel && row.beside) {
      continue; // GStreamer gives an older result there than the newest
    }
    GraphOptions placement;
    placement.processcvu_requested_run_target = "CPU";
    Graph graph(placement);
    InputOptions input;
    input.payload_type = PayloadType::Tensor;
    input.dtype = TensorDType::Int8;
    input.shape = {1, 8, 8, 4};
    input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    OutputOptions newest;
    newest.max_buffers = row.newest;
    newest.drop = true;
    std::shared_ptr<Node> from = nodes::Input("in", input);
    const auto next = [&](std::shared_ptr<Node> node) {
      graph.connect(from, node);
      from = std::move(node);
    };
    if (row.kernel) {
      DequantOptions dequant;
      dequant.q_scale = 20.0;
      dequant.q_zp = 3;
      next(nodes::Dequant(dequant));
    }
    if (row.beside) {
      graph.connect(from, nodes::Output("every", OutputOptions::EveryFrame(kFrames)));
    }
    if (row.queue != 0) {
      next(nodes::Queue(QueueOptions{.max_buffers = row.queue}));
    }
    next(nodes::Output("newest", newest));
    RunOptions options;
    options.queue_depth = row.queue_depth;
    options.overflow_policy = row.tries ? OverflowPolicy::KeepLatest : OverflowPolicy::Block;
    Run run = graph.build(options);
    auto measurement = run.start_measurement();
    for (int i = 0; i < kFrames; ++i) {
      Sample frame = sample_from_tensors(
          {Tensor::from_vector(std::vector<std::int8_t>(256, static_cast<std::int8_t>(i)),
                               {1, 8, 8, 4}, TensorMemory::CPU)});
      frame.frame_id = i;
      require(row.tries ? run.try_push("in", frame) : run.push("in", frame),
              std::string(row.what) + ": every frame is taken");
    }
    const auto dropped = [&run] {
      const auto stats = run_internal::stats(run);
      return stats.inputs_dropped + stats.outputs_dropped;
    };
    const std::uint64_t others = kFrames - row.newest;
    if (sima_test::on_dataflow()) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
      while (dropped() < others && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
    std::vector<std::int64_t> pulled;
    Sample out;
    while ((pulled.empty() || pulled.back() != kFrames - 1) &&
           run.pull("newest", 5000, out) == PullStatus::Ok) {
      require(pulled.empty() || pulled.back() < out.frame_id, std::string(row.what) + ": in order");
      pulled.push_back(out.frame_id);
    }
    require(!pulled.empty() && pulled.back() == kFrames - 1,
            std::string(row.what) + ": the last frame is there");
    for (int i = 0; row.beside && i < kFrames; ++i) {
      require(run.pull("every", 5000, out) == PullStatus::Ok && out.frame_id == i,
              std::string(row.what) + ": the Output beside it loses nothing");
    }
    if (sima_test::on_dataflow()) {
      const auto counters = measurement.stop().counters;
      require(pulled.size() == static_cast<std::size_t>(row.newest) &&
                  counters.inputs_dropped + counters.outputs_dropped == others &&
                  (row.tries || counters.inputs_dropped == 0U),
              std::string(row.what) + ": pulled " + std::to_string(pulled.size()) +
                  ", inputs_dropped " + std::to_string(counters.inputs_dropped) +
                  ", outputs_dropped " + std::to_string(counters.outputs_dropped));
    }
  }
}

} // namespace

RUN_TEST("unit_run_overflow_policy_parity_test", ([] {
           using namespace simaai::neat;

           sima_test::select_backend();
           require_policy_parity(OverflowPolicy::Block, true, false);
           require_policy_parity(OverflowPolicy::DropIncoming, true, true);
           require_policy_parity(OverflowPolicy::KeepLatest, false, true);
           for (auto policy :
                {OverflowPolicy::Block, OverflowPolicy::DropIncoming, OverflowPolicy::KeepLatest}) {
             named_input_backpressure(policy, Topology::Linear);
             if (policy == OverflowPolicy::KeepLatest)
               named_input_backpressure(policy, Topology::DirectFanout);
             if (sima_test::on_dataflow()) {
               continue; // the rest looks into the queue of a GStreamer Run
             }
             for (bool tensor_list : {false, true}) {
               runner_try_push_preserves_policy_and_ownership(policy, tensor_list);
             }
           }
           fan_out_drops_are_the_inputs();
           dropping_output_keeps_the_newest();
           runner_rejects_extra_tensor_inputs();
           for (auto policy :
                {OverflowPolicy::Block, OverflowPolicy::DropIncoming, OverflowPolicy::KeepLatest}) {
             named_input_backpressure(policy, Topology::QueuedFanout);
           }
         }));
