#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "graphs/Fragments.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/Run.h"
#include "pipeline/runtime/RunInternal.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/Graph.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
// While nonzero, the next allocation of exactly this many bytes on this thread fails.
thread_local std::size_t fail_next_allocation_of = 0;
} // namespace

void* operator new(std::size_t bytes) {
  if (bytes != 0 && bytes == fail_next_allocation_of) {
    fail_next_allocation_of = 0;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(bytes == 0 ? 1 : bytes))
    return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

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
  std::string last_error;
  std::vector<simaai::neat::InputDropInfo> drops;
};

// Records every on_input_drop call. Callbacks of one try_push run on the pushing thread.
struct DropLog {
  std::mutex mu;
  std::vector<simaai::neat::InputDropInfo> drops;
  std::function<void(const simaai::neat::InputDropInfo&)> callback() {
    return [this](const simaai::neat::InputDropInfo& info) {
      std::lock_guard lock(mu);
      drops.push_back(info);
    };
  }
  std::vector<simaai::neat::InputDropInfo> snapshot() {
    std::lock_guard lock(mu);
    return drops;
  }
};

const char* overflow_reason(simaai::neat::OverflowPolicy policy) {
  return policy == simaai::neat::OverflowPolicy::KeepLatest ? "overflow_keep_latest"
                                                            : "overflow_drop_incoming";
}

simaai::neat::Run make_async_rgb_run_with_policy(
    const simaai::neat::Tensor& seed, simaai::neat::OverflowPolicy overflow_policy,
    int queue_depth = 1,
    std::function<void(const simaai::neat::InputDropInfo&)> on_input_drop = {}) {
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
  run_opt.on_input_drop = std::move(on_input_drop);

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
  DropLog log;
  Run run = make_async_rgb_run_with_policy(seed, policy, 1, log.callback());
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
      ok = run.try_push(std::vector<cv::Mat>{mat_seed});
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
  result.last_error = run.last_error();
  run.stop();
  result.drops = log.snapshot();
  return result;
}

// Every counted overflow is reported once, as the input the queue actually held: a raw image
// as a Tensor, a TensorList as the TensorSet Sample it becomes, a Sample as itself, and an
// opaque holder as Unknown. None of them carries a frame ID, so it stays -1.
void require_overflow_records(const PolicyProbeResult& result, simaai::neat::OverflowPolicy policy,
                              simaai::neat::SampleKind kind, const std::string& path) {
  using namespace simaai::neat;
  require(result.drops.size() == result.inputs_dropped,
          path + ": one on_input_drop call per counted drop");
  require(result.last_error.empty(), path + ": a reported drop must leave the Run healthy");
  for (const auto& drop : result.drops) {
    require(drop.reason == overflow_reason(policy), path + ": wrong drop reason " + drop.reason);
    require(drop.kind == kind, path + ": wrong dropped input kind");
    require(drop.frame_id == -1 && drop.stream_id == "default" && drop.port_name == "default",
            path + ": an input without identity must report the default ingress");
    if (kind == SampleKind::Unknown) {
      // Its spec cannot be derived; the drop is still counted and reported.
      require(drop.media_type.empty() && drop.format.empty() && drop.width == -1 &&
                  drop.height == -1 && drop.depth == -1,
              path + ": an opaque holder has no media description");
    } else {
      require(drop.width == 64 && drop.height == 48, path + ": wrong dropped input geometry");
    }
  }
}

void require_policy_parity(simaai::neat::OverflowPolicy policy, bool expect_backpressure_false,
                           bool expect_drops) {
  const auto mat = probe_policy(policy, PushPath::Mat);
  const auto tensor = probe_policy(policy, PushPath::Tensor);
  const auto sample = probe_policy(policy, PushPath::Sample);
  const auto holder = probe_policy(policy, PushPath::Holder);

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

  require_overflow_records(mat, policy, simaai::neat::SampleKind::Tensor, "Mat");
  require_overflow_records(tensor, policy, simaai::neat::SampleKind::TensorSet, "TensorList");
  require_overflow_records(sample, policy, simaai::neat::SampleKind::Tensor, "Sample");
  require_overflow_records(holder, policy, simaai::neat::SampleKind::Unknown, "Holder");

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

simaai::neat::Run
make_tensor_pair_run(const simaai::neat::Sample& seed, simaai::neat::OverflowPolicy policy,
                     std::function<void(const simaai::neat::InputDropInfo&)> on_input_drop = {}) {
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
  options.on_input_drop = std::move(on_input_drop);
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
  std::vector<InputDropInfo> drops;
  std::shared_ptr<runtime::RunCore> core;
  bool queue_lock_free = true;
  std::int64_t queued_at_report = -1;
  // The callback runs after admission released the queue lock. It throws to show that its
  // exception does not change the admission result.
  Run run = make_tensor_pair_run(seed, policy, [&](const InputDropInfo& info) {
    drops.push_back(info);
    std::unique_lock queue_lock(core->pipeline.in_mu, std::try_to_lock);
    queue_lock_free = queue_lock.owns_lock();
    if (queue_lock_free && !core->pipeline.in_queue.empty())
      queued_at_report = core->pipeline.in_queue.front().msg.frame_id;
    throw std::runtime_error("on_input_drop test exception");
  });
  core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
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
  require(drops.size() == core->inputs_dropped.load(), "Runner must report each counted drop");
  if (!drops.empty()) {
    const auto& drop = drops.front();
    require(queue_lock_free, "on_input_drop must run without the input queue lock");
    require(drop.reason == overflow_reason(policy), "Runner reported the wrong drop reason");
    require(drop.kind == SampleKind::TensorSet && drop.port_name == "default",
            "Runner must report the admitted TensorSet at the default ingress");
    // DropIncoming refuses the latest pair; KeepLatest evicts the older one.
    const std::int64_t dropped_id = replaces ? 1 : 2;
    require(drop.frame_id == (tensor_list ? -1 : dropped_id) &&
                drop.stream_id == (tensor_list ? "default" : "stream0"),
            "Runner must report the dropped input's own identity");
    require(queued_at_report == (tensor_list ? -1 : (replaces ? 2 : 1)),
            "on_input_drop must run after the input was admitted");
  }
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
  input.memory_policy = InputMemoryPolicy::SystemMemory;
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
  DropLog log;
  options.on_input_drop = log.callback();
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
  require(log.snapshot().empty(), "a blocking push that times out is not an overflow drop");

  const bool replace = policy == OverflowPolicy::KeepLatest;
  const auto submit_start = std::chrono::steady_clock::now();
  require(run.try_push("in", make_tensor_pair(128)) == replace,
          "try_push must apply the configured policy at named input");
  require(std::chrono::steady_clock::now() - submit_start < std::chrono::seconds(1),
          "try_push must return without waiting for input space");
  const auto drops = log.snapshot();
  require(drops.size() == (policy == OverflowPolicy::Block ? 0U : 1U),
          "graph try_push must report each counted drop once");
  if (!drops.empty()) {
    // DropIncoming refuses the new pair; KeepLatest evicts the last accepted, still queued pair.
    require(drops.front().reason == overflow_reason(policy) &&
                drops.front().frame_id == (replace ? accepted - 1 : 128) &&
                drops.front().kind == SampleKind::TensorSet &&
                drops.front().stream_id == "stream0" && drops.front().port_name == "in",
            "graph try_push must report the dropped pair with its own identity");
  }
  const auto drain = [&](int expected) {
    require_tensor_pair(run.pull_tensors("out", 2000), expected);
    if (fanout)
      require_tensor_pair(run.pull_tensors("copy", 2000), expected);
  };
  for (int id = 0; id < accepted; ++id) {
    drain(replace && id == accepted - 1 ? 128 : id);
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

simaai::neat::Sample make_bundle(std::initializer_list<int> ids) {
  simaai::neat::Sample bundle;
  bundle.kind = simaai::neat::SampleKind::Bundle;
  for (int id : ids)
    bundle.fields.push_back(make_tensor_pair(id));
  return bundle;
}

// Parks a single-pipeline Run's input worker after it dequeued `gate`, so the input queue has
// one free slot and nothing is consumed while the returned lock is held.
std::unique_lock<std::mutex> park_linear_input_worker(simaai::neat::Run& run,
                                                      simaai::neat::runtime::RunCore& core,
                                                      const simaai::neat::Sample& gate) {
  std::unique_lock timing_lock(core.latency_mu);
  require(run.try_push(gate), "gate input must be accepted");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool parked = false;
  while (!parked && std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard queue_lock(core.pipeline.in_mu);
      parked = core.pipeline.in_queue.empty();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(parked, "input worker must reach the gate");
  return timing_lock;
}

// A single-pipeline Run admits every item of a Bundle before it reports the first drop, so a
// callback cannot run between two admissions of one try_push.
void linear_bundle_reports_after_admission(simaai::neat::OverflowPolicy policy) {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  std::shared_ptr<runtime::RunCore> core;
  std::vector<std::int64_t> dropped;
  std::uint64_t dropped_at_first_report = 0;
  std::int64_t queued_at_first_report = -1;
  Run run = make_tensor_pair_run(seed, policy, [&](const InputDropInfo& info) {
    if (dropped.empty()) {
      dropped_at_first_report = core->inputs_dropped.load();
      std::lock_guard queue_lock(core->pipeline.in_mu);
      queued_at_first_report = core->pipeline.in_queue.front().msg.frame_id;
    }
    dropped.push_back(info.frame_id);
  });
  core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  require(run.try_push(seed), "bundle warmup must be accepted");
  require_tensor_pair(run.pull_tensors(2000), 7);
  auto timing_lock = park_linear_input_worker(run, *core, seed);

  const auto enqueued_before = core->inputs_enqueued.load();
  const bool accepted = run.try_push(make_bundle({11, 12, 13}));
  switch (policy) {
  case OverflowPolicy::Block:
    require(!accepted && dropped.empty(), "Block must refuse without reporting a drop");
    break;
  case OverflowPolicy::DropIncoming:
    // 11 fills the queue, 12 is refused, and the call stops before 13.
    require(!accepted && dropped == std::vector<std::int64_t>{12},
            "DropIncoming must report only the refused item");
    require(core->inputs_enqueued.load() == enqueued_before + 1,
            "DropIncoming must not admit items after the refused one");
    require(dropped_at_first_report == 1 && queued_at_first_report == 11,
            "DropIncoming must report after the call's admission");
    break;
  case OverflowPolicy::KeepLatest:
    require(accepted && dropped == std::vector<std::int64_t>{11, 12},
            "KeepLatest must report each evicted item in order");
    require(dropped_at_first_report == 2 && queued_at_first_report == 13,
            "KeepLatest must admit the whole bundle before the first report");
    break;
  }
  {
    std::lock_guard queue_lock(core->pipeline.in_mu);
    core->pipeline.in_queue.clear();
  }
  run.close_input();
  timing_lock.unlock();
  run.close();
}

// KeepLatest returns the realtime credit an evicted input carries exactly once, after the call
// has replaced it in the queue.
void linear_keep_latest_returns_evicted_credit() {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  auto lane = pipeline_internal::make_realtime_frame_credit_lane(1);
  const auto released = [&] {
    return lane->released_by_output.load() + lane->released_without_output.load();
  };
  std::vector<std::int64_t> dropped;
  bool returned_before_report = false;
  Run run = make_tensor_pair_run(seed, OverflowPolicy::KeepLatest, [&](const InputDropInfo& info) {
    dropped.push_back(info.frame_id);
    returned_before_report = lane->gate->inflight() == 0 && released() == 1;
  });
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  require(run.try_push(seed), "warmup must be accepted");
  require_tensor_pair(run.pull_tensors(2000), 7);

  require(lane->gate->try_acquire(), "the test lane must grant its credit");
  const std::uint64_t ns = pipeline_internal::next_realtime_frame_credit_namespace();
  require(pipeline_internal::register_realtime_frame_credit(ns, "stream0", 11, lane),
          "the test credit must register");
  const Sample credited = make_tensor_pair(11);
  pipeline_internal::attach_realtime_frame_credit_to_sample(
      credited, pipeline_internal::RealtimeFrameCredit{ns, "stream0", 11});

  auto timing_lock = park_linear_input_worker(run, *core, seed);
  require(run.try_push(credited), "the credited input must be queued");
  require(lane->gate->inflight() == 1, "a queued input keeps its credit");
  require(run.try_push(make_tensor_pair(12)), "KeepLatest must accept the replacement");
  require(dropped == std::vector<std::int64_t>{11}, "the credited input must be the one evicted");
  require(returned_before_report, "the evicted input's credit must be returned before its report");
  require(lane->gate->inflight() == 0 && released() == 1,
          "the evicted input's credit must be returned once");
  timing_lock.unlock();
  run.close();
  require(released() == 1, "closing the Run must not return the credit again");
}

// KeepLatest replaces the waiting input only when the push commits. If collecting the waiting
// input's credit keys, or copying its replacement, runs out of memory, the call throws and the
// waiting input stays queued with its credit: nothing is evicted, counted or reported.
void linear_keep_latest_failure_keeps_waiting_input(bool fail_collecting_keys) {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  auto lane = pipeline_internal::make_realtime_frame_credit_lane(1);
  const auto released = [&] {
    return lane->released_by_output.load() + lane->released_without_output.load();
  };
  std::vector<std::int64_t> dropped;
  Run run = make_tensor_pair_run(seed, OverflowPolicy::KeepLatest, [&](const InputDropInfo& info) {
    dropped.push_back(info.frame_id);
  });
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  require(run.try_push(seed), "warmup must be accepted");
  require_tensor_pair(run.pull_tensors(2000), 7);

  // Each name has its own length, so the failing allocation is the first copy of one of them.
  const std::string credit_stream(57, 'c');
  const std::string replacement_stream(83, 'r');
  require(lane->gate->try_acquire(), "the test lane must grant its credit");
  const std::uint64_t ns = pipeline_internal::next_realtime_frame_credit_namespace();
  require(pipeline_internal::register_realtime_frame_credit(ns, credit_stream, 11, lane),
          "the test credit must register");
  const Sample credited = make_tensor_pair(11);
  pipeline_internal::attach_realtime_frame_credit_to_sample(
      credited, pipeline_internal::RealtimeFrameCredit{ns, credit_stream, 11});

  auto timing_lock = park_linear_input_worker(run, *core, seed);
  require(run.try_push(credited), "the credited input must be queued");
  const auto dropped_before = core->inputs_dropped.load();
  const auto enqueued_before = core->inputs_enqueued.load();
  Sample replacement = make_tensor_pair(12);
  replacement.stream_id = replacement_stream;
  bool out_of_memory = false;
  fail_next_allocation_of = (fail_collecting_keys ? credit_stream : replacement_stream).size() + 1;
  try {
    (void)run.try_push(replacement);
  } catch (const std::bad_alloc&) {
    out_of_memory = true;
  }
  fail_next_allocation_of = 0;
  require(out_of_memory, "the allocation failure must reach the caller");
  require(dropped.empty() && core->inputs_dropped.load() == dropped_before &&
              core->inputs_enqueued.load() == enqueued_before,
          "a failed replacement must not evict, count or report anything");
  require(lane->gate->inflight() == 1 && released() == 0, "the waiting input must keep its credit");
  {
    std::lock_guard queue_lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1 &&
                core->pipeline.in_queue.front().msg.frame_id == 11,
            "the waiting input must stay queued");
  }
  require(run.try_push(make_tensor_pair(13)), "KeepLatest must accept the next replacement");
  require(dropped == std::vector<std::int64_t>{11} && lane->gate->inflight() == 0 &&
              released() == 1,
          "the next replacement must evict the waiting input and return its credit once");
  timing_lock.unlock();
  run.close();
}

// When a later item of a Bundle throws, the input the call already dropped is still reported,
// once, and the failing item's own error reaches the caller.
void linear_bundle_error_reports_dropped_prefix() {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  std::vector<std::int64_t> dropped;
  Run run = make_tensor_pair_run(seed, OverflowPolicy::KeepLatest, [&](const InputDropInfo& info) {
    dropped.push_back(info.frame_id);
  });
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  require(run.try_push(seed), "warmup must be accepted");
  require_tensor_pair(run.pull_tensors(2000), 7);

  Sample incompatible = make_tensor_pair(13);
  incompatible.tensors.front() =
      Tensor::from_vector(std::vector<std::uint8_t>{13, 0}, {2}, TensorMemory::CPU);
  std::string expected;
  try {
    (void)run.try_push(incompatible);
  } catch (const NeatError& error) {
    expected = error.what();
  }
  require(!expected.empty(), "an incompatible pair must be refused with an error");

  auto timing_lock = park_linear_input_worker(run, *core, seed);
  // 11 fills the free slot, 12 evicts it, and the incompatible item then throws.
  Sample bundle = make_bundle({11, 12});
  bundle.fields.push_back(incompatible);
  std::string thrown;
  try {
    (void)run.try_push(bundle);
  } catch (const NeatError& error) {
    thrown = error.what();
  }
  require(thrown == expected, "the failing item's own error must reach the caller");
  require(dropped == std::vector<std::int64_t>{11} && core->inputs_dropped.load() == 1,
          "the input evicted before the error must be counted and reported once");
  {
    std::lock_guard queue_lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1 &&
                core->pipeline.in_queue.front().msg.frame_id == 12,
            "the item admitted before the error must stay queued");
    core->pipeline.in_queue.clear();
  }
  run.close_input();
  timing_lock.unlock();
  run.close();
}

// A single-pipeline Run's callback, or another thread while the callback waits, may close the
// Run: the try_push call admitted the whole Bundle first and keeps the core alive until it
// returns.
void linear_bundle_callback_closes_run(simaai::neat::OverflowPolicy policy,
                                       bool close_from_other_thread) {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  Run run;
  std::weak_ptr<const runtime::RunCore> weak_core;
  std::unique_lock<std::mutex> timing_lock;
  std::vector<std::int64_t> dropped;
  std::uint64_t dropped_at_first_report = 0;
  bool queue_lock_free = false;
  bool retained = true;
  run = make_tensor_pair_run(seed, policy, [&](const InputDropInfo& info) {
    if (dropped.empty()) {
      if (auto core = std::const_pointer_cast<runtime::RunCore>(weak_core.lock())) {
        dropped_at_first_report = core->inputs_dropped.load();
        std::unique_lock queue_lock(core->pipeline.in_mu, std::try_to_lock);
        queue_lock_free = queue_lock.owns_lock();
      }
      // Release the parked worker, so that close() can join it.
      timing_lock.unlock();
      if (close_from_other_thread)
        std::thread([&] { run.close(); }).join();
      else
        run.close();
    }
    // The call keeps the core after the handle closed, through every later report.
    retained = retained && !weak_core.expired();
    dropped.push_back(info.frame_id);
  });
  weak_core = run_internal::core(run);
  {
    auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
    require(core->graph_execution_ == nullptr, "unnamed fixture must run as one pipeline");
    require(run.try_push(seed), "warmup must be accepted");
    require_tensor_pair(run.pull_tensors(2000), 7);
    timing_lock = park_linear_input_worker(run, *core, seed);
  }

  const bool result = run.try_push(make_bundle({11, 12, 13}));
  if (policy == OverflowPolicy::KeepLatest) {
    require(result && dropped == std::vector<std::int64_t>{11, 12},
            "KeepLatest must report each evicted item after a callback closed the Run");
    require(dropped_at_first_report == 2,
            "KeepLatest must admit the whole bundle before the first report");
  } else {
    require(!result && dropped == std::vector<std::int64_t>{12},
            "DropIncoming must report only the refused item");
    require(dropped_at_first_report == 1, "DropIncoming must report after admission");
  }
  require(queue_lock_free, "on_input_drop must run without the input queue lock");
  require(retained, "the try_push call must keep the core until its last report");
  require(!run && weak_core.expired(), "the Run closed by the callback must release its core");
}

// A named tensor-pair input, so the Run executes as a graph.
simaai::neat::RunOptions named_pair_run_options(simaai::neat::OverflowPolicy policy) {
  simaai::neat::RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  options.output_memory = simaai::neat::OutputMemory::Owned;
  return options;
}

simaai::neat::Run build_stalled_named_pair_run(const simaai::neat::RunOptions& options) {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::FP32;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input("in", input));
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(1)));
  Run run = graph.build(make_tensor_pair(0), options);
  require(run_internal::core(run)->graph_execution_ != nullptr,
          "named input fixture must run as a graph");
  return run;
}

// Pushes without pulling until a blocking push times out, so every queue of the graph is full.
// Returns the number of accepted pairs; the last one, `accepted - 1`, waits at the input.
int stall_named_pair_run(simaai::neat::Run& run) {
  int accepted = 0;
  while (accepted < 128 && run.push("in", make_tensor_pair(accepted)))
    ++accepted;
  require(accepted > 0 && accepted < 128, "blocking push must time out on a full graph input");
  return accepted;
}

// A graph-backed Run reports a Bundle's drops after admitting it and after its public-push
// guard ended. The callback, or another thread while the callback waits, may close the Run: the
// call keeps the core alive until it returns.
void graph_bundle_callback_closes_run(simaai::neat::OverflowPolicy policy,
                                      bool close_from_other_thread) {
  using namespace simaai::neat;
  RunOptions options = named_pair_run_options(policy);
  Run run;
  std::weak_ptr<const runtime::RunCore> weak_core;
  std::vector<std::int64_t> dropped;
  std::uint64_t dropped_at_first_report = 0;
  std::size_t pushes_in_flight_at_first_report = 1;
  bool retained = true;
  options.on_input_drop = [&](const InputDropInfo& info) {
    if (dropped.empty()) {
      if (auto core = std::const_pointer_cast<runtime::RunCore>(weak_core.lock())) {
        dropped_at_first_report = core->inputs_dropped.load();
        std::lock_guard lock(core->graph_execution().public_ingress_mu);
        pushes_in_flight_at_first_report = core->graph_execution().public_pushes_inflight;
      }
      if (close_from_other_thread)
        std::thread([&] { run.close(); }).join();
      else
        run.close();
    }
    // The call keeps the core after the handle closed, through every later report.
    retained = retained && !weak_core.expired();
    dropped.push_back(info.frame_id);
  };
  run = build_stalled_named_pair_run(options);
  weak_core = run_internal::core(run);
  const int accepted = stall_named_pair_run(run);

  const bool result = run.try_push("in", make_bundle({900, 901}));
  if (policy == OverflowPolicy::KeepLatest) {
    require(result && dropped == std::vector<std::int64_t>{accepted - 1, 900},
            "graph KeepLatest must report each evicted item after a callback closed the Run");
    require(dropped_at_first_report == 2,
            "graph KeepLatest must admit the whole bundle before the first report");
  } else {
    require(!result && dropped == std::vector<std::int64_t>{900},
            "graph DropIncoming must report only the refused item");
    require(dropped_at_first_report == 1, "graph DropIncoming must report after admission");
  }
  require(pushes_in_flight_at_first_report == 0,
          "on_input_drop must run after the public-push guard ended");
  require(retained, "the try_push call must keep the core until its last report");
  require(!run && weak_core.expired(), "the Run closed by the callback must release its core");
}

// A graph-backed KeepLatest call runs out of memory while it makes room for its second record,
// after its first item evicted the waiting input. The eviction is still counted and reported
// once, the allocation failure reaches the caller, the public-push guard is released, and the
// item admitted before the failure stays queued.
void graph_bundle_allocation_failure_reports_dropped_prefix() {
  using namespace simaai::neat;
  RunOptions options = named_pair_run_options(OverflowPolicy::KeepLatest);
  std::vector<std::int64_t> dropped;
  options.on_input_drop = [&](const InputDropInfo& info) { dropped.push_back(info.frame_id); };
  Run run = build_stalled_named_pair_run(options);
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  const int accepted = stall_named_pair_run(run);
  const auto dropped_before = core->inputs_dropped.load();
  const auto enqueued_before = core->inputs_enqueued.load();

  bool out_of_memory = false;
  // The record list's first growth: room for four more records after the inline one.
  fail_next_allocation_of = 4 * sizeof(InputDropInfo);
  try {
    (void)run.try_push("in", make_bundle({900, 901}));
  } catch (const std::bad_alloc&) {
    out_of_memory = true;
  }
  fail_next_allocation_of = 0;
  require(out_of_memory, "the allocation failure must reach the caller");
  require(dropped == std::vector<std::int64_t>{accepted - 1} &&
              core->inputs_dropped.load() == dropped_before + 1,
          "the input evicted before the failure must be counted and reported once");
  require(core->inputs_enqueued.load() == enqueued_before + 1,
          "only the item admitted before the failure must count as enqueued");
  {
    std::lock_guard lock(core->graph_execution().public_ingress_mu);
    require(core->graph_execution().public_pushes_inflight == 0,
            "the public-push guard must be released when the call throws");
  }
  run.close_input();
  for (int id = 0; id < accepted - 1; ++id)
    require_tensor_pair(run.pull_tensors("out", 2000), id);
  require_tensor_pair(run.pull_tensors("out", 2000), 900);
  Sample out;
  require(run.pull("out", 2000, out) == PullStatus::Closed,
          "the item admitted before the failure must be the last one delivered");
  require(dropped.size() == 1, "draining must not report anything else");
  run.close();
}

// A graph-backed KeepLatest call that runs out of memory while it collects the waiting input's
// credit keys throws before the queue changes: the waiting input stays queued with its credit,
// and nothing is evicted, counted or reported.
void graph_keep_latest_failure_keeps_waiting_input() {
  using namespace simaai::neat;
  RunOptions options = named_pair_run_options(OverflowPolicy::KeepLatest);
  std::vector<std::int64_t> dropped;
  options.on_input_drop = [&](const InputDropInfo& info) { dropped.push_back(info.frame_id); };
  Run run = build_stalled_named_pair_run(options);
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  const int accepted = stall_named_pair_run(run);
  auto lane = pipeline_internal::make_realtime_frame_credit_lane(1);
  const auto released = [&] {
    return lane->released_by_output.load() + lane->released_without_output.load();
  };

  // A distinct length makes the failing allocation the first copy of this name.
  const std::string credit_stream(57, 'c');
  require(lane->gate->try_acquire(), "the test lane must grant its credit");
  const std::uint64_t ns = pipeline_internal::next_realtime_frame_credit_namespace();
  require(pipeline_internal::register_realtime_frame_credit(ns, credit_stream, 500, lane),
          "the test credit must register");
  const Sample credited = make_tensor_pair(500);
  pipeline_internal::attach_realtime_frame_credit_to_sample(
      credited, pipeline_internal::RealtimeFrameCredit{ns, credit_stream, 500});
  require(run.try_push("in", credited), "the credited input must replace the waiting one");
  require(dropped == std::vector<std::int64_t>{accepted - 1}, "the waiting input must be evicted");

  const auto dropped_before = core->inputs_dropped.load();
  const auto enqueued_before = core->inputs_enqueued.load();
  bool out_of_memory = false;
  fail_next_allocation_of = credit_stream.size() + 1;
  try {
    (void)run.try_push("in", make_tensor_pair(501));
  } catch (const std::bad_alloc&) {
    out_of_memory = true;
  }
  fail_next_allocation_of = 0;
  require(out_of_memory, "the allocation failure must reach the caller");
  require(dropped.size() == 1 && core->inputs_dropped.load() == dropped_before &&
              core->inputs_enqueued.load() == enqueued_before,
          "a failed replacement must not evict, count or report anything");
  require(lane->gate->inflight() == 1 && released() == 0, "the waiting input must keep its credit");
  {
    std::lock_guard lock(core->graph_execution().public_ingress_mu);
    require(core->graph_execution().public_pushes_inflight == 0,
            "the public-push guard must be released when the call throws");
  }

  require(run.try_push("in", make_tensor_pair(502)), "KeepLatest must accept the next replacement");
  require(dropped == std::vector<std::int64_t>{accepted - 1, 500} && lane->gate->inflight() == 0 &&
              released() == 1,
          "the next replacement must evict the waiting input and return its credit once");
  run.close_input();
  for (int id = 0; id < accepted - 1; ++id)
    require_tensor_pair(run.pull_tensors("out", 2000), id);
  require_tensor_pair(run.pull_tensors("out", 2000), 502);
  run.close();
}

// The first callback of a try_push calls back into its Run: a nested try_push, a pull that does
// not wait, close_input and stop. The nested try_push reports its own drop once, from inside
// the outer callback, and the outer call's result and records are unchanged.
void callback_reenters_run(simaai::neat::OverflowPolicy policy, bool graph) {
  using namespace simaai::neat;
  const Sample seed = make_tensor_pair(7);
  Run run;
  std::weak_ptr<const runtime::RunCore> weak_core;
  std::unique_lock<std::mutex> timing_lock;
  std::vector<std::int64_t> dropped;
  bool reentered = false;
  bool nested_accepted = false;
  std::uint64_t dropped_after_nested = 0;
  const auto on_drop = [&](const InputDropInfo& info) {
    dropped.push_back(info.frame_id);
    if (std::exchange(reentered, true))
      return;
    nested_accepted =
        graph ? run.try_push("in", make_tensor_pair(20)) : run.try_push(make_tensor_pair(20));
    dropped_after_nested = weak_core.lock()->inputs_dropped.load();
    // Release the parked worker before pulling: pull takes the output lock, then latency_mu.
    if (timing_lock.owns_lock())
      timing_lock.unlock();
    (void)(graph ? run.pull_tensors("out", 0) : run.pull_tensors(0));
    run.close_input();
    run.stop();
  };
  int accepted = 0;
  if (graph) {
    RunOptions options = named_pair_run_options(policy);
    options.on_input_drop = on_drop;
    run = build_stalled_named_pair_run(options);
    weak_core = run_internal::core(run);
    accepted = stall_named_pair_run(run);
  } else {
    run = make_tensor_pair_run(seed, policy, on_drop);
    weak_core = run_internal::core(run);
    auto core = std::const_pointer_cast<runtime::RunCore>(weak_core.lock());
    require(core->graph_execution_ == nullptr, "unnamed fixture must run as one pipeline");
    require(run.try_push(seed), "warmup must be accepted");
    require_tensor_pair(run.pull_tensors(2000), 7);
    timing_lock = park_linear_input_worker(run, *core, seed);
  }

  // Linear: one free slot, so 11 is admitted and 12 overflows. Graph: the input is full, so
  // 900 overflows (DropIncoming stops there) and 901 replaces it under KeepLatest.
  const bool keep = policy == OverflowPolicy::KeepLatest;
  const bool result =
      graph ? run.try_push("in", make_bundle({900, 901})) : run.try_push(make_bundle({11, 12}));
  std::vector<std::int64_t> expected;
  if (graph)
    expected = keep ? std::vector<std::int64_t>{accepted - 1, 901, 900}
                    : std::vector<std::int64_t>{900, 20};
  else
    expected = keep ? std::vector<std::int64_t>{11, 12} : std::vector<std::int64_t>{12, 20};
  require(result == keep && nested_accepted == keep,
          "reentrant calls must not change the outer or nested admission result");
  require(dropped == expected, "the nested drop must be reported once, inside the outer callback");
  require(dropped_after_nested == (graph && keep ? 3U : 2U) &&
              run_internal::stats(run).inputs_dropped == dropped.size(),
          "each drop must be counted once");
  run.close();
}

// An input of a new size waits for a second one before the Run applies it, and is reported
// when the next input returns to the current size. A Run that executes as one pipeline counts
// the waiting input in input.dropped_frames; a graph-backed Run reports 0 there. Neither is an
// overflow drop.
void public_format_change_statistic(bool named) {
  using namespace simaai::neat;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.max_width = 96;
  input.max_height = 96;
  input.max_depth = 3;
  Graph graph;
  graph.add(named ? nodes::Input("in", input) : nodes::Input(input));
  graph.add(named ? nodes::Output("out", OutputOptions::EveryFrame(8))
                  : nodes::Output(OutputOptions::EveryFrame(8)));
  DropLog log;
  RunOptions options;
  options.preset = RunPreset::Balanced;
  options.on_input_drop = log.callback();
  Run run = graph.build(TensorList{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x10)},
                        options);
  require((run_internal::core(run)->graph_execution_ != nullptr) == named,
          "the fixture must run in the expected representation");
  const auto frame = [](int width, int height, int id) {
    Sample sample = tensor_to_sample(make_color_tensor(width, height, ImageSpec::PixelFormat::RGB,
                                                       static_cast<std::uint8_t>(id)));
    sample.frame_id = id;
    return sample;
  };
  const auto push = [&](const Sample& sample) {
    return named ? run.push("in", sample) : run.push(sample);
  };
  auto scope = run.start_measurement();
  require(push(frame(64, 48, 1)), "the first input must be accepted");
  require(push(frame(32, 24, 2)), "an input of a new size must be accepted");
  require(push(frame(64, 48, 3)), "an input of the current size must be accepted");
  for (int i = 0; i < 2; ++i)
    require((named ? run.pull("out", 3000) : run.pull(3000)).has_value(),
            "the inputs of the current size must be delivered");
  const MeasureReport report = scope.stop();
  const auto drops = log.snapshot();
  require(drops.size() == 1 && drops[0].reason == "pending_regime_cancelled" &&
              drops[0].frame_id == 2 && drops[0].width == 32 && drops[0].height == 24,
          "the cancelled input must be reported with its own identity");
  require(report.input.dropped_frames == (named ? 0U : 1U),
          "input.dropped_frames counts the waiting input only on a single-pipeline Run");
  require(report.counters.inputs_dropped == 0, "a format change is not an overflow drop");
  run.close();
}

// Rebuilds a pushed pair as the atomic TensorSet route does: the same tensors, frame and stream,
// without the caller's port_name.
struct PortlessRoute final : simaai::neat::pipeline_internal::InputRouteProcessor {
  void validate_images(const std::vector<cv::Mat>&, const char*) const override {}
  simaai::neat::Sample process_tensors(const simaai::neat::TensorList& inputs,
                                       const char*) const override {
    return simaai::neat::sample_from_tensors(inputs);
  }
  simaai::neat::Sample process_samples(const simaai::neat::Sample& inputs,
                                       const char*) const override {
    simaai::neat::Sample out = inputs.front();
    out.port_name.clear();
    return out;
  }
};

simaai::neat::Sample make_tensor_pair_from(int id, const char* port) {
  simaai::neat::Sample sample = make_tensor_pair(id);
  sample.port_name = port;
  return sample;
}

// A route that rebuilds the pushed Sample does not hide the caller's port_name: a drop reports
// the port the dropped input was pushed with, also when a later call evicts it.
void routed_drop_reports_caller_port(simaai::neat::OverflowPolicy policy, bool graph) {
  using namespace simaai::neat;
  const auto route = std::make_shared<PortlessRoute>();
  DropLog log;
  Run run;
  std::shared_ptr<runtime::RunCore> core;
  std::unique_lock<std::mutex> timing_lock;
  std::int64_t waiting = 11;
  if (graph) {
    RunOptions options = named_pair_run_options(policy);
    options.on_input_drop = log.callback();
    run = build_stalled_named_pair_run(options);
    core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
    auto& plan = core->graph_execution().plan;
    auto& segment = plan.pipeline_segments.at(plan.named_inputs.at("in").segment);
    if (!segment.boundary_hints)
      segment.boundary_hints.emplace();
    segment.boundary_hints->input_route_processor = route;
    waiting = 0;
    while (waiting < 128 && run.push("in", make_tensor_pair_from(waiting, "sensor-A")))
      ++waiting;
    require(waiting > 0 && waiting < 128, "blocking push must time out on a full graph input");
    --waiting;
  } else {
    const Sample seed = make_tensor_pair(7);
    run = make_tensor_pair_run(seed, policy, log.callback());
    core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
    core->pipeline.input_route_processor = route;
    require(run.try_push(seed), "warmup must be accepted");
    require_tensor_pair(run.pull_tensors(2000), 7);
    timing_lock = park_linear_input_worker(run, *core, seed);
    require(run.try_push(make_tensor_pair_from(waiting, "sensor-A")),
            "the first routed input must be queued");
  }

  const bool keep = policy == OverflowPolicy::KeepLatest;
  const Sample incoming = make_tensor_pair_from(900, "sensor-B");
  require((graph ? run.try_push("in", incoming) : run.try_push(incoming)) == keep,
          "try_push must apply the configured policy to a routed input");
  const auto drops = log.snapshot();
  require(drops.size() == 1 && drops.front().reason == overflow_reason(policy),
          "the routed overflow must be reported once");
  // KeepLatest evicts the waiting input pushed with sensor-A; DropIncoming refuses sensor-B's.
  require(drops.front().frame_id == (keep ? waiting : 900) &&
              drops.front().stream_id == "stream0" &&
              drops.front().port_name == (keep ? "sensor-A" : "sensor-B"),
          "a routed drop must report the port its input was pushed with");
  if (!graph) {
    std::lock_guard queue_lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1 &&
                core->pipeline.in_queue.front().msg.port_name.empty(),
            "the routed handoff itself must stay without a port");
    core->pipeline.in_queue.clear();
  }
  run.close_input();
  if (timing_lock.owns_lock())
    timing_lock.unlock();
  run.close();
}

} // namespace

RUN_TEST("unit_run_overflow_policy_parity_test", ([] {
           using namespace simaai::neat;

           require_policy_parity(OverflowPolicy::Block, true, false);
           require_policy_parity(OverflowPolicy::DropIncoming, true, true);
           require_policy_parity(OverflowPolicy::KeepLatest, false, true);
           for (auto policy :
                {OverflowPolicy::Block, OverflowPolicy::DropIncoming, OverflowPolicy::KeepLatest}) {
             named_input_backpressure(policy, Topology::Linear);
             named_input_backpressure(policy, Topology::QueuedFanout);
             if (policy == OverflowPolicy::KeepLatest)
               named_input_backpressure(policy, Topology::DirectFanout);
             for (bool tensor_list : {false, true}) {
               runner_try_push_preserves_policy_and_ownership(policy, tensor_list);
             }
             linear_bundle_reports_after_admission(policy);
             if (policy != OverflowPolicy::Block) {
               linear_bundle_callback_closes_run(policy, false);
               linear_bundle_callback_closes_run(policy, true);
               graph_bundle_callback_closes_run(policy, false);
               graph_bundle_callback_closes_run(policy, true);
               callback_reenters_run(policy, false);
               callback_reenters_run(policy, true);
             }
           }
           public_format_change_statistic(false);
           public_format_change_statistic(true);
           linear_bundle_error_reports_dropped_prefix();
           graph_bundle_allocation_failure_reports_dropped_prefix();
           graph_keep_latest_failure_keeps_waiting_input();
           linear_keep_latest_returns_evicted_credit();
           linear_keep_latest_failure_keeps_waiting_input(true);
           linear_keep_latest_failure_keeps_waiting_input(false);
           for (auto policy : {OverflowPolicy::DropIncoming, OverflowPolicy::KeepLatest}) {
             routed_drop_reports_caller_port(policy, false);
             routed_drop_reports_caller_port(policy, true);
           }
           runner_rejects_extra_tensor_inputs();
         }));
