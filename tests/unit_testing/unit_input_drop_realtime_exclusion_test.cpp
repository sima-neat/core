#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;

template <typename Predicate>
bool wait_until(Predicate&& predicate,
                std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

// The run_core of the segment a realtime link feeds.
std::shared_ptr<runtime::RunCore> linked_segment_core(const runtime::RunCore& core) {
  for (const auto& pipe : core.graph_execution_->pipelines) {
    if (pipe && !pipe->seg.input_edges.empty() && pipe->run_core)
      return pipe->run_core;
  }
  return nullptr;
}

// A realtime link forwards into its target segment without waiting, so a stalled target drops
// inputs inside the graph. Two sources linked into one Queue make that Queue its own pipeline
// segment, with its own input queue. Its losses stay in that segment's own counter and are not
// reported to on_input_drop, although the segment inherits the callback: only public try_push
// admission is.
void internal_overflow_is_not_reported(OverflowPolicy policy) {
  const Tensor seed = make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x37);
  Graph source("image");
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  source.add(nodes::Input("image", input));
  Graph other("other");
  other.add(nodes::Input("other", input));
  Graph output("output");
  output.add(nodes::Queue(QueueOptions{.max_buffers = 1}));
  output.add(nodes::Output("output", OutputOptions::EveryFrame(8)));
  GraphLinkOptions link;
  link.policy = GraphLinkPolicy::RealtimeLatestByStream;
  Graph graph;
  graph.connect(source, output, link);
  graph.connect(other, output, link);

  std::mutex drops_mu;
  std::vector<InputDropInfo> drops;
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  options.on_input_drop = [&](const InputDropInfo& info) {
    std::lock_guard lock(drops_mu);
    drops.push_back(info);
  };
  Run run = graph.build(options);
  const auto core = run_internal::core(run);
  require(core && core->graph_execution_ && !core->graph_execution_->realtime_links.empty(),
          "the graph must forward through a realtime link");
  require(run.push("image", TensorList{seed}), "the warmup input must be accepted");
  require(run.pull("output", 3000).has_value(), "the warmup output must be delivered");
  const auto target = linked_segment_core(*core);
  require(target && target->pipeline.supports_pull, "the realtime link target must be built");
  require(static_cast<bool>(target->opt.on_input_drop),
          "the realtime link target must inherit the on_input_drop callback");

  {
    // Park the target's input worker after it takes the next input.
    std::unique_lock park(target->latency_mu);
    for (std::uint8_t i = 0; i < 16 && target->inputs_dropped.load() == 0; ++i) {
      const Tensor frame =
          make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, static_cast<std::uint8_t>(i + 1));
      require(run.push("image", TensorList{frame}), "a blocking public push must be accepted");
      // The first input is taken by the parked worker; later ones wait in its queue. This only
      // paces the loop: the barrier is the drop check after it.
      (void)wait_until(
          [&] {
            std::lock_guard lock(target->pipeline.in_mu);
            return !target->pipeline.in_queue.empty() || target->inputs_dropped.load() > 0;
          },
          std::chrono::milliseconds(200));
    }
    require(wait_until([&] { return target->inputs_dropped.load() > 0; }),
            "the stalled realtime target must drop an input");
    {
      std::lock_guard lock(drops_mu);
      require(drops.empty(), "an internal realtime drop must not be reported to on_input_drop");
      require(core->inputs_dropped.load() == 0,
              "an internal realtime drop must not count as a public input drop");
    }
    // try_push on the same Run, still stalled, until its public input overflows: each public
    // drop is counted and reported once, and nothing the realtime link drops is.
    for (std::uint8_t i = 0; i < 255 && core->inputs_dropped.load() == 0; ++i) {
      const Tensor frame = make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, i);
      (void)run.try_push("image", TensorList{frame});
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(core->inputs_dropped.load() > 0, "the stalled public input must overflow");
    std::lock_guard lock(drops_mu);
    require(drops.size() == core->inputs_dropped.load(),
            "every public drop must be reported once, and no internal one");
    for (const auto& drop : drops)
      require(drop.reason == (policy == OverflowPolicy::KeepLatest ? "overflow_keep_latest"
                                                                   : "overflow_drop_incoming"),
              "a public drop must carry its overflow reason");
  }
  run.close();
}

} // namespace

RUN_TEST("unit_input_drop_realtime_exclusion_test", [] {
  internal_overflow_is_not_reported(OverflowPolicy::DropIncoming);
  internal_overflow_is_not_reported(OverflowPolicy::KeepLatest);
});
