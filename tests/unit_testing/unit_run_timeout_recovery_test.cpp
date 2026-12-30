#include "graph/nodes/LambdaStage.h"
#include "graph/nodes/Map.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/StageRunCache.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr int kShortTimeoutMs = 100;
constexpr int kLongTimeoutMs = 3000;

Tensor input(uint8_t value) {
  return make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, value);
}

Run build_test_run(const std::string& stage = "identity sleep-time=500000", bool preflight = false,
                   RunMode mode = RunMode::Async) {
  InputOptions input_opt;
  input_opt.payload_type = PayloadType::Image;
  input_opt.format = FormatTag::RGB;
  input_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input_opt.max_width = 96;
  input_opt.max_height = 96;
  input_opt.max_depth = 3;
  GraphOptions options;
  options.element_name_suffix = "_recovery";
  Graph graph(options);
  graph.add(nodes::Input(input_opt));
  graph.custom(stage);
  graph.add(nodes::Output(OutputOptions::EveryFrame()));
  RunOptions opt;
  opt.output_memory = OutputMemory::Owned;
  opt.startup_preflight = preflight;
  if (mode == RunMode::Sync) {
    opt.advanced.sync_num_buffers_override = 1;
    return graph.build_seeded_internal(TensorList{input(0x11)}, mode, opt);
  }
  return graph.build(TensorList{input(0x11)}, opt);
}

struct BundleRoute final : pipeline_internal::InputRouteProcessor {
  void validate_images(const std::vector<cv::Mat>&, const char*) const override {}
  Sample process_tensors(const TensorList& inputs, const char*) const override {
    return sample_from_tensors(inputs);
  }
  Sample process_samples(const Sample& inputs, const char*) const override {
    return inputs.front();
  }
};

Run build_routed_graph() {
  Graph graph;
  graph.add(nodes::Input("image"));
  graph.add(nodes::Output("out", OutputOptions::EveryFrame()));
  RunOptions opt;
  opt.output_memory = OutputMemory::Owned;
  opt.startup_preflight = false;
  Run run = graph.build(TensorList{input(0x11)}, opt);
  auto core = run_internal::core(run);
  require(core && core->graph_execution_, "expected a named graph runtime");
  auto& plan = core->graph_execution().plan;
  require(plan.default_input.has_value(), "expected a default graph input");
  auto& segment = plan.pipeline_segments.at(plan.default_input->segment);
  segment.boundary_hints.emplace().input_route_processor = std::make_shared<BundleRoute>();
  return run;
}

Run build_named_graph(const std::string& stage) {
  GraphOptions options;
  options.element_name_suffix = "_named_recovery";
  Graph graph(options);
  graph.add(nodes::Input("image"));
  graph.custom(stage);
  graph.add(nodes::Output("out", OutputOptions::EveryFrame()));
  RunOptions opt;
  opt.output_memory = OutputMemory::Owned;
  opt.startup_preflight = false;
  return graph.build(TensorList{input(0x11)}, opt);
}

Run build_stage_graph(std::shared_ptr<graph::Node> stage, graph::nodes::SampleMapFn observe = {}) {
  Graph app;
  InputOptions opt;
  opt.payload_type = PayloadType::Tensor;
  const auto source = app.append_pipeline_vertex_for_internal_graph_(nodes::Input("in", opt));
  const auto workers = app.append_runtime_vertex_for_internal_graph_(std::move(stage));
  app.connect_runtime_port_for_internal_graph_(source, "out", workers, "in");
  auto tail = workers;
  if (observe) {
    tail = app.append_runtime_vertex_for_internal_graph_(
        graph::nodes::Map(std::move(observe), "observer"));
    app.connect_runtime_port_for_internal_graph_(workers, "out", tail, "in");
  }
  const auto sink = app.append_pipeline_vertex_for_internal_graph_(
      nodes::Output("out", OutputOptions::EveryFrame()));
  app.connect_runtime_port_for_internal_graph_(tail, "out", sink, "in");
  return app.build();
}

Run build_parallel_graph(int instances, graph::nodes::SampleMapFn worker,
                         graph::nodes::SampleMapFn observe = {}) {
  return build_stage_graph(
      graph::nodes::Map(std::move(worker), "workers", {.instances = instances}),
      std::move(observe));
}

int fill_input_queue(Run& run) {
  for (int accepted = 0; accepted < 1000; ++accepted) {
    if (run.try_push(TensorList{input(0x10)}))
      continue;
    // The graph can still be moving accepted inputs to its stage.
    std::this_thread::sleep_for(100ms);
    if (!run.try_push(TensorList{input(0x10)}))
      return accepted;
  }
  throw std::runtime_error("the input queue never filled");
}

template <typename Runner, typename Inputs>
void expect_run_failure(Runner& runner, const Inputs& inputs,
                        const std::string& expected = "status=Timeout",
                        int timeout_ms = kShortTimeoutMs) {
  try {
    (void)runner.run(inputs, timeout_ms);
  } catch (const std::exception& error) {
    require_contains(error.what(), expected, "run() failed with an unexpected error");
    return;
  }
  throw std::runtime_error("run() did not fail");
}

template <typename Runner> void expect_run_timeout(Runner& runner, uint8_t value) {
  expect_run_failure(runner, TensorList{input(value)});
}

void expect_payload(const TensorList& outputs, uint8_t value, const std::string& what) {
  require(outputs.size() == 1 &&
              outputs.front().copy_payload_bytes() == input(value).copy_payload_bytes(),
          what + " returned another input's output");
}

template <typename Runner> void expect_run_output(Runner& runner, uint8_t value) {
  expect_payload(runner.run(TensorList{input(value)}, kLongTimeoutMs), value, "run()");
}

using SyncCache =
    pipeline_internal::BoundedStageCache<int, pipeline_internal::CachedStageRun, std::hash<int>>;

void check_sync_retry(pipeline_internal::CachedStageRun& first,
                      pipeline_internal::CachedStageRun& retry, int& builds) {
  const auto submit = [&](pipeline_internal::CachedStageRun& entry, uint8_t value, int timeout) {
    const Sample inputs{sample_from_tensors(TensorList{input(value)})};
    return entry.run(inputs, timeout, [&] {
      return build_test_run(++builds == 1 ? "identity sleep-time=500000" : "identity", false,
                            RunMode::Sync);
    });
  };
  try {
    (void)submit(first, 0x40, kShortTimeoutMs);
    throw std::runtime_error("delayed Sync input did not time out");
  } catch (const std::exception& error) {
    require_contains(error.what(), "status=Timeout", "unexpected Sync failure");
  }
  std::this_thread::sleep_for(600ms);
  for (uint8_t value : {0x80, 0xc0}) {
    const auto output = submit(retry, value, kLongTimeoutMs);
    require(output.size() == 1, "expected one output from cached Sync run");
    expect_payload(tensors_from_sample(output.front()), value, "cached Sync retry");
  }
  require(builds == 2, "expected only the timed-out Sync run to be replaced");
}

void expect_no_output(Run& run) {
  require(!run.pull(0).has_value(), "A late output was left queued");
}

void expect_caller_sequence_refused_before_submit(Run& run, const Sample& retry) {
  auto core = run_internal::core(run);
  const auto enqueued = core->inputs_enqueued.load();
  const auto require_counters = [&](std::uint64_t submitted, std::uint64_t owed,
                                    const std::string& what) {
    require(core->inputs_enqueued.load() - enqueued == submitted &&
                core->run_outputs_owed.load() == owed,
            what);
  };
  expect_run_timeout(run, 0x40);
  require_counters(1, 1, "the timed-out input must be owed");
  expect_run_failure(run, retry, "cannot correlate", 500);
  require_counters(1, 1, "a refused retry must not submit its input");
  const auto late = run.pull(kLongTimeoutMs);
  require(late.has_value(), "pull() failed to drain the timed-out input");
  expect_payload(tensors_from_sample(*late), 0x40, "pull()");
  require_counters(1, 0, "draining the late output must settle it");
  expect_payload(tensors_from_sample(run.run(retry, kLongTimeoutMs)), 0x80, "retry after drain");
  require_counters(2, 0, "the retry must be submitted once");
  expect_no_output(run);
}

} // namespace

RUN_TEST("unit_run_timeout_recovery_test", [] {
  {
    std::cerr << "case: stage cache caller already holds the entry when another times out\n";
    using Entry = pipeline_internal::CachedStageRun;
    SyncCache cache(1);
    int builds = 0;
    const auto build = [&] {
      ++builds;
      return std::make_shared<Entry>(
          build_test_run("identity sleep-time=500000", false, RunMode::Sync));
    };
    auto first = cache.get_or_build(1, build);
    auto retry = cache.get_or_build(1, build);
    require(first == retry, "same stage must share the cached entry");
    check_sync_retry(*first, *retry, builds);
  }
  {
    std::cerr << "case: lazily built ingress branch retries with a fresh Sync run\n";
    pipeline_internal::CachedStageRun branch;
    int builds = 0;
    check_sync_retry(branch, branch, builds);
  }
  {
    std::cerr << "case: a routed bundle is one submitted sample\n";
    Run run = build_routed_graph();
    const auto bundle = make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                            sample_from_tensors(TensorList{input(0x50)})});
    expect_payload(tensors_from_sample(run.run(bundle, kLongTimeoutMs)), 0x40, "routed run()");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: KeepLatest evicted an accepted input before sequence assignment\n";
    auto core = std::make_shared<runtime::RunCore>();
    core->pipeline.supports_pull = true;
    core->opt.overflow_policy = OverflowPolicy::KeepLatest;
    core->inputs_enqueued = 3;
    core->inputs_dropped = 1;
    core->run_outputs_owed = 1;
    Sample current = sample_from_tensors(TensorList{input(0x80)});
    current.input_seq = 1;
    core->pipeline.out_queue.push_back(std::move(current));
    Sample result;
    PullError error;
    require(core->pull_impl(0, result, &error, true, false, 1) == PullStatus::Ok,
            "retry was discarded after an ingress eviction");
    expect_payload(tensors_from_sample(result), 0x80, "KeepLatest recovery");
  }
  {
    std::cerr << "case: a filter drops one input and accepts the next\n";
    Run run = build_test_run("valve name=gate drop=true");
    expect_run_timeout(run, 0x40);
    auto core = run_internal::core(run);
    GstElement* gate =
        gst_bin_get_by_name(GST_BIN(core->pipeline.stream.pipeline_handle()), "gate_recovery");
    require(gate != nullptr, "missing valve");
    g_object_set(gate, "drop", FALSE, nullptr);
    gst_object_unref(gate);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: named graph ingress recovers across a dropped input\n";
    Run run = build_named_graph("valve name=gate drop=true");
    expect_run_timeout(run, 0x40);
    auto core = run_internal::core(run);
    require(core->graph_execution_ != nullptr, "expected a named graph runtime");
    GstElement* gate = nullptr;
    for (auto& segment : core->graph_execution_->pipelines) {
      if (!segment)
        continue;
      std::shared_ptr<runtime::RunCore> child;
      {
        std::lock_guard<std::mutex> lock(segment->transport.mu);
        child = segment->run_core;
      }
      GstElement* pipeline = child ? child->pipeline.stream.acquire_pipeline_ref() : nullptr;
      if (!pipeline)
        continue;
      gate = gst_bin_get_by_name(GST_BIN(pipeline), "gate_named_recovery");
      gst_object_unref(pipeline);
      if (gate)
        break;
    }
    require(gate != nullptr, "missing named graph valve");
    g_object_set(gate, "drop", FALSE, nullptr);
    gst_object_unref(gate);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: one stage buffers A and emits B before A\n";
    auto reorder = [first = std::optional<Sample>{}](graph::StageMsg&& msg,
                                                     std::vector<graph::StageOutMsg>& out,
                                                     const graph::StagePorts& ports) mutable {
      if (msg.sample.orig_input_seq == 0) {
        first = std::move(msg.sample);
        return;
      }
      out.push_back({ports.only_output(), std::move(msg.sample)});
      if (first) {
        out.push_back({ports.only_output(), std::move(*first)});
        first.reset();
      }
    };
    Run run = build_stage_graph(
        graph::nodes::LambdaStageNode("Reorder", {"in"}, {"out"}, std::move(reorder)));
    expect_run_timeout(run, 0x40);
    expect_run_output(run, 0x80);
    expect_run_output(run, 0xc0);
    require(run_internal::core(run)->stats().outputs_dropped == 1,
            "the buffered output must be discarded exactly once");
    expect_no_output(run);
  }
  {
    std::cerr << "case: a linear stage emits C and B before the timed-out A\n";
    std::vector<std::shared_ptr<GstBuffer>> held;
    Run run = build_test_run("identity name=delay");
    auto core = run_internal::core(run);
    GstElement* delay =
        gst_bin_get_by_name(GST_BIN(core->pipeline.stream.pipeline_handle()), "delay_recovery");
    require(delay != nullptr, "missing identity");
    GstPad* pad = gst_element_get_static_pad(delay, "sink");
    // Simulate a custom element that returns three intact buffers in reverse order.
    gst_pad_add_probe(
        pad, GST_PAD_PROBE_TYPE_BUFFER,
        [](GstPad* sink, GstPadProbeInfo* info, gpointer data) {
          auto& pending = *static_cast<decltype(held)*>(data);
          if (pending.size() == 3)
            return GST_PAD_PROBE_REMOVE;
          pending.emplace_back(gst_buffer_ref(GST_PAD_PROBE_INFO_BUFFER(info)), gst_buffer_unref);
          if (pending.size() == 3) {
            GstPad* src = gst_element_get_static_pad(GST_PAD_PARENT(sink), "src");
            for (auto it = pending.rbegin(); it != pending.rend(); ++it)
              gst_pad_push(src, gst_buffer_ref(it->get()));
            gst_object_unref(src);
          }
          return GST_PAD_PROBE_DROP;
        },
        &held, nullptr);
    gst_object_unref(pad);
    gst_object_unref(delay);
    expect_run_timeout(run, 0x40);
    const auto retry = make_bundle_sample({sample_from_tensors(TensorList{input(0x80)}),
                                           sample_from_tensors(TensorList{input(0xc0)})});
    const auto outputs = run.run(retry, kLongTimeoutMs);
    require(outputs.size() == 2, "linear retry must deliver both current results");
    expect_payload(tensors_from_sample(outputs.front()), 0xc0, "linear batch C");
    expect_payload(tensors_from_sample(outputs[1]), 0x80, "linear batch B");
    expect_run_output(run, 0xe0);
    require(core->stats().outputs_dropped == 1, "only A may be discarded");
    expect_no_output(run);
  }
  {
    std::cerr << "case: a second stage worker finishes the retry before the timed-out input\n";
    std::promise<void> entered;
    std::promise<void> release;
    Run run = build_parallel_graph(2, [&entered, gate = release.get_future().share()](Sample& msg) {
      if (msg.orig_input_seq == 0) {
        entered.set_value();
        if (gate.wait_for(10s) != std::future_status::ready)
          throw std::runtime_error("timed-out worker was never released");
      }
    });
    try {
      expect_run_timeout(run, 0x40);
      require(entered.get_future().wait_for(3s) == std::future_status::ready,
              "first input never reached the held worker");
      expect_run_output(run, 0x80);
    } catch (...) {
      release.set_value();
      throw;
    }
    release.set_value();
    // Round-robin dispatch puts C behind A on the same worker.
    expect_run_output(run, 0xc0);
    require(run_internal::core(run)->stats().outputs_dropped == 1,
            "the late output from the first worker must be counted once");
    expect_no_output(run);
  }
  {
    std::cerr << "case: parallel batch retry finishes C before late A and current B\n";
    std::promise<void> release_a;
    std::promise<void> release_b;
    Run run = build_parallel_graph(
        3,
        [a = release_a.get_future().share(), b = release_b.get_future().share()](Sample& msg) {
          if (msg.orig_input_seq == 0 && a.wait_for(5s) != std::future_status::ready)
            throw std::runtime_error("A waited too long for C");
          if (msg.orig_input_seq == 1 && b.wait_for(5s) != std::future_status::ready)
            throw std::runtime_error("B waited too long for A");
        },
        [&](Sample& msg) {
          // This single worker forwards each result before it can receive the next one.
          if (msg.orig_input_seq == 2)
            release_a.set_value();
          if (msg.orig_input_seq == 0)
            release_b.set_value();
        });
    expect_run_timeout(run, 0x40);
    const auto retry = make_bundle_sample({sample_from_tensors(TensorList{input(0x80)}),
                                           sample_from_tensors(TensorList{input(0xc0)})});
    const auto outputs = run.run(retry, kLongTimeoutMs);
    require(outputs.size() == 2, "batch retry must deliver two results");
    const bool c_first = outputs.front().orig_input_seq == 2;
    expect_payload(tensors_from_sample(outputs[c_first ? 1 : 0]), 0x80, "batch retry B");
    expect_payload(tensors_from_sample(outputs[c_first ? 0 : 1]), 0xc0, "batch retry C");
    require(run_internal::core(run)->stats().outputs_dropped == 1,
            "only the timed-out A may be discarded");
    expect_no_output(run);
  }
  {
    std::cerr << "case: named graph retry waits for its own output after a timeout\n";
    Run run = build_named_graph("identity sleep-time=500000");
    expect_run_timeout(run, 0x40);
    expect_payload(run.run(TensorList{input(0x80)}), 0x80, "named graph default-timeout retry");
    expect_no_output(run);
  }
  for (bool release_on_pull : {true, false}) {
    std::cerr << "case: late graph output with release_on_pull=" << release_on_pull << "\n";
    Run run = build_named_graph("identity sleep-time=500000");
    expect_run_timeout(run, 0x40);
    auto core = run_internal::core(run);
    const auto sink = core->graph_execution().plan.default_output.value().node;
    std::chrono::steady_clock::time_point stamp;
    auto queued = core->graph_pull_msg(sink, kLongTimeoutMs, &stamp);
    require(queued.has_value(), "missing late output");
    auto lane = pipeline_internal::make_realtime_frame_credit_lane(1);
    const auto id = pipeline_internal::next_realtime_frame_credit_namespace();
    require(lane->gate->try_acquire() &&
                pipeline_internal::register_realtime_frame_credit(id, "image", 1, lane),
            "could not register frame credit");
    pipeline_internal::attach_realtime_frame_credit_to_sample(queued->sample,
                                                              {id, "image", 1, -1, -1, true});
    queued->release_credits_on_pull = release_on_pull;
    require(core->graph_restore_reserved_sink_front(sink, std::move(*queued), stamp),
            "could not restore late output");
    expect_run_output(run, 0x80);
    const auto released = lane->released_by_output.load();
    pipeline_internal::release_all_registered_realtime_frame_credits(id, "test-cleanup");
    require(released == (release_on_pull ? 1U : 0U),
            "late discard must release only credits owned by the queue");
  }
  {
    std::cerr << "case: run() after a timed-out run()\n";
    Run run = build_test_run();
    expect_run_timeout(run, 0x40);
    expect_payload(run.run(TensorList{input(0x80)}), 0x80, "default run()");
    const auto stats = run_internal::core(run)->stats();
    require(stats.outputs_pulled == 1 && stats.outputs_dropped == 1,
            "recovery must count late output as dropped");
    expect_run_output(run, 0xc0);
    expect_no_output(run);
  }
  {
    std::cerr << "case: startup preflight consumes a sequence number\n";
    Run run = build_test_run("identity sleep-time=500000", true);
    expect_run_timeout(run, 0x40);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: caller sequences can retry after draining the late output\n";
    Run run = build_test_run();
    auto first = sample_from_tensors(TensorList{input(0x40)});
    first.input_seq = 1;
    expect_run_failure(run, first, "caller-supplied input sequences");
    const auto enqueued = run_internal::core(run)->inputs_enqueued.load();
    expect_run_failure(run, Sample{sample_from_tensors(TensorList{input(0x80)})}, "pull()");
    require(run_internal::core(run)->inputs_enqueued.load() == enqueued,
            "run() submitted another input before the late output was drained");
    const auto late = run.pull(kLongTimeoutMs);
    require(late.has_value(), "pull() failed to drain the timed-out input");
    expect_payload(tensors_from_sample(*late), 0x40, "pull()");
    auto retry = sample_from_tensors(TensorList{input(0x80)});
    retry.input_seq = 2;
    expect_payload(tensors_from_sample(run.run(retry, kLongTimeoutMs)), 0x80, "retry after drain");
    expect_no_output(run);
  }
  {
    std::cerr << "case: a caller-sequence retry is refused before it submits\n";
    auto retry = sample_from_tensors(TensorList{input(0x80)});
    retry.input_seq = 7;
    Run run = build_test_run();
    expect_caller_sequence_refused_before_submit(run, retry);
    Run graph = build_named_graph("identity sleep-time=500000");
    expect_caller_sequence_refused_before_submit(graph, retry);
    retry.input_seq = -1;
    retry.orig_input_seq = 7;
    Run origin = build_named_graph("identity sleep-time=500000");
    expect_caller_sequence_refused_before_submit(origin, retry);
  }
  {
    std::cerr << "case: a rejected caller-sequence push does not block recovery\n";
    std::promise<void> release;
    std::atomic<bool> delay_next{false};
    Run run = build_parallel_graph(1, [&, gate = release.get_future().share()](Sample&) {
      gate.wait_for(10s);
      if (delay_next.exchange(false))
        std::this_thread::sleep_for(500ms);
    });
    const int accepted = fill_input_queue(run);
    auto numbered = sample_from_tensors(TensorList{input(0x20)});
    numbered.input_seq = 7;
    require(!run.try_push(numbered), "the full queue must reject the caller-numbered input");
    release.set_value();
    for (int i = 0; i < accepted; ++i)
      require(run.pull(kLongTimeoutMs).has_value(), "an accepted input produced no output");
    delay_next = true;
    expect_run_timeout(run, 0x40);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: consecutive timeouts\n";
    Run run = build_test_run("identity name=delay");
    auto core = run_internal::core(run);
    GstElement* delay =
        gst_bin_get_by_name(GST_BIN(core->pipeline.stream.pipeline_handle()), "delay_recovery");
    require(delay != nullptr, "missing identity");
    GstPad* pad = gst_element_get_static_pad(delay, "sink");
    gst_object_unref(delay);
    require(pad != nullptr, "missing identity sink");
    const auto probe = gst_pad_add_probe(
        pad, static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BLOCK | GST_PAD_PROBE_TYPE_BUFFER),
        [](GstPad*, GstPadProbeInfo*, gpointer) { return GST_PAD_PROBE_OK; }, nullptr, nullptr);
    require(probe != 0, "could not hold the first output through the retries");
    try {
      expect_run_timeout(run, 0x40);
      expect_run_failure(run, TensorList{input(0x50)}, "retry with a longer timeout");
      expect_run_timeout(run, 0x60);
    } catch (...) {
      gst_pad_remove_probe(pad, probe);
      gst_object_unref(pad);
      throw;
    }
    gst_pad_remove_probe(pad, probe);
    gst_object_unref(pad);
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: a late output already queued before retry\n";
    Run run = build_test_run();
    expect_run_timeout(run, 0x40);
    std::this_thread::sleep_for(600ms);
    expect_run_output(run, 0x80);
    require(run_internal::core(run)->stats().outputs_dropped == 1, "late output was not dropped");
    expect_no_output(run);
  }
  {
    std::cerr << "case: pull() takes the late output\n";
    Run run = build_test_run();
    expect_run_timeout(run, 0x40);
    const auto late = run.pull(kLongTimeoutMs);
    require(late.has_value(), "pull() did not return the late output");
    expect_payload(tensors_from_sample(*late), 0x40, "pull()");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: run() after a timed-out multi-sample run()\n";
    Run run = build_test_run();
    expect_run_failure(run, make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                                sample_from_tensors(TensorList{input(0x50)})}));
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: timeout after the first output of a two-sample run\n";
    int seen = 0;
    Run run = build_test_run("identity name=delay");
    auto core = run_internal::core(run);
    GstElement* delay =
        gst_bin_get_by_name(GST_BIN(core->pipeline.stream.pipeline_handle()), "delay_recovery");
    require(delay != nullptr, "missing identity");
    GstPad* pad = gst_element_get_static_pad(delay, "sink");
    gst_pad_add_probe(
        pad, GST_PAD_PROBE_TYPE_BUFFER,
        [](GstPad*, GstPadProbeInfo*, gpointer data) {
          if (++*static_cast<int*>(data) == 2) {
            std::this_thread::sleep_for(500ms);
            return GST_PAD_PROBE_REMOVE;
          }
          return GST_PAD_PROBE_OK;
        },
        &seen, nullptr);
    gst_object_unref(pad);
    gst_object_unref(delay);
    expect_run_failure(run, make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                                sample_from_tensors(TensorList{input(0x50)})}));
    require(core->stats().outputs_pulled == 1, "the first bundle item must arrive");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: run() after a multi-sample run() refused a later sample\n";
    Run run = build_test_run();
    const Tensor too_wide = make_color_tensor(128, 48, ImageSpec::PixelFormat::RGB, 0x50);
    expect_run_failure(run,
                       make_bundle_sample({sample_from_tensors(TensorList{input(0x40)}),
                                           sample_from_tensors(TensorList{too_wide})}),
                       "misconfig.");
    expect_run_output(run, 0x80);
    expect_no_output(run);
  }
  {
    std::cerr << "case: Model::Runner::run() after a timeout\n";
    Model::Runner runner(build_test_run());
    expect_run_timeout(runner, 0x40);
    expect_run_output(runner, 0x80);
    expect_run_output(runner, 0xc0);
  }
});
