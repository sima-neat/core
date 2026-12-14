// RunOptions::queue_depth = -1 selects the preset's depth; a depth the caller sets is kept for
// every preset, including the preset defaults themselves.
#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/runtime/RunCore.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <limits>
#include <string>
#include <vector>

namespace {

using simaai::neat::RunMode;
using simaai::neat::RunOptions;
using simaai::neat::RunPreset;

RunOptions run_options(RunPreset preset, int queue_depth) {
  RunOptions opt;
  opt.preset = preset;
  opt.queue_depth = queue_depth;
  return opt;
}

int built_queue_depth(RunPreset preset, int queue_depth, RunMode mode = RunMode::Async) {
  using namespace simaai::neat;
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::BGR;
  in.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input(in));
  graph.add(nodes::Output());
  const std::vector<cv::Mat> inputs{cv::Mat(16, 16, CV_8UC3, cv::Scalar::all(0))};
  const auto options = run_options(preset, queue_depth);
  Run run = mode == RunMode::Async ? graph.build(inputs, options)
                                   : graph.build_seeded_internal(inputs, mode, options);
  const int built = run_internal::core(run)->opt.queue_depth;
  run.close();
  return built;
}

} // namespace

RUN_TEST("unit_run_queue_depth_preset_test", [] {
  using namespace simaai::neat;
  require(RunOptions{}.queue_depth == -1, "RunOptions::queue_depth must default to -1");

  struct PresetDepth {
    RunPreset preset;
    int depth;
    const char* name;
  };
  for (const PresetDepth p : {PresetDepth{RunPreset::Realtime, 2, "Realtime"},
                              PresetDepth{RunPreset::Balanced, 4, "Balanced"},
                              PresetDepth{RunPreset::Reliable, 8, "Reliable"}}) {
    auto direct = runtime::RunCore::start_single_pipeline(InputStream{}, run_options(p.preset, -1),
                                                          InputStreamOptions{}, RunMode::Async);
    require(direct->opt.queue_depth == p.depth,
            "an unresolved preset must not start with unbounded queues");
    direct->close();
    auto sync = runtime::RunCore::start_single_pipeline(InputStream{}, run_options(p.preset, -1),
                                                        InputStreamOptions{}, RunMode::Sync);
    require(sync->opt.queue_depth == 1,
            "a synchronous direct start must resolve an unset depth to 1");
    sync->close();
    require(runtime::graph_runtime_options_from_run_options(run_options(p.preset, -1)).edge_queue ==
                static_cast<std::size_t>(p.depth),
            "an unset edge queue must follow the preset");
    for (const int requested : {-1, 0, 2, 4, 5}) {
      const int expected = requested < 0 ? p.depth : requested;
      const std::string where =
          std::string(p.name) + " queue_depth=" + std::to_string(requested) + ": ";
      require(session_build_resolve_build_opt(RunMode::Async, run_options(p.preset, requested))
                      .queue_depth == expected,
              where + "async resolution must give " + std::to_string(expected));
      require(built_queue_depth(p.preset, requested) == expected,
              where + "built Run must use " + std::to_string(expected));
    }
    require(session_build_make_stream_options(run_options(p.preset, -1), RunMode::Async)
                    .appsink_max_buffers == p.depth,
            std::string(p.name) + ": unset depth must size the output queue from the preset");
    RunOptions async_loan = run_options(p.preset, -1);
    async_loan.output_memory = OutputMemory::ZeroCopy;
    require(
        session_build_make_stream_options(async_loan, RunMode::Async).holder_loan_sample_window ==
            p.depth + 2,
        std::string(p.name) + ": async graph gate must follow the preset");
    RunOptions sync_loan = run_options(p.preset, -1);
    sync_loan.output_memory = OutputMemory::ZeroCopy;
    require(session_build_make_stream_options(sync_loan, RunMode::Sync).holder_loan_sample_window ==
                6,
            std::string(p.name) + ": unset depth must keep a synchronous loan window of 6");
    const auto sync_depth = [&](int requested) {
      return session_build_resolve_build_opt(RunMode::Sync, run_options(p.preset, requested))
          .queue_depth;
    };
    require(sync_depth(-1) == 1,
            std::string(p.name) + ": unset depth must give 1 in a synchronous run");
    require(sync_depth(0) == 0, "zero must keep synchronous queues unbounded");
    require(built_queue_depth(p.preset, 4, RunMode::Sync) == 4, "built sync Run lost depth 4");
    require(runtime::graph_runtime_options_from_run_options(run_options(p.preset, 4)).edge_queue ==
                4,
            "explicit graph edge depth must override the preset");
    require(sync_depth(4) == 4,
            std::string(p.name) + ": queue_depth=4 must be kept in a synchronous run");
  }

  RunOptions large = run_options(RunPreset::Reliable, std::numeric_limits<int>::max());
  large.output_memory = OutputMemory::ZeroCopy;
  require(session_build_make_stream_options(large, RunMode::Async).holder_loan_sample_window ==
              std::numeric_limits<int>::max(),
          "loan window must not overflow at the largest queue depth");

  auto stream = session_build_make_stream_options(large, RunMode::Async);
  stream.holder_loan_per_sample_arity = 2;
  stream.update_holder_loan_credits();
  require(stream.holder_loan_credits == std::numeric_limits<int>::max() - 1,
          "large queues must reserve whole samples without overflowing the credit count");

  bool direct_threw = false;
  try {
    (void)runtime::RunCore::start_single_pipeline(
        InputStream{}, run_options(RunPreset::Balanced, -2), InputStreamOptions{}, RunMode::Async);
  } catch (const NeatError& e) {
    direct_threw = e.report().error_code == error_codes::kOptionOutOfRange;
  }
  require(direct_threw, "a direct start must refuse depth -2 with misconfig.option_out_of_range");

  bool threw = false;
  try {
    (void)session_build_resolve_build_opt(RunMode::Async, run_options(RunPreset::Balanced, -2));
  } catch (const NeatError& e) {
    threw = true;
    require(e.report().error_code == error_codes::kOptionOutOfRange,
            "queue_depth=-2 must be misconfig.option_out_of_range");
    require_contains(std::string(e.what()), "-2", "error must include the rejected depth");
    require_contains(std::string(e.what()), "RunOptions.queue_depth",
                     "queue_depth=-2 error must name the field");
  }
  require(threw, "queue_depth=-2 must be refused");
});
