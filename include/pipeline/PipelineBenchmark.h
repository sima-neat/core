/**
 * @file
 * @ingroup diagnostics
 * @brief Benchmark an application pipeline of connected models and CPU steps end to end.
 */
#pragma once

#include "model/Model.h"
#include "pipeline/GraphOptions.h"

#include <functional>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief One step of an application pipeline: a model run, CPU work between two models, or
 * postprocessing.
 *
 * `run` takes one item and returns exactly one item, which becomes the next stage's input. The
 * last stage's return value is the final result.
 */
struct PipelineStage {
  std::string name;                  ///< Row label in `BenchmarkReport::pipeline_stages`; unique.
  std::function<Sample(Sample)> run; ///< Called once for every input, in input order.
};

/**
 * @brief Inputs and measurement options for `benchmark_pipeline()`.
 *
 * Both passes replay `sequences` from the start: each sequence in order, then the next, and after
 * the last sequence the first again. Each pass discards its first `warmup_samples` results and
 * then measures until it has at least `num_samples` results and `min_duration_ms` has elapsed.
 */
struct PipelineBenchmarkOptions {
  int num_samples = 100;       ///< Minimum measured results in each pass; must be > 0.
  int min_duration_ms = 10000; ///< Minimum length of each measured pass; must be >= 0.
  int warmup_samples = 100;    ///< Results discarded at the start of each pass; must be >= 0.
  /// Recorded inputs, one inner list per sequence; required, and no sequence may be empty. A
  /// stateless pipeline uses one sequence. Inputs are replayed without copying their data, so a
  /// stage must not modify its input in place.
  std::vector<std::vector<Sample>> sequences;
  /// Optional. Puts the stages' state back to its start. Runs on the calling thread before each
  /// pass and before the first input of every sequence, with no input in flight.
  std::function<void()> reset;
  /// Optional. Runs once on the calling thread when the throughput pass fails, before the stage
  /// threads are joined. Release waiting stages here. `Model::Runner::close_input()` makes a
  /// waiting `push()` return false, and a waiting `pull()` return once the inputs already pushed
  /// are done. A `pull()` that waits for output buffers the application still holds ends only at
  /// its timeout. For the `Run` of a `Graph`, `Run::stop()` ends both. A stage that never returns
  /// cannot be interrupted, so give every `pull()` and `run()` a timeout. `push()` takes no
  /// timeout: on a `Model::Runner` it can wait without limit, on the `Run` of a `Graph` it can time
  /// out and return false. A pipeline with a `push()` stage needs `cancel`.
  std::function<void()> cancel;
};

/**
 * @brief Measure latency and throughput of `stages` over `options.sequences`.
 *
 * The latency pass calls every stage on the calling thread with one input in flight. Latency runs
 * from just before the first stage to just after the last stage returns. `pipeline_stages` gives
 * the time inside each stage for the same results; the stage means add up to `latency_ms`.
 *
 * The throughput pass runs each stage on its own thread, one call at a time, with up to four
 * finished items waiting for the next stage, plus the one result that a stage holds while it waits
 * for room, so stages work on different inputs at once. Over a long window, `fps` cannot stay above
 * one result per call of the slowest stage. A short window can read higher, because inputs that
 * were already partly processed when it opened also finish in it. A stage that calls
 * `Runner::run()` keeps one input in the model. A `push()` stage followed by a `pull()` stage keeps
 * up to six with the default `RunOptions::queue_depth`. With a smaller one, or when stages pass on
 * the runner's own output buffers, fewer fit and `fps` can read low. `fps` counts each final result
 * once, from the last warm-up result (without warm-up, from the first input) to the result that
 * completes the pass. Inputs still in the pipeline then are finished but not counted, so every
 * stage is called once for every input. A stage must throw when `push()` returns false or `pull()`
 * times out, because every returned item counts as a result. Board telemetry and power cover the
 * same window. With `reset` set, the pass waits for the pipeline to empty before each new sequence,
 * and that time counts in the window.
 *
 * Prints no summary. A stage exception ends the benchmark and is rethrown after every thread has
 * joined. Throws `NeatError` (`misconfig.option_out_of_range`) before any stage runs when there
 * are no stages, a stage name is empty or repeated, a stage has no `run`, there is no sequence or
 * an empty one, or a count is out of range.
 */
BenchmarkReport benchmark_pipeline(const std::vector<PipelineStage>& stages,
                                   const PipelineBenchmarkOptions& options);

} // namespace simaai::neat
