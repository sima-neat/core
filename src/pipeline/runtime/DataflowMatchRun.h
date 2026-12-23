#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A graph's matches by capture time (OutputOptions::match_within) on the Dataflow backend: one
// Session per group of matches that have an Input in common (DataflowMatchedConfig).
//
//   Input ───────── Feed ─ queue_depth ─┐   ┌───────────┐ Set ┌ max_buffers deep, ─────┐
//   Input ───────── Feed ─ queue_depth ─┼─> │ TimeMatch ├────>│ one queue per Output:  ├─> Fetch
//   Input, reused ─ Feed ─ queue_depth ─┘   └───────────┘     └ its oldest goes (drop), ┘
//                                                              or the match waits
//
// An Input's own Outputs are links of the same Feed. The Inputs' ports push into the Session
// (DataflowInputPort::bind_shared); the Run pulls the Sets (DataflowRun.cpp) and stops it.

#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/runtime/DataflowInputPort.h"

#include <atomic>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowMatchRun {
  // A match of the Session, as its pulls read it.
  struct Match {
    const DataflowMatchConfig* config = nullptr;
    std::uint32_t op = 0;                                  ///< its TimeMatch
    std::shared_ptr<const std::vector<std::string>> names; ///< its branches'
    std::vector<const DataflowInputPort::Bound*> bound; ///< per branch: what its Input is bound to
  };
  // One of its Outputs.
  struct Fetched {
    std::size_t output = 0; ///< DataflowRunConfig::outputs
    std::size_t match = 0;  ///< `matches`
    df::FetchRef fetch;
  };

  explicit DataflowMatchRun(df::Session s) : session(std::move(s)) {}

  // Refuses a pushed item that has no capture time, or one on another clock than the items pushed
  // before it: the matches of a Session compare them all. `stamp` is the item's, `input` its
  // Input's index. On the pushing thread, before a slot is taken.
  void check_capture_time(const Stamp& stamp, std::size_t input,
                          const std::vector<std::string>& input_names, const char* where);

  // Why a pull of `match` found nothing in `waited_ms`, from what its branches gave so far.
  std::string timeout_reason(const Match& match, int waited_ms) const;
  // The branch whose end ended `match`; empty when none has ended.
  std::string ended_branch(const Match& match) const;

  df::Session session;
  df::PlanReport plan; ///< the operators' names in the Session's report
  std::vector<Match> matches;
  std::vector<Fetched> outputs;
  std::atomic<ClockId> clock{ClockId::None}; ///< of the capture times: the first item's
};

// Plans and starts the Session of `matched`, and binds the ports of its Inputs to it. Throws
// NeatError, naming DataflowRunConfig::where.
std::unique_ptr<DataflowMatchRun>
start_dataflow_match(const DataflowRunConfig& config, const DataflowMatchedConfig& matched,
                     std::span<const std::unique_ptr<DataflowInputPort>> ports);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
