#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A graph's matches by capture time (OutputOptions::match_within) on the Dataflow backend: one
// Session per group of matches that have an Input or a camera in common (DataflowMatchedConfig).
//
//   a camera's frames ───── drops, 4 ────┐   ┌───────────┐ Set ┌ max_buffers deep, ─────┐
//   its Model's results ─── 1 ───────────┼─> │ TimeMatch ├────>│ one queue per Output:  ├─> Fetch
//   Input ────────── Feed ─ queue_depth ─┤   └───────────┘     │ its oldest goes (drop),│
//   Input, reused ── Feed ─ queue_depth ─┘                     └ or the match waits ────┘
//
// What is here is the matches' part of that Session: the Feeds, the TimeMatches and the Fetches
// behind them, and what a push and a pull read of them. A group of Inputs alone is a Session of its
// own (start_dataflow_match). A group with a camera is part of the camera component's Session: the
// component plans its cameras and their Models, adds this part behind them (add_dataflow_matches),
// and starts and stops it all (DataflowCameraRun.cpp, ComponentPlan).
//
// An Input's own Outputs are links of the same Feed. The Inputs' ports push into the Session
// (DataflowInputPort::bind_shared); the Run pulls the Sets (DataflowRun.cpp).

#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/runtime/DataflowInputPort.h"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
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
    /// Per branch: what its Input is bound to; null for a camera's.
    std::vector<const DataflowInputPort::Bound*> bound;
  };
  // One of its Outputs.
  struct Fetched {
    std::size_t output = 0; ///< DataflowRunConfig::outputs
    std::size_t match = 0;  ///< `matches`
    df::FetchRef fetch;
  };

  // An Input's Feed in the Net, until the Input's port is bound to it.
  struct Fed {
    DataflowInputBinding binding;
    std::uint32_t feed = 0;
    std::vector<std::uint32_t> fetches; ///< of the Outputs it feeds itself
    DataflowInputPort* port = nullptr;
  };

  // The Net is instantiated as `running`: binds the ports of the Inputs to it.
  void bind(df::Session& running);

  // Refuses a pushed item that has no capture time, or one on another clock than the items pushed
  // before it: the matches of a Session compare them all. `stamp` is the item's, `input` its
  // Input's index. On the pushing thread, before a slot is taken.
  void check_capture_time(const Stamp& stamp, std::size_t input,
                          const std::vector<std::string>& input_names, const char* where);

  // Why a pull of `match` found nothing in `waited_ms`, from what its branches gave so far.
  std::string timeout_reason(const Match& match, int waited_ms) const;
  // The branch whose end ended `match`; null when none has ended.
  const DataflowMatchConfig::Branch* ended_branch(const Match& match) const;

  df::Session* session = nullptr;  ///< `own`, or the camera component's
  std::optional<df::Session> own;  ///< of a group without a camera
  df::PlanReport plan;             ///< its operators' names in its report
  std::map<std::size_t, Fed> feds; ///< by Input (DataflowRunConfig::inputs), until bind
  std::vector<Match> matches;
  std::vector<Fetched> outputs;
  /// Of the capture times: a camera's (Monotonic), else the first pushed item's.
  std::atomic<ClockId> clock{ClockId::None};
};

// What feeds a camera's branch of a match: its port in the Net, the link from there into a match,
// and the items a match may keep of it.
struct DataflowMatchSource {
  df::OutputRef from;
  const df::PortSpec* spec = nullptr;
  df::LinkPolicy link;
  std::uint32_t hold = 0;
};
/// The items a match may keep of a branch while the others are behind: half a second of 30 a
/// second; of a camera above that rate twice as many, so that they reach back as far.
inline constexpr std::uint32_t kDataflowMatchHeld = 16;
inline constexpr std::uint32_t kDataflowMatchHeldFast = 32;

// Adds the matches of `matched` to `net`: a Feed per Input, the matches, and a Fetch per Output.
// `camera` gives what feeds a camera's branch. Throws NeatError, naming DataflowRunConfig::where.
std::unique_ptr<DataflowMatchRun> add_dataflow_matches(
    df::Net& net, const DataflowRunConfig& config, const DataflowMatchedConfig& matched,
    std::span<const std::unique_ptr<DataflowInputPort>> ports,
    const std::function<DataflowMatchSource(const DataflowMatchConfig::Branch&)>& camera);

// Plans and starts the Session of `matched`, a group of Inputs alone, and binds their ports to it.
// Throws NeatError, naming DataflowRunConfig::where.
std::unique_ptr<DataflowMatchRun>
start_dataflow_match(const DataflowRunConfig& config, const DataflowMatchedConfig& matched,
                     std::span<const std::unique_ptr<DataflowInputPort>> ports);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
