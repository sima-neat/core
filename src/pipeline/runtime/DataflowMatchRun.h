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
//   Input, reused ── Feed ─ queue_depth ─┤                     └ or the match waits ────┘
//   Input ─ Feed ─┬─ queue_depth ────────┤  the item as it was pushed: a view, no copy
//                 └─ queue_depth ─ Model ┘  1: the route's own links (add_dataflow_route)
//
// A push waits while the Model's link is full; the match takes the pushed item at once, and keeps
// it until the Model gives its result (held_of_pushed).
//
// A Model that matches its inputs (Model::RouteOptions::match_within) is behind its match, which
// gives each item on an output of its own and no Set:
//
//   Input ── Feed ─ queue_depth ─┐ ┌───────────┐ Each: 1 ┌──────────────────┐ 1
//   Input ── Feed ─ queue_depth ─┴>│ TimeMatch ├────────>│ pre stage ─> MLA ├─> ... ─ depth ─>
//   Fetch
//                                  └───────────┘  per input └──────────────────┘   per Output
//
// Nothing is copied on the way: a kernel of the pre stage reads the slot its Input's push wrote.
//
// A Node of the program's own behind an Output that matches, by time or as a Combine, is behind its
// match in the same way, in the place of the pre stage; its k-th tensor is the k-th branch's. Its
// kernel is made for the tensors it reads: at the build when they are known, else once the cameras
// are connected, or, of a Combine, for those of the first whole frame.
//
// What is here is the matches' part of that Session: the Feeds and the Models behind them, the
// TimeMatches and the Fetches behind them, and what a push and a pull read of them. A group of
// Inputs alone is a Session of its own (start_dataflow_match). A group with a camera is part of the
// camera component's Session: the component plans its cameras and their Models, adds this part
// behind them (add_dataflow_matches), and starts and stops it all (DataflowCameraRun.cpp,
// ComponentPlan).
//
// An Input's own Outputs are links of the same Feed. The Inputs' ports push into the Session
// (DataflowInputPort::bind_shared); the Run pulls the Sets (DataflowRun.cpp).
//
// A Combine (CombinePolicy::ByFrame, ByPts) is such a match too:
//   - of one Input, itself and its Models' results: the TimeMatch takes the items in turn. The
//     Feed gives an item to all its links or to none, a Model gives one result per item, in order,
//     and every link waits, so the k-th items belong together, whatever their numbers.
//   - of several Inputs: the same, behind a map in which a frame waits until it is whole
//     (DataflowCombine.h). Without a Model the first whole frame makes the Session: an Input need
//     not declare what it carries. Until then the pulls ask `combine`.
//   - of a camera's frames and its Model's results: equal capture times (match_within = 0).
// Beside a Model the other links hold more items than can be on the way through it: the link in
// front of the Model is the first to be full, and the Model never waits for the match.

#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/runtime/DataflowAttributes.h"
#include "pipeline/runtime/DataflowCombine.h"
#include "pipeline/runtime/DataflowInputPort.h"
#include "pipeline/runtime/DataflowModelRoute.h"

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
  DataflowMatchRun() {}
  ~DataflowMatchRun() {
    clear();
  }
  // As made, for another attempt to start a Combine's Session.
  void clear();

  // A match of the Session, as its pulls read it.
  struct Match {
    const DataflowMatchConfig* config = nullptr;
    std::uint32_t op = 0;                                  ///< its TimeMatch
    std::shared_ptr<const std::vector<std::string>> names; ///< its branches'
    /// Per branch: what a pull reads its items by; null for a camera's.
    std::vector<const DataflowInputPort::Bound*> bound;
    /// With a Model or Nodes: as they run (`config`'s, or planned again for its cameras' frames, or
    /// `nodes`), and what a pull reads their results by, until bind makes the Bound of it.
    std::shared_ptr<const DataflowModelRoute> model;
    DataflowInputBinding results;
  };
  static constexpr std::size_t kNoMatch = static_cast<std::size_t>(-1);
  // One of its Outputs: a match's; or, with `bound`, one of an Input with Models, of such a Model,
  // or of a Model behind a match (`match` as well), which gives the items themselves.
  struct Fetched {
    std::size_t output = 0;       ///< DataflowRunConfig::outputs
    std::size_t match = kNoMatch; ///< `matches`
    df::FetchRef fetch;
    DataflowInputPort::Bound* bound = nullptr;
    const DataflowPublishTimes* times = nullptr; ///< of a Model: when its items were pushed
  };

  // An Input's Feed in the Net, until the Input's port is bound to it.
  struct Fed {
    // What a pull reads by `binding`, and the Fetches of its own Outputs.
    struct View {
      DataflowInputBinding binding;
      std::vector<std::uint32_t> fetches;
      DataflowHead head; ///< of a Model: its results, for a match
    };
    DataflowInputBinding binding; ///< what a push writes: with Models, what their first stage reads
    std::uint32_t feed = 0;
    std::vector<std::uint32_t> fetches; ///< of the Outputs it feeds itself; without Models
    DataflowInputPort* port = nullptr;
    /// With Models: the item as it was pushed, then each Model's results.
    std::vector<View> views;
  };

  // The Net is instantiated as `running`: binds the ports of the Inputs to it.
  void bind(df::Session& running);

  // Refuses an item pushed into `port` without the number that a Combine of it goes by. Of a match
  // by capture time: one that has none, or one on another clock than the items pushed before it
  // (the matches of a Session compare them all). On the pushing thread, before a slot is taken.
  void check_item(const DataflowPushItem& item, DataflowInputPort& port);
  // Refuses a frame pushed in front of a Model that has another size than its Input declares.
  static void check_frame_size(const Tensor& frame, const DataflowInputConfig& input,
                               const char* where);

  // Refuses an item of several tensors in front of a Node behind a match.
  static void check_one_tensor(std::span<const Tensor> tensors, const DataflowInputConfig& input,
                               const char* where);

  // Refuses tensors that say where their image lies (Semantic::preprocess) in front of a Model or a
  // Node that decodes boxes behind a match: it would map them by the geometry of the build.
  __attribute__((visibility("default"))) static void
  check_geometry(std::span<const Tensor> tensors, const DataflowInputConfig& input,
                 const char* where);

  // Why a pull of `match` found nothing in `waited_ms`, from what its branches gave so far.
  std::string timeout_reason(const Fetched& output, int waited_ms) const;
  // The branch whose end ended `match`; null when none has ended.
  const DataflowMatchConfig::Branch* ended_branch(const Match& match) const;

  df::Session* session = nullptr; ///< `own`, or the camera component's
  union {
    /// Of a group without a camera, once `session` points at it: a Combine's Inputs are bound to
    /// its place before.
    df::Session own;
  };
  std::unique_ptr<DataflowCombine> combine; ///< of a Combine of several Inputs alone
  /// Per match of it, the Nodes behind it, some of which its first whole frame planned; kept for
  /// another attempt.
  std::vector<std::shared_ptr<const DataflowModelRoute>> nodes;
  std::unique_ptr<DataflowPublishTimes> times; ///< of its frames, with Nodes behind it
  DataflowAttributes* attributes = nullptr;    ///< a Combine's: the Run's table
  df::PlanReport plan;                         ///< its operators' names in its report
  std::map<std::size_t, Fed> feds;             ///< by Input (DataflowRunConfig::inputs), until bind
  std::vector<Match> matches;
  std::vector<Fetched> outputs;
  std::vector<DataflowTimedOp> timed; ///< the operators whose work is a node's
  std::vector<std::unique_ptr<DataflowInputPort::Bound>> views; ///< of the Inputs with Models
  /// Of the capture times: a camera's (Monotonic), a file's (SensorLocal), else the first pushed
  /// item's.
  std::atomic<ClockId> clock{ClockId::None};
};

// What feeds a camera's branch of a match: its port in the Net, the link from there into a match,
// and the items a match may keep of it.
struct DataflowMatchSource {
  df::OutputRef from;
  const df::PortSpec* spec = nullptr;
  df::LinkPolicy link;
  std::uint32_t hold = 0;
  const DataflowDecodedFrame* frame = nullptr;  ///< of a camera's frames: their layout
  const DataflowPulledTensor* result = nullptr; ///< of a line behind an Input or a camera
};
/// The items a match may keep of a branch while the others are behind: half a second of 30 a
/// second; of a camera above that rate twice as many, so that they reach back as far.
inline constexpr std::uint32_t kDataflowMatchHeld = 16;
inline constexpr std::uint32_t kDataflowMatchHeldFast = 32;

// The Model of `match`, the images of its branches prepared: `cameras` are a camera's frames per
// branch, those of a camera that is not connected of their format alone. Null with `why` when
// Dataflow does not carry it; throws, naming `where`, for images the Model's input does not take.
__attribute__((visibility("default"))) std::shared_ptr<const DataflowModelRoute>
plan_dataflow_match_model(const DataflowMatchConfig& match,
                          std::span<const DataflowDecodedFrame> cameras, const char* where,
                          pipeline_internal::DataflowNotCarried* why);

// The one dense tensor that `result` is, for the Nodes behind a match; none with `why`, whose
// subject is `branch`, when it is not one.
std::optional<Tensor> dataflow_result_tensor(const DataflowPulledTensor& result, std::string branch,
                                             pipeline_internal::DataflowNotCarried* why);

// The Nodes behind `match`, an Output's, for `tensors`, one of each branch in the order in which
// the first Node reads them (DataflowMatchConfig::Branch::item). Null with `why` when Dataflow does
// not carry them; throws what the Nodes themselves say of the tensors.
std::shared_ptr<const DataflowModelRoute>
plan_dataflow_match_nodes(const DataflowMatchConfig& match, std::span<const Tensor> tensors,
                          pipeline_internal::DataflowNotCarried* why);

// Adds the matches of `matched` to `run` and `net`: a Feed per Input, its Models, the matches, and
// a Fetch per Output. `camera` gives what feeds a camera's branch. Throws NeatError, naming
// DataflowRunConfig::where.
void add_dataflow_matches(
    DataflowMatchRun* run, df::Net& net, const DataflowRunConfig& config,
    const DataflowMatchedConfig& matched, std::span<const std::unique_ptr<DataflowInputPort>> ports,
    const std::function<DataflowMatchSource(const DataflowMatchConfig&,
                                            const DataflowMatchConfig::Branch&)>& camera);

// Plans and starts the Session of `matched`, a group of Inputs alone, and binds their ports to it.
// Throws NeatError, naming `where`.
void start_dataflow_match(DataflowMatchRun* run, const DataflowRunConfig& config,
                          const DataflowMatchedConfig& matched,
                          std::span<const std::unique_ptr<DataflowInputPort>> ports,
                          const char* where, pipeline_internal::DataflowErrorSite site);
// The same for a Combine of several Inputs: now when it has a Model, else when its first frame is
// whole. The arguments outlive `run`.
// `attributes`: the Run's, where an item's go when its frame does.
void make_dataflow_combine(DataflowMatchRun* run, const DataflowRunConfig& config,
                           const DataflowMatchedConfig& matched,
                           std::span<const std::unique_ptr<DataflowInputPort>> ports,
                           DataflowAttributes* attributes);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
