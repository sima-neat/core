#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The Dataflow backend's Run state. RunCore holds one in `dataflow_` for a Run that
// Graph::build() put on the Neat Dataflow runtime (set_backend), and every public Run entry
// branches to it before it reads any GStreamer state. The interface uses Core types only; the
// implementation (DataflowRun.cpp and its DataflowInputPort) holds the runtime objects, and it
// exists only in builds configured with the NeatDataflow package.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/Run.h"
#include "pipeline/internal/InputStreamStats.h"
#include "pipeline/internal/OrderedPublicInputContract.h"
#include "pipeline/runtime/DataflowDecodeGeometry.h"
#include "policy/OverflowPolicy.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cv {
class Mat;
} // namespace cv

namespace simaai::neat::runtime {

struct RunCore;

// GraphMetricsReport::latency_semantics of this backend's Runs: a node's time is the sum of its
// operators' (DataflowNodeTime).
inline constexpr const char* kDataflowLatencySemantics = "sum_operator_residency";
// MeasurePathTiming::status of a measurement of such a Run, by which its export knows it.
inline constexpr const char* kDataflowPathTiming = "unavailable_on_dataflow";

// An operator's work for a node of the Graph (dataflow::WorkTime): from the moment it takes a
// message, or had finished the one before, until its result is handed on.
struct DataflowNodeTime {
  std::size_t vertex = 0;     ///< the node's: its id among the Graph's public nodes
  const char* work = nullptr; ///< what the operator does: "inference"
  const Node* node = nullptr; ///< the Run's
  std::uint64_t samples = 0;
  std::uint64_t total_ns = 0;
  std::uint64_t min_ns = 0;
  std::uint64_t max_ns = 0;
};

// Default visibility on purpose: RunCore (default visibility) holds it by value of a unique_ptr,
// and a hidden field type there is a -Wattributes warning. It declares no runtime type.
class DataflowRunState {
public:
  virtual ~DataflowRunState() = default;

  // `input` is the named endpoint of push(name, ...); nullopt for the unnamed push. `block`: push
  // (waits for room, never drops) or try_push (applies the overflow policy). Return as Run's.
  // A TensorList is one item (a leaf, or a positional record); its first tensor's stamp proposes
  // the message's stream, frame_id, source_time and flags; a list of one positional record pushes
  // the record's fields. With `block`, a list of one Tensor from this Run's alloc() publishes its
  // slot without a copy (RunAllocation.h); try_push copies it like any CPU tensor.
  virtual bool push(std::optional<std::string_view> input, const TensorList& inputs, bool block,
                    const char* where) = 0;
  virtual bool push(std::optional<std::string_view> input, const Sample& inputs, bool block,
                    const char* where) = 0;
  virtual bool push(std::optional<std::string_view> input, const std::vector<cv::Mat>& inputs,
                    bool block, const char* where) = 0;
  // GStreamer holders do not exist on this backend: always throws.
  virtual bool push_holder(const std::shared_ptr<void>& holder, bool block, const char* where) = 0;

  virtual PullStatus pull(std::optional<std::string_view> output, int timeout_ms, Sample& out,
                          PullError* err) = 0;
  // Run::pull(milliseconds): the item's tensors (one for a leaf, one per field of a record), each
  // carrying the message's stamp in its envelope. Of a match, one tensor per branch, each with its
  // own item's stamp, and `branches` (when given) their names.
  virtual PullStatus pull(std::optional<std::string_view> output, int timeout_ms, TensorList& out,
                          PullError* err,
                          std::shared_ptr<const std::vector<std::string>>* branches = nullptr) = 0;
  // Run::alloc(name): a writable Tensor over a slot of the input's pool (RunAllocation.h).
  virtual Tensor alloc(std::string_view input, const char* where) = 0;

  // The startup preflight of a seeded build (RunOptions::startup_preflight), before the Run is
  // handed out, as GStreamer's build runs it: `push_seed` pushes the seed through this Run's own
  // push (a refusal is that push's error, raised by the build), one output is pulled within
  // `timeout_ms` and dropped, and the Run's counters are left as they were. The seed's item takes
  // the first sequence number, so the first item pushed after the build is input_seq 1. Throws
  // NeatError, naming `where`, when the seed is not taken or gives no output.
  virtual void preflight(const std::function<bool()>& push_seed, int timeout_ms,
                         const char* where) = 0;

  // Held around the push and the pull of one Run::run. On a Run of one call at a time
  // (DataflowRunConfig::single_call) the calls of several threads take turns, so that each gets
  // its own item's output, and the Run holds the pushed tensors until the call ends, so that no
  // operator has to (DataflowPushItem::lent). The output of an earlier call that timed out is
  // pulled and dropped first, so that no call gets another's: that takes from `timeout_ms`, the
  // wait for the turn does not. Null, and nothing, on any other Run.
  [[nodiscard]] virtual std::shared_ptr<void> one_call(int& timeout_ms) = 0;

  // Of a Run whose caller may keep every result (the stages'): makes `result`, just pulled from its
  // one Output, a copy where lending it would leave the Output's pool one free slot or none, so
  // that no number of kept results stops the Run. `last`: no stage reads it; then a small one is
  // always copied, into plain memory.
  virtual void keepable(Sample& result, bool last) = 0;

  virtual void close_input() = 0;
  virtual void stop() = 0;

  virtual bool running() const = 0;
  // Run::can_push and Run::can_pull, as GStreamer's Run answers them: a default input (output)
  // exists (the graph has exactly one public Input, Output), so the unnamed push (pull) reaches
  // it, and it is open: the input until close_input or a stop, the output until a stop or until a
  // pull found it closed and drained.
  virtual bool can_push() const = 0;
  virtual bool can_pull() const = 0;
  virtual std::vector<std::string> input_names() const = 0;
  virtual std::vector<std::string> output_names() const = 0;
  virtual std::string last_error() const = 0;
  virtual std::optional<PullError> last_error_detail() const = 0;
  // Every input's Feed and links summed, and the push and pull averages. push_count counts the
  // pushes that returned true, as InputStreamStats states it.
  // A pull that returns an output records it in RunCore as GStreamer's Run records one (the
  // counters, the latency fields, the pull and output instants under latency_mu): RunStats,
  // MeasureReport and the run-lifetime throughput read RunCore alike on both backends.
  virtual InputStreamStats input_stats() const = 0;
  // RunStats::inputs_dropped (MeasureReport::counters): the frames the inputs' policy dropped.
  // The pushes' answers as Core counts them (settle), and for an input under KeepLatest the
  // frames its Session's report counts where they are dropped
  // (DataflowInputPort::counts_frames_dropped): the frame a waiting frame evicts when a pull
  // publishes it, or that the first operator's pairing drops, is no push's answer. Equal to
  // input_stats().dropped_frames once the Run is at rest.
  virtual std::uint64_t inputs_dropped() const = 0;
  // RunStats::outputs_ready: the results that reached the Outputs' queues.
  virtual std::uint64_t outputs_ready() const = 0;
  // RunStats::outputs_dropped: the results that Outputs with OutputOptions::drop dropped, each at
  // its own link, what an Output of a fan-out missed alone (settle), and the frames that the video
  // senders dropped or did not send whole.
  virtual std::uint64_t outputs_dropped() const = 0;
  // How long each operator that works for a node of the Graph worked on its messages, since the
  // build; also after a stop. None for a node whose operator only waits or hands on.
  virtual std::vector<DataflowNodeTime> node_times() const = 0;
  // Whether it is RunMode::Sync's (DataflowRunConfig::sync).
  virtual bool sync() const = 0;
};

#pragma GCC visibility push(hidden)

// An operator of a Session whose work is a node's (DataflowNodeTime).
struct DataflowTimedOp {
  std::uint32_t op = 0;
  std::size_t vertex = 0;
  const char* work = nullptr;
};

struct DataflowModelRoute;            // DataflowModelRoute.h
struct DataflowCameraComponentConfig; // DataflowMediaSource.h
struct DataflowSender;                // DataflowSender.h

// The Queue nodes that a link stands for: `A ─ Queue ─ B` is a link from A to B that holds what the
// Queue holds: QueueOptions::max_buffers, or 200 items of up to 10 MB together, and at least one.
struct DataflowQueues {
  std::uint32_t stated = 0; ///< the max_buffers of those that state it, together
  std::uint32_t open = 0;   ///< how many do not
  /// Adds `node`; false: it is no Queue.
  bool add(const Node& node);
  std::uint32_t depth(std::size_t item_bytes) const noexcept {
    const std::size_t fit = (std::size_t{10} << 20U) / std::max<std::size_t>(item_bytes, 1U);
    return stated + open * static_cast<std::uint32_t>(std::clamp<std::size_t>(fit, 1U, 200U));
  }
};

// One public Output of the graph: one Fetch, fed by one link from its Input's Feed, with the
// Output's own depth and drop policy.
struct DataflowOutputConfig {
  OutputOptions output;             ///< the public Output's options
  std::vector<std::string> names;   ///< its public names (Graph::outputs()), sorted
  std::uint32_t ingress_depth = 1;  ///< RunOptions::queue_depth; 4 when it is <= 0
  std::uint32_t terminal_depth = 1; ///< OutputOptions::max_buffers; ingress_depth when it is <= 0
  /// OutputOptions::drop: this output's queue drops its oldest message for every push, blocking
  /// or not (appsink drop=true); otherwise DataflowRunConfig::link_policy applies to try_push only.
  bool terminal_drop = false;
  /// GraphLinkOptions::stream_id of the link that leads here: every result's. Empty: the item's
  /// own.
  std::string stream_id;
  int fps = 0; ///< of a camera or its Model: the most frames per second (a VideoRate); 0: all
  DataflowQueues queues; ///< in front of it
  /// The items that wait in front of the first stage of its route, or without one of itself.
  std::uint32_t ahead() const noexcept {
    return terminal_drop ? ingress_depth : std::max(ingress_depth, terminal_depth);
  }
  /// The items that its own link holds, the one rule for every graph: with drop the newest
  /// max_buffers and no more, whatever queue_depth and the Queue nodes in front of it hold, as an
  /// appsink that never blocks keeps those empty. Otherwise all that may wait there: `link`, the
  /// larger of queue_depth and max_buffers, and what the Queue nodes hold.
  std::uint32_t depth(std::size_t item_bytes) const noexcept {
    return depth(item_bytes, ahead());
  }
  std::uint32_t depth(std::size_t item_bytes, std::uint32_t link) const noexcept {
    return terminal_drop ? terminal_depth : link + queues.depth(item_bytes);
  }
  /// The index of the Input that feeds it (DataflowRunConfig::inputs); none for the Output of a
  /// camera or of a match.
  std::size_t input = 0;
};

// One public Input of the graph: one Feed with one link per Output it feeds (a fan-out when there
// are several), one Session of its own (each input binds by its own first push). On a model
// route the Feed's one link goes to the first stage's operator, and the last one's output
// link feeds the route's one Fetch.
struct DataflowInputConfig {
  InputOptions input; ///< the public Input's options, resolved as compile_public_graph does
  std::vector<std::string> names; ///< its public names (Graph::inputs()), sorted
  std::string default_stream;     ///< Sample::stream_id when a push carries none
  std::uint32_t feed_loans = 1;   ///< Feed::Options::loans: 2 when Run::alloc can hold a slot
  std::vector<std::size_t>
      outputs; ///< the Outputs it feeds (DataflowRunConfig::outputs), link order
  /// A model route: the model's stages between this Input and its one Output (Feed -> one
  /// operator per stage -> Fetch). Null: the Input feeds its Outputs directly.
  std::shared_ptr<const DataflowModelRoute> model;
  /// The Graph's vertices of the Nodes of `model`, in order (DataflowModelStage::node).
  std::vector<std::size_t> nodes;
  bool node = false; ///< `model` is of Nodes of the program's own, no Model's
  /// Of the pushed frames, where a decode behind the Input has no image stage in front. Else null.
  std::shared_ptr<DataflowDecodeGeometries> geometries;
  /// A Node of the program's own behind an Input that has neither a declared shape nor a seed:
  /// `model` is null until the first item is pushed, which it is planned for
  /// (plan_dataflow_input_route, DataflowInputPort::plan_first).
  struct Unplanned {
    std::vector<std::shared_ptr<Node>> route; ///< the Input, its Nodes and its Output
    GraphOptions options;                     ///< the Graph's
  };
  std::shared_ptr<const Unplanned> unplanned;
  /// What such a Node says of the tensors of a frame (their names and shapes, in order), where it
  /// says it: every push is checked against it, as on GStreamer.
  std::optional<pipeline_internal::OrderedPublicInputContract> ordered;
  /// Whether the size the input is bound to (its seed's or first push's) is a capacity, as
  /// GStreamer's push check makes it (misconfig.input_capacity for a larger frame): a model
  /// route's input, and the Input of a linear Graph that declares no payload_type and no
  /// caps_override, whose ingress GStreamer completes from the seed (ExecutionGraphPlan.h,
  /// pipeline_segment_ingress_input). Elsewhere GStreamer has no such capacity and renegotiates;
  /// another size is then this backend's not-carried refusal (DataflowInputPort::push).
  bool seed_is_capacity = false;
  /// How many links its Feed has into the Session it shares (DataflowMatchedConfig) beside those of
  /// `outputs`: a branch of a match, or a Model of `models`.
  std::size_t match_links = 0;
  /// A Model behind an Input that shares its Session, and the Outputs of its results.
  struct Results {
    std::shared_ptr<const DataflowModelRoute> model;
    std::vector<std::size_t> nodes;   ///< as DataflowInputConfig::nodes
    std::vector<std::size_t> outputs; ///< DataflowRunConfig::outputs, beside its matches
  };
  /// Its Models there; `model` is then the first one, whose first stage says what a push writes:
  /// the others read the same.
  std::vector<Results> models;
  /// Whether `outputs` are behind the stages of `model`: such an Output drops the results that the
  /// last stage gives it. The Input feeds them itself otherwise, and the push drops.
  bool routed() const noexcept {
    return models.empty() && (model || unplanned);
  }
  /// Models that match their inputs (DataflowMatchConfig::model) read its items: on the A65 through
  /// the CPU's address, on the EV74 by descriptor. Both: Nodes that are not planned yet.
  bool matched_on_a65 = false;
  bool matched_on_ev74 = false;
  /// They prepare its items, which are images of the one size it declares.
  bool matched_images = false;
  /// A Node behind a match reads its items: one tensor each.
  bool matched_by_node = false;
  /// A Combine of its own items alone: the push keeps when each was published for what is behind.
  bool timed_match = false;
  /// What takes its items (MatchSubject::text, "node X"), where that decodes boxes and takes no
  /// image geometry from them.
  std::string fixed_decode;
  /// The video senders it feeds, in the place of everything above.
  std::vector<std::shared_ptr<const DataflowSender>> senders;
  std::optional<ImageColorOptions> colour; ///< of their frames, where a ColorConvert makes them
  /// No kernel makes the encoder's frames: a pushed one is copied into its layout.
  bool copies_to_encoder() const noexcept {
    return !senders.empty() && !model;
  }
};

// An Output's match by capture time (OutputOptions::match_within), or its Combine
// (OutputOptions::combine_policy; of several Inputs, which feed nothing else): its branches, in the
// order they were connected, and the Outputs its results go to (the Output itself, or those behind
// it). Or a Model's match of its inputs (Model::RouteOptions::match_within): the Model runs on
// each, and its results go to the Outputs. Or a Combine in front of a line of Nodes, the program's
// own or a Model's, which run as such a Model does: branch k is the first one's k-th tensor.
struct DataflowMatchConfig {
  /// What gives a branch's items: an Input, the results of a Model behind an Input, a camera's
  /// frames, or the results of a camera's Model.
  enum class From : unsigned char { Input, InputModel, Frames, Model };
  struct Branch {
    std::string name; ///< what result["name"] reads
    From from = From::Input;
    /// Its Input (DataflowRunConfig::inputs), or its camera (its component's chains).
    std::size_t source = 0;
    std::size_t model = 0; ///< InputModel: which of its Input's (DataflowInputConfig::models)
    /// OutputOptions::reuse_last: how old its last item may be; none: each item is used once.
    std::optional<std::chrono::milliseconds> reuse;
    int fps = 0;          ///< of a camera: the most frames per second (a VideoRate); 0: all
    std::size_t item = 0; ///< with a Model: which of its inputs (DataflowModelRoute::inputs)
    std::vector<std::int64_t> shape; ///< of that input, as Model::input_specs() states it
    /// With a Model, of images that `model` prepares: their Input, the Preproc, an Output.
    std::vector<std::shared_ptr<Node>> images;
    std::string from_text; ///< with a Model: the Input or the camera, for messages
    DataflowQueues queues; ///< in front of it
    bool of_camera() const {
      return from == From::Frames || from == From::Model;
    }
  };
  std::string name; ///< the matching Output's or Model's, for messages
  std::chrono::milliseconds within{0};
  CombinePolicy policy = CombinePolicy::None; ///< ByFrame, ByPts: a Combine
  /// With a Model the first one is used once: its item gives the results' frame_id and stream.
  std::vector<Branch> branches;
  std::vector<std::size_t> outputs; ///< DataflowRunConfig::outputs
  /// The Model or the Nodes behind it. Null: an Output's match; or, with `node`, Nodes that read a
  /// tensor not known yet: of a Combine's Input that declares no shape, the first whole frame plans
  /// them; of a camera, its connection (DataflowMatchRun).
  std::shared_ptr<const DataflowModelRoute> model;
  bool node = false;     ///< a line of Nodes is behind it, no Model that matches its inputs
  bool of_model = false; ///< and it begins with a Model's own, not with one of the program's
  /// Of `model`: its nodes (an Input, the stages, the Outputs) and the Graph's options, to plan it
  /// again for its cameras' frames once they are connected (plan_dataflow_match_model), or for the
  /// first whole frame (plan_dataflow_match_nodes).
  std::vector<std::shared_ptr<Node>> model_route;
  std::vector<std::size_t> model_nodes; ///< as DataflowInputConfig::nodes
  GraphOptions graph_options;

  /// A Combine of what is pushed. Nothing drops on the way into its match, so the k-th items of
  /// its branches belong together. A camera drops: its Combine is a match of equal capture times.
  bool in_turn() const {
    return policy != CombinePolicy::None && !branches.front().of_camera();
  }
  /// Whether a branch is what is pushed into Input `input`, or a result of its Models.
  bool takes(std::size_t input) const {
    return std::any_of(branches.begin(), branches.end(), [input](const Branch& branch) {
      return !branch.of_camera() && branch.source == input;
    });
  }
  /// A Combine of several Inputs: its frames wait until they are whole (DataflowCombine.h). It is
  /// alone in its Session, a match for its Outputs and one per line of Nodes behind it.
  bool waits() const {
    return in_turn() && std::any_of(branches.begin(), branches.end(), [this](const Branch& branch) {
             return branch.source != branches.front().source;
           });
  }
  bool of_models() const {
    return std::any_of(branches.begin(), branches.end(),
                       [](const Branch& branch) { return branch.from == From::InputModel; });
  }
};

// What one Session runs of a graph with matches (DataflowMatchRun.h): the matches that have an
// Input or a camera in common, and every Input and camera of theirs with its Models and the Outputs
// it feeds itself. With a camera, it is that camera component's
// (DataflowCameraComponentConfig::matched).
struct DataflowMatchedConfig {
  std::set<std::size_t> inputs;  ///< DataflowRunConfig::inputs
  std::set<std::size_t> cameras; ///< the graph's chains (CameraGraph::chains), its component's
  std::vector<DataflowMatchConfig> matches;
  bool files = false; ///< the cameras are files: their pictures' times are the files' own

  /// Has `route`, whose results are the branch `from` `source` (`model`: which of its Input's),
  /// write them where the EV74 reaches them when a Node behind a match reads them there, or may:
  /// one that is planned once its cameras are connected.
  void place_results(std::shared_ptr<const DataflowModelRoute>& route,
                     DataflowMatchConfig::From from, std::size_t source,
                     std::size_t model = 0) const;
};

// What DataflowGraphCompiler decided for a qualifying graph of public Inputs and Outputs, each
// Output fed by exactly one Input.
struct DataflowRunConfig {
  RunOptions run; ///< RunOptions with the preset's queue defaults resolved
  OverflowPolicy link_policy = OverflowPolicy::Block; ///< KeepLatest is the link's DropOldest
  std::vector<DataflowInputConfig> inputs;            ///< vertex order
  std::vector<DataflowOutputConfig> outputs;          ///< vertex order
  /// A camera graph (no public Input): its components (DataflowCameraGraph.h), each one Session,
  /// with its chains' options and the Outputs it feeds. Empty for any other graph.
  std::vector<std::shared_ptr<const DataflowCameraComponentConfig>> cameras;
  /// The matches by capture time; every Input of one is bound at the build, in its Session.
  std::vector<DataflowMatchedConfig> matched;
  std::vector<std::string> input_names;     ///< every input's names (Run::input_names), sorted
  std::vector<std::string> output_names;    ///< every output's names (Run::output_names), sorted
  std::vector<std::shared_ptr<Node>> nodes; ///< the Graph's, by vertex (DataflowNodeTime)
  std::string label;                        ///< the graph, for messages
  std::string queues;                       ///< its Queue nodes, for messages
  std::size_t queued = 0;                   ///< what those hold together that state it
  /// The customer's call that builds the Run (Graph::build, or a Model's call), which names the
  /// errors of the build: a model the MLA refuses, a kernel request refused, a binding.
  std::string where = "Graph::build";
  /// GStreamer builds the same graph as a graph Run (a connected or named graph), not as one
  /// pipeline segment (a plain linear Input -> ... -> Output).
  bool graph_run = false;
  /// How long a blocking push waits for a slot and for room before it returns false, in ms;
  /// negative: until there is room, or a close_input or a stop ends the wait. A graph Run's is
  /// GStreamer's graph-ingress timeout (GraphRuntimeOptions::push_timeout_ms), which GStreamer's
  /// public push applies there; a plain linear Run's push waits without one, as GStreamer's
  /// input queue does.
  int push_timeout_ms = -1;
  /// A Run that is driven by Run::run alone, one item a call (Graph::run's, the stages'): at most
  /// one item is in it at any time. So nothing waits in front of its first stage, and the input's
  /// pool needs no slot for it. The link to the Output keeps its depth: the output's pool holds the
  /// results that the caller keeps.
  bool single_call = false;
  /// RunMode::Sync: GStreamer runs a linear graph as one pipeline segment then, named or not.
  bool sync = false;
  /// The depth of the link from the Input to the first stage of the route to `output`, in front of
  /// which Queues hold `queue` items.
  std::uint32_t feed_depth(const DataflowOutputConfig& output, std::uint32_t queue) const noexcept {
    return single_call ? 1U : output.ahead() + queue;
  }
};

// "[a, b]": endpoint names in messages.
inline std::string dataflow_names_text(const std::vector<std::string>& names) {
  std::string out = "[";
  for (std::size_t i = 0; i < names.size(); ++i) {
    out += (i == 0 ? "" : ", ") + names[i];
  }
  return out + "]";
}

// Builds the Run state. A seed binds the (one) input's spec now (one tensor: a leaf; several: a
// record); without one, each input whose declaration (an image, or a declared shape) gives its
// spec binds now, an input in front of a model route binds now from what the route's first stage
// takes (dataflow_model_input_contract), and every other input binds at its own first push. Throws
// NeatError on a compile error.
std::unique_ptr<DataflowRunState> make_dataflow_run_state(RunCore& core, DataflowRunConfig config,
                                                          std::span<const Tensor> seed);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
