#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The Dataflow backend's build side: which runtime a Graph::build() takes
// (DataflowBackendSelect.cpp; Graph::build's four entries call DataflowGraphAccess::build before
// gst_init_once()), and whether a graph qualifies for Dataflow and with which Run configuration
// (DataflowGraphCompiler.cpp).

#include "pipeline/GraphOptions.h"
#include "pipeline/GraphReport.h"
#include "pipeline/Run.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowRun.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cv {
class Mat;
} // namespace cv

namespace simaai::neat {
class Graph;
namespace pipeline_internal {
struct ModelRouteOrigin;
struct InputRouteProcessor;
} // namespace pipeline_internal
} // namespace simaai::neat

namespace simaai::neat::runtime {

struct RunCore;
struct DataflowGraphView; // DataflowGraphCompiler.cpp: what the compiler reads of a Graph

// Friend of Graph (Graph.h): reads its composition view. Hidden explicitly, since Graph.h's forward
// declaration fixed the class's visibility before the pragma below.
struct __attribute__((visibility("hidden"))) DataflowGraphAccess {
  // The Graph's composition as the compiler needs it, read as compile_public_graph reads it.
  static DataflowGraphView view(const Graph& graph);

  // GraphOptions::verbose of the Graph, and whether GStreamer builds it as a connected graph (its
  // composition is not linear): what the progress lines of its build say.
  static const VerboseOptions& verbose(const Graph& graph);
  static bool connected(const Graph& graph);

  // Whether the Graph has a GenAI step.
  static bool genai(const Graph& graph);

  // Whether the Graph is a camera graph (a node of it is an RTSPInput): what Graph::run takes to
  // the build on Dataflow.
  static bool camera(const Graph& graph);

  // Refuses a Graph whose Output matches its branches by capture time, which GStreamer does not
  // run; a build on GStreamer asks it first.
  static void refuse_match(const Graph& graph, const char* where);

  // The mark of a Model's own build of the Graph on this thread (ModelRouteScope); null for any
  // other build.
  static std::shared_ptr<const pipeline_internal::ModelRouteOrigin>
  model_origin(const Graph& graph);

  // The Graph's input-route processor (a Model's own checks of the inputs pushed into its Graph:
  // InputRouteProcessor.h); null when it has none.
  static std::shared_ptr<const pipeline_internal::InputRouteProcessor>
  input_route(const Graph& graph);

  // nullptr: this Run is for GStreamer. Otherwise the RunCore of a Run on Dataflow. Throws when
  // the Run is for Dataflow and Dataflow does not carry it or cannot build it: nothing is built
  // on GStreamer in its place.
  static std::shared_ptr<RunCore> build(const Graph& graph, const RunOptions& opt, RunMode mode,
                                        const char* where);
  static std::shared_ptr<RunCore> build(const Graph& graph, const RunOptions& opt, RunMode mode,
                                        const TensorList& seed, const char* where);
  static std::shared_ptr<RunCore> build(const Graph& graph, const RunOptions& opt, RunMode mode,
                                        const Sample& seed, const char* where);
  static std::shared_ptr<RunCore> build(const Graph& graph, const RunOptions& opt, RunMode mode,
                                        const std::vector<cv::Mat>& seed, const char* where);

  // Graph::validate on Dataflow: whether build() with the default RunOptions, and with `seed` when
  // it is given, plans this graph, and what it plans; the code and the text of its refusal
  // otherwise. Opens nothing and leaves the Graph and its Nodes as they are. Any thread.
  static GraphReport validate(const Graph& graph, const cv::Mat* seed, const char* where);
};

#pragma GCC visibility push(hidden)

// The seed of a seeded build: the Run's representative input, which binds the (one) input's spec.
// A view of the caller's tensors, which outlive the build.
struct DataflowSeed {
  std::span<const Tensor> tensors;     ///< empty: no seed
  std::string unsupported;             ///< a seed this backend cannot carry
  std::shared_ptr<const Tensor> owned; ///< `tensors`, when they are not the caller's
  bool trial = false; ///< nothing is built: a Preproc of the program keeps its size and format
};

// The options of the graph's public Input when it qualifies with exactly one; InputOptions{}
// otherwise. What a cv::Mat seed is converted under. Defined with the runtime only.
InputOptions dataflow_seed_input_options(const Graph& graph);

#if defined(SIMANEAT_WITH_DATAFLOW)

// The error of a seed for a graph of several Inputs or none: GStreamer's own rule and text
// (connected_default_input_segment_or_throw).
[[noreturn]] void throw_no_default_input(const char* where);

// The Run configuration of `graph` under `opt` when the graph qualifies (public Inputs feeding
// public Outputs, themselves or through Models, each Output fed by one of them) and Dataflow
// carries its options and `seed`; nullopt with `why` set otherwise: who is not carried and the fact
// about it. Throws what GStreamer's build throws for a mistake both backends refuse (an endpoint
// name two endpoints share, a seed for a graph of several Inputs), naming `where`. Of
// libsima_neat's default visibility, as the functions of DataflowRoutePlan.h are, so that a unit
// test reads the plan without a device.
__attribute__((visibility("default"))) std::optional<DataflowRunConfig>
plan_dataflow_run(const Graph& graph, const RunOptions& opt, const DataflowSeed& seed,
                  const char* where, pipeline_internal::DataflowNotCarried* why);

// Plans what `input` feeds (`route`: the Input, its stages, its Output) into `input.model`, from
// the tensors of `seed` where the declaration does not give them, and puts the input's pool where
// the first stage reads it. False with `why` set when this backend does not carry it.
bool plan_dataflow_input_route(DataflowInputConfig& input, std::vector<std::shared_ptr<Node>> route,
                               const GraphOptions& options, std::span<const Tensor> seed,
                               pipeline_internal::DataflowNotCarried* why);

#endif // SIMANEAT_WITH_DATAFLOW

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
