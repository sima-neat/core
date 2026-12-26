// The Dataflow backend's graph compiler: whether a graph qualifies for Dataflow and, when it does,
// its Run configuration. A qualifying graph has public Inputs and Outputs only, each Output fed by
// exactly one Input, after the public boundaries inside it are elided as compile_public_graph
// elides them; or it is a model route (one Input, the stage nodes of a Model in a chain, one
// Output), which becomes Feed -> one operator per stage -> Fetch when the route planner carries
// its stages (DataflowModelRoute.h). Each Input becomes one Feed with one link per Output it feeds
// (a fan-out when there are several) and one Fetch per Output, on a Session of its own
// (DataflowInputPort.cpp), in one Run state (DataflowRun.cpp). Inputs may also be the branches of
// an Output that matches them by capture time (OutputOptions::match_within), or the inputs of a
// Model that does (Model::RouteOptions::match_within): what matches connect is one Session
// (DataflowMatchRun.h). Everything else (other fan-in, other nodes) is not carried:
// the compiler says who and what (DataflowNotCarried), and the build throws it
// (DataflowBackendSelect.cpp). Here: qualification, endpoint names, the mapping of RunOptions and
// OutputOptions to link depths and policies, and each Input's memory (InputOptions::memory_policy
// resolved as GStreamer's build resolves it).

#include "pipeline/runtime/DataflowGraphCompiler.h"

#include "builder/NodeContractProvider.h"
#include "model/internal/ModelManagedPreprocEnvelope.h"
#include "model/internal/ModelRouteRetarget.h"
#include "nodes/io/Input.h"
#include "nodes/io/internal/CameraInputUsb.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/ModelRouteOrigin.h"
#include "pipeline/internal/PublicInputContract.h"
#include "pipeline/internal/RealtimeLinkOptions.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/contract/PluginCompiledContracts.h"
#include "pipeline/runtime/DataflowDecodeGeometry.h"
#include "pipeline/runtime/DataflowCameraGraph.h"
#include "pipeline/runtime/DataflowMatch.h"
#include "pipeline/runtime/RunCore.h"

#if defined(SIMANEAT_WITH_DATAFLOW)
#include "pipeline/internal/DataflowRuntime.h"
#include "nodes/common/internal/QueueOptionsAccess.h"
#include "pipeline/runtime/DataflowInputBinding.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace simaai::neat::runtime {

// What the compiler reads of a Graph's private composition (Graph::CompositionView), copied out by
// its friend DataflowGraphAccess. Hidden as DataflowGraphAccess is: Core-internal.
struct __attribute__((visibility("hidden"))) DataflowGraphView {
  struct Edge {
    std::size_t from = 0;
    std::size_t to = 0;
    bool implicit = false; // Graph::add's chain (ImplicitLinear); every other edge is explicit
    GraphLinkPolicy policy = GraphLinkPolicy::Default;
    std::string stream_id;            // the edge's stream identity, or its link options'
    int max_inflight_per_stream = -1; // GraphLinkOptions' (a RealtimeLatestByStream edge's caps)
    int max_inflight_total = -1;
    std::string to_endpoint;   // the name of what it enters: of a Model's Graph, the input
    std::string from_endpoint; // and of what it leaves: of a Node without a name, its kind's
  };
  // A Model's Graph among the vertices (Model::graph()).
  struct ModelGraph {
    std::size_t vertex = 0;              // its first stage
    std::string model;                   // as its package names it
    std::vector<std::string> inputs;     // their names, in the order of a pushed frame's tensors
    std::vector<TensorConstraint> specs; // of the inputs
    InputOptions input;  // the first one's, which the Model's own build gives its Input
    OutputOptions match; // RouteOptions::match_within and reuse_last
    // FragmentBoundaryHints': per input the Preproc of an image, and preprocess.resize as set.
    std::vector<std::shared_ptr<Node>> image_inputs;
    int image_width = 0;
    int image_height = 0;
  };
  std::vector<ModelGraph> model_graphs;
  bool model_route = false; // Graph::input_route_processor_
  // That processor only checks and stamps a frame's tensors and returns them together
  // (InputRouteProcessor::forwards_tensors): the Run calls it in front of the route.
  bool route_forwards = false;
  // A Model's own build of the Graph (ModelRouteScope): every vertex between its Input and its
  // Output is a stage of that Model.
  std::shared_ptr<const pipeline_internal::ModelRouteOrigin> origin;
  // The Graph's options, as its build reads them, except the element-name prefix and suffix: the
  // ones the Graph's creator set (empty when unset; the constructor's numbered suffix names
  // GStreamer's elements only).
  GraphOptions options;
  bool linear = true;
  std::string name;
  std::vector<std::shared_ptr<Node>> vertices;
  std::vector<std::string> runtime_stages;         // kinds of runtime-stage vertices
  std::vector<std::optional<InputOptions>> inputs; // per vertex: a public Input's resolved options
  // Per vertex: the memory a Model planned for the Input it made; Unspecified for any other vertex.
  std::vector<pipeline_internal::InputMemoryTarget> input_allocations;
  std::vector<bool> model_stage; // per vertex: a node of a Model's fragment (its provenance)
  // Per vertex, an Input's: what the Node behind it says of a frame's tensors.
  std::vector<std::optional<pipeline_internal::OrderedPublicInputContract>> ordered;
  std::vector<Edge> edges;
  struct Named {
    std::size_t start = 0;
    std::size_t end = 0;
    std::string name;
    bool user_named = false;
  };
  std::vector<Named> named_fragments; // named Graph fragments, [start, end) vertex ranges
  // Graph::outputs() with the vertex each name belongs to (Graph::output_names_).
  std::vector<std::pair<std::string, std::size_t>> output_names;
  // The names GStreamer's build gives the Graph's elements: the prefix and suffix it renders them
  // with (the constructor's numbered suffix when the creator set none). What a camera's frames
  // carry as their stream (DataflowMediaSource.h).
  std::string element_prefix;
  std::string element_suffix;
};

namespace {

// A caps string without spaces and type marks, which say nothing.
std::string plain_caps(std::string caps) {
  for (const std::string_view mark : {" ", "(string)", "(int)", "(fraction)"}) {
    for (std::size_t at = 0; (at = caps.find(mark, at)) != std::string::npos;) {
      caps.erase(at, mark.size());
    }
  }
  return caps;
}

// Whether the InputOptions::caps_override of `input` only repeats what its other options state, in
// any order; it is then cleared, and a rate that they leave open becomes theirs.
bool repeats_options(InputOptions& input) {
  std::istringstream fields(plain_caps(input.caps_override));
  for (std::string field; std::getline(fields, field, ',');) {
    if (input.fps_n <= 0) {
      std::sscanf(field.c_str(), "framerate=%d/%d", &input.fps_n, &input.fps_d);
    }
    if (input.payload_type != PayloadType::Image ||
        (field != "video/x-raw" && field != "format=" + input.format.str() &&
         field != "width=" + std::to_string(input.width) &&
         field != "height=" + std::to_string(input.height) &&
         field != "framerate=" + std::to_string(input.fps_n) + "/" + std::to_string(input.fps_d))) {
      return false;
    }
  }
  input.caps_override.clear();
  return true;
}

// Whether `caps`, an InputOptions::caps_override, is the documented one of a frame of several
// tensors: it says nothing that this backend does not do with such a frame anyway.
bool states_tensor_list(const std::string& caps) {
  return plain_caps(caps) ==
         "application/vnd.simaai.tensor,representation=tensor-set,storage=tensorbuffer";
}

// The Model's Graph that `fragment` of `vertices` is; none for another fragment.
std::optional<DataflowGraphView::ModelGraph>
model_graph(const FragmentPlan& fragment, std::span<const std::shared_ptr<Node>> vertices) {
  const ModelRouteOptionsProvenance& route = fragment.provenance.model_route;
  if (!route.present || !fragment.boundary_hints) {
    return std::nullopt;
  }
  const FragmentBoundaryHints& hints = *fragment.boundary_hints;
  DataflowGraphView::ModelGraph out;
  out.vertex = fragment.graph_start;
  if (out.vertex < vertices.size() &&
      dynamic_cast<const Input*>(vertices[out.vertex].get()) != nullptr) {
    ++out.vertex; // RouteOptions::include_input
  }
  out.model = hints.model_name;
  out.inputs = hints.ingress_endpoint_names;
  out.specs = hints.ingress_specs;
  if (!hints.ingress_inputs.empty()) {
    out.input = hints.ingress_inputs.front();
  }
  out.match.match_within = route.match_within;
  out.match.reuse_last = route.reuse_last;
  out.image_inputs = hints.image_inputs;
  out.image_width = hints.image_width;
  out.image_height = hints.image_height;
  return out;
}

} // namespace

DataflowGraphView DataflowGraphAccess::view(const Graph& graph) {
  const auto composition = graph.composition_view_for_internal_compile();
  DataflowGraphView out;
  out.model_route = static_cast<bool>(graph.input_route_processor_);
  out.route_forwards = out.model_route && graph.input_route_processor_->forwards_tensors();
  out.linear = composition.linear;
  out.options = composition.options;
  out.options.element_name_prefix = graph.composition_->creator_names.prefix;
  out.options.element_name_suffix = graph.composition_->creator_names.suffix;
  out.element_prefix = graph.opt_.element_name_prefix;
  out.element_suffix = graph.opt_.element_name_suffix;
  out.name = composition.graph_name;
  out.output_names = graph.output_names_();
  out.vertices = composition.vertices;
  for (const auto& stage : composition.runtime_vertices) {
    if (stage) {
      out.runtime_stages.push_back(stage->kind());
    }
  }
  out.inputs.resize(composition.vertices.size());
  out.ordered.resize(composition.vertices.size());
  out.input_allocations.reserve(composition.vertices.size());
  for (const auto& vertex : graph.composition_->vertices) {
    out.input_allocations.push_back(vertex.input_allocation);
  }
  for (std::size_t vertex = 0; vertex < composition.vertices.size(); ++vertex) {
    if (dynamic_cast<const Input*>(composition.vertices[vertex].get())) {
      // The options compile_public_graph gives this Input.
      out.inputs[vertex] = pipeline_internal::public_input_options(composition, vertex);
      if (!out.model_route) {
        try {
          out.ordered[vertex] =
              pipeline_internal::ordered_public_input_contract(composition, vertex);
        } catch (const std::exception&) {
          // The Node's options are wrong: its contract says so when the route is planned.
        }
      }
    }
  }
  out.model_stage.assign(composition.vertices.size(), false);
  out.origin = pipeline_internal::ModelRouteScope::of(graph);
  if (out.origin) {
    for (std::size_t vertex = 0; vertex < composition.vertices.size(); ++vertex) {
      const Node* node = composition.vertices[vertex].get();
      out.model_stage[vertex] =
          node && !dynamic_cast<const Input*>(node) && !dynamic_cast<const Output*>(node);
    }
  }
  for (const auto& fragment : composition.fragments) {
    if (std::optional<DataflowGraphView::ModelGraph> model =
            model_graph(fragment, composition.vertices)) {
      out.model_graphs.push_back(std::move(*model));
    }
    // Model::preprocess(), inference(), postprocess() and graph() attach the model's identity to
    // the vertices they add (ModelAccess::build_stage_graph_fragment).
    if (fragment.provenance.model_id.empty()) {
      continue;
    }
    for (std::size_t vertex = fragment.graph_start;
         vertex < fragment.graph_end && vertex < out.model_stage.size(); ++vertex) {
      out.model_stage[vertex] = true;
    }
  }
  for (const auto& edge : composition.edges) {
    out.edges.push_back(
        {edge.from, edge.to, edge.kind == Graph::CompositionEdgeKind::ImplicitLinear,
         edge.link_options.policy,
         edge.stream_id.empty() ? edge.link_options.stream_id : edge.stream_id,
         edge.link_options.max_inflight_per_stream, edge.link_options.max_inflight_total,
         edge.endpoint ? edge.endpoint->to_endpoint : std::string(),
         edge.endpoint ? edge.endpoint->from_endpoint : std::string()});
  }
  for (const auto& named : composition.named_fragments) {
    out.named_fragments.push_back({named.start, named.end, named.name, named.user_named});
  }
  return out;
}

const VerboseOptions& DataflowGraphAccess::verbose(const Graph& graph) {
  return graph.opt_.verbose;
}

bool DataflowGraphAccess::connected(const Graph& graph) {
  return graph.composition_ && !graph.composition_->is_linear();
}

bool DataflowGraphAccess::genai(const Graph& graph) {
  return graph.composition_ && graph.composition_->has_runtime_vertices();
}

bool DataflowGraphAccess::camera(const Graph& graph) {
  if (!graph.composition_) {
    return false;
  }
  const auto composition = graph.composition_view_for_internal_compile();
  return std::any_of(composition.vertices.begin(), composition.vertices.end(),
                     [](const auto& node) {
                       return node && dataflow_camera_node(*node) == DataflowCameraNode::Source;
                     });
}

void DataflowGraphAccess::refuse_match(const Graph& graph, const char* where) {
  if (!graph.composition_) {
    return;
  }
  for (const auto& vertex : graph.composition_->vertices) {
    const auto* output = dynamic_cast<const Output*>(vertex.pipeline_node.get());
    if (output && sets_match(output->options())) {
      const std::string& name = output->endpoint_name();
      throw_match_mistake(where ? where : "Graph::build",
                          match_on_gstreamer({name.empty() ? "output" : name}, output->options()));
    }
  }
  const auto composition = graph.composition_view_for_internal_compile();
  for (const auto& fragment : composition.fragments) {
    if (const auto model = model_graph(fragment, composition.vertices);
        model && (sets_match(model->match) || !model->image_inputs.empty())) {
      const MatchSubject subject{model->model, true};
      throw_match_mistake(where ? where : "Graph::build",
                          sets_match(model->match) ? match_on_gstreamer(subject, model->match)
                                                   : several_images_on_gstreamer(subject));
    }
  }
}

std::shared_ptr<const pipeline_internal::ModelRouteOrigin>
DataflowGraphAccess::model_origin(const Graph& graph) {
  return pipeline_internal::ModelRouteScope::of(graph);
}

std::shared_ptr<const pipeline_internal::InputRouteProcessor>
DataflowGraphAccess::input_route(const Graph& graph) {
  return model_origin(graph) ? graph.input_route_processor_ : nullptr;
}

#if defined(SIMANEAT_WITH_DATAFLOW)

namespace {

namespace df = pipeline_internal::df;
using pipeline_internal::DataflowNotCarried;

// A node as a refusal names it: its kind and its label. A source's label is its URL: the
// credentials in it never reach a refusal (`user:password@` becomes `<redacted>@`, as
// GStreamer's errors print a source).
std::string node_text(const Node& node) {
  const std::string label = dataflow_node_label(node);
  // A VideoSender's first node has a kind of its own; the program placed the sender.
  const std::string kind =
      node.kind().starts_with("VideoSenderRawIngress") ? "VideoSender" : node.kind();
  return label.empty() ? kind : kind + " '" + label + "'";
}

// Why this backend does not run a Node that is no stage, and what the program does instead.
std::string node_fact(const std::string& kind) {
  const auto one_of = [&kind](std::initializer_list<std::string_view> kinds) {
    return std::find(kinds.begin(), kinds.end(), kind) != kinds.end();
  };
  if (kind.starts_with("VideoSenderRawIngress") ||
      one_of({"SimaEncode", "H264EncodeSW", "H264EncodeSima", "H264Packetize", "H265Packetize",
              "JpegPacketize", "UdpOutput", "JpegRtpUdpSink"})) {
    return "this backend sends a camera's own H.264 or H.265 stream (groups::RtspEncodedInput into "
           "a groups::VideoSender made with VideoSenderOptions::Passthrough) and the video that it "
           "encodes itself, on the hardware encoder, from a camera's decoded frames or from frames "
           "pushed into an Input (VideoSenderOptions::FromRaw): use one of these, or end the graph "
           "in an Output and send what you pull in the program";
  }
  if (one_of({"FileInput", "StillImageInput", "HttpSource", "MultipartJpegDemux"})) {
    return "this backend reads the H.264 video of MP4 and MOV files (nodes::groups::"
           "VideoInputGroup) and the Motion JPEG of an HTTP camera (nodes::groups::"
           "HttpMjpegDecodedInput), each up to its decoder, no other file and no other HTTP "
           "address: put another video file's H.264 into an MP4 file (ffmpeg -i input -c copy "
           "output.mp4), or read an image in the program (cv::imread) and push it, "
           "Tensor::from_cv_mat, into an Input";
  }
  if (one_of({"ImageDecode", "JpegDecode", "JpegParse", "H264Decode", "H264Parse", "H265Parse",
              "SimaDecode"})) {
    return "this backend decodes the stream of a camera and the H.264 video of an MP4 or MOV file "
           "(nodes::groups::VideoInputGroup) only: decode in the program (cv::imdecode for a JPEG) "
           "and push each frame, Tensor::from_cv_mat, into an Input";
  }
  if (one_of({"VideoConvert", "VideoScale", "CapsRaw"})) {
    return std::string(kind == "CapsRaw" ? "it states the format and size of a GStreamer stream"
                                         : "it is a GStreamer converter") +
           ": use nodes::ColorConvert to change the format and nodes::Resize to change the size; "
           "both run on the EV74";
  }
  if (kind == "VideoRate") {
    return "it limits a camera's decoded frames, right behind the decoder (or its Queue): push "
           "fewer frames, or pull only the newest one (OutputOptions::Latest())";
  }
  if (kind == "CustomNode") {
    return "it is a GStreamer fragment, and this backend runs no GStreamer element";
  }
  return "the backend runs Inputs, Outputs, cameras, Models and Nodes that run a kernel";
}

// An Output that several nodes feed, and that says neither how it combines nor how it matches
// them: refused by both backends.
MatchMistake several_producers(const std::string& output) {
  return {error_codes::kPipelineShape,
          "Output \"" + output +
              "\" has multiple producers, and nothing says which of their items belong together",
          "set OutputOptions::combine_policy to CombinePolicy::ByFrame or CombinePolicy::ByPts, or "
          "OutputOptions::match_within to match them by capture time; or give each its own Output"};
}

// The graph as a subject, for a fact that is no one node's.
constexpr const char* kThisGraph = "this graph";

// ---- qualification -----------------------------------------------------------------------------
// The public endpoints of a qualifying graph, and who feeds whom.
struct Qualification {
  DataflowNotCarried declined;       // empty: qualifies
  std::vector<std::size_t> inputs;   // public Input vertices, vertex order
  std::vector<std::size_t> outputs;  // public Output vertices, vertex order
  std::vector<std::size_t> producer; // per output (index into outputs): its input (into inputs)
  std::vector<bool> latest;          // per output: a RealtimeLatestByStream link beside others
  // A model route: the model's stage vertices in chain order, between the one Input and the
  // one Output (or the camera's decoder and the Output); empty otherwise.
  std::vector<std::size_t> stages;
  // A Model behind an Input that also feeds something else, or whose results are matched: its stage
  // vertices in chain order, and the Outputs its last one feeds (vertices; some may match).
  struct Model {
    std::size_t input = 0; // into inputs
    std::vector<std::size_t> stages;
    std::vector<std::size_t> outputs;
  };
  std::vector<Model> models;
  std::vector<std::string> queue_texts; // every Queue node, for messages
  std::size_t queued = 0;               // what those hold together that state it
  // A camera graph (DataflowCameraGraph.h, DataflowMediaSource.h): its chains, merges and
  // components; empty otherwise. Such a graph has no public Input but those of its merges and its
  // matches.
  CameraGraph camera;
  // An Output that sets match_within, or a combine_policy (`policy`: ByFrame or ByPts), or a Model
  // whose inputs come from different branches (`model`): matched by its RouteOptions' match_within,
  // or without it by frame_id (`policy`: ByFrame). And what is connected to it.
  struct Match {
    // What gives a branch's items: the vertex, and which Input (of `inputs`), Model (of `models`)
    // or camera (of camera.chains) that is.
    struct Source {
      std::size_t vertex = 0;
      DataflowMatchConfig::From from = DataflowMatchConfig::From::Input;
      std::size_t index = 0;
      std::vector<std::shared_ptr<Node>> queues = {}; // in front of the match
      int fps = 0;                                    // DataflowMatchConfig::Branch::fps
    };
    std::size_t vertex = 0;            // the Output's, or the Model's first stage
    std::string name;                  // the Output's or the Model's, for messages
    std::vector<MatchBranch> branches; // in the order they were connected
    std::vector<Source> sources;       // per branch
    std::vector<std::size_t> edges;    // per branch: the edge that orders it
    std::vector<std::size_t> into;     // per branch: its edge into `vertex`, in a Combine's order
    std::vector<std::size_t> outputs;  // where the matches go (into `outputs`)
    CombinePolicy policy = CombinePolicy::None;
    const DataflowGraphView::ModelGraph* model = nullptr; // null: an Output
    // The Model's; or, behind an Output, the program's own Nodes that its matches go on into. In
    // chain order.
    std::vector<std::size_t> stages;
    MatchSubject subject() const {
      return {name, model != nullptr};
    }
    // Its branch `branch` in a text.
    std::string branch_text(const std::string& branch) const {
      return (model ? "input \"" : "branch \"") + branch + "\" of " + subject().text();
    }
  };
  std::vector<Match> matches;
  // Per vertex: the Queues in front of it, which are no stages but the depth of its link. (Those in
  // front of a match are its Sources'.)
  std::vector<std::vector<std::shared_ptr<Node>>> queues;
  // Each fed by one camera (CameraChain::senders), or by one public Input (DataflowSender::input).
  std::vector<DataflowSender> senders;
  std::optional<MatchMistake> mistake; // the application's, thrown as it is
  // Whether `vertex` is an Output, or the first stage of a Model, that matches: what is connected
  // to it is a branch.
  bool matching(std::size_t vertex) const {
    return std::any_of(matches.begin(), matches.end(),
                       [vertex](const Match& match) { return match.vertex == vertex; });
  }
};

// The name of an Output that matches, for messages: its own, or the one the Graph lists for it.
std::string match_output_name(const DataflowGraphView& view, std::size_t vertex) {
  const std::string& own = static_cast<const Output&>(*view.vertices[vertex]).endpoint_name();
  if (!own.empty()) {
    return own;
  }
  const auto listed = std::find_if(view.output_names.begin(), view.output_names.end(),
                                   [vertex](const auto& entry) { return entry.second == vertex; });
  return listed == view.output_names.end() ? "output" : listed->first;
}

// The match_within and reuse_last of `match`: the Output's, or the Model's.
const OutputOptions& match_options(const DataflowGraphView& view,
                                   const Qualification::Match& match) {
  return match.model ? match.model->match
                     : static_cast<const Output&>(*view.vertices[match.vertex]).options();
}

// The public endpoints of the graph and who feeds whom, after compile_public_graph's boundary
// elision (normalize_public_boundaries_for_execution): an
// Input with an explicit upstream connection and an Output with an explicit downstream connection
// are internal boundary declarations (a Branch's, a connected fragment's), not endpoints, and an
// edge into one continues along its outgoing edges. What is left must be public Inputs feeding
// public Outputs, each Output fed by exactly one Input: one Feed per Input, one link and one
// Fetch per Output it feeds. In a build that has the MLA operator an Input also feeds Models, each
// one line of stage nodes (Model::inference() alone, or Model::preprocess(), inference(),
// postprocess()) whose results go to Outputs. A Node of the program's own that describes what it
// runs (NodeContractProvider: Preproc, SimaBoxDecode, Dequant) is such a stage too, with a Model's
// or alone. One Input, one Model and one Output are a route of their own (`stages`); an Input that
// feeds anything beside its Model shares a Session (`models`).
// Whether those nodes are stages this backend runs is the planner's question (derive_config).
Qualification qualify(const DataflowGraphView& view) {
  Qualification q;
  const auto decline = [&q](std::string subject, std::string fact) {
    q.declined.subject = std::move(subject);
    q.declined.fact = std::move(fact);
  };
  for (std::size_t vertex = 0; vertex < view.vertices.size(); ++vertex) {
    const auto* output = dynamic_cast<const Output*>(view.vertices[vertex].get());
    if (!output) {
      continue;
    }
    const std::string name = match_output_name(view, vertex);
    if (const CombinePolicy policy = output->options().combine_policy;
        policy != CombinePolicy::None && !sets_match(output->options())) {
      if (std::count_if(view.edges.begin(), view.edges.end(),
                        [vertex](const auto& edge) { return edge.to == vertex; }) < 2) {
        continue; // nothing to combine: a plain Output, as on GStreamer
      }
      if (policy == CombinePolicy::RoundRobin) {
        decline("Output \"" + name + "\"",
                "its CombinePolicy::RoundRobin forwards the items of its inputs one by one: give "
                "each input an Output of its own, or join their items with CombinePolicy::ByFrame "
                "or CombinePolicy::ByPts");
        return q;
      }
      q.matches.push_back({.vertex = vertex, .name = name, .policy = policy});
      continue;
    }
    if (!sets_match(output->options())) {
      continue;
    }
    q.mistake =
        match_options_mistake({name}, output->options(), view.origin || view.model_stage[vertex]);
    if (q.mistake) {
      return q;
    }
    q.matches.push_back({.vertex = vertex, .name = name});
  }
  bool model_matches = false;
  for (const DataflowGraphView::ModelGraph& model : view.model_graphs) {
    std::vector<std::string> connected;
    for (const DataflowGraphView::Edge& edge : view.edges) {
      if (edge.to == model.vertex && !edge.implicit) {
        connected.push_back(edge.to_endpoint);
      }
    }
    q.mistake = model_inputs_mistake({model.model, true}, model.match, model.inputs, connected);
    if (q.mistake) {
      return q;
    }
    if (model.match.match_within || (model.inputs.size() > 1U && !connected.empty())) {
      // Without match_within the inputs of a frame are those of one frame_id, as on GStreamer.
      model_matches = true;
      q.matches.push_back(
          {.vertex = model.vertex,
           .name = model.model,
           .policy = model.match.match_within ? CombinePolicy::None : CombinePolicy::ByFrame,
           .model = &model});
    } else if (!model.image_inputs.empty()) {
      q.mistake = several_images({model.model, true});
      return q;
    }
  }
  // A Graph whose Model processes its own input. A Model's own build of a model whose inputs
  // are checked, stamped and handed on together qualifies as any model route does: the Run calls
  // those checks in front of the route (DataflowRun.cpp). Not carried: such a Graph that is not a
  // Model's own build, a model whose inputs are each prepared by a pipeline of their own, and
  // one whose input goes to the MLA as it is pushed.
  if (model_matches && !view.route_forwards) {
    q.mistake = model_without_common_stage(q.matches.back().subject());
    return q;
  }
  if (view.model_route && !model_matches && !(view.origin && view.route_forwards)) {
    if (!view.origin) {
      decline(kThisGraph,
              "its Model processes its own input (Model::graph() with an input route): run it with "
              "Model::build, and push its results into an Input with the stamp of their frame");
    } else if (view.origin->direct_mla) {
      decline("model " + view.origin->model,
              "its input tensor goes to the MLA as it is pushed, with no stage in front of the "
              "MLA");
    } else {
      decline("model " + view.origin->model,
              "its " + std::to_string(view.origin->inputs) +
                  " inputs are each prepared by a pipeline of their own before they are joined "
                  "(no one pre stage in front of the MLA)");
    }
    return q;
  }
  if (!view.runtime_stages.empty()) {
    // The library's runtime stages are its GenAI ones. One alone is built before this is asked
    // (genai_step_plan in DataflowBackendSelect.cpp).
    decline("step " + view.runtime_stages.front() + " with other nodes in its Graph",
            "build the GenAI fragment as a Graph of its own and the other nodes as a second Graph "
            "with an Output, both in this program. For images, end the second Graph in "
            "nodes::ColorConvert({.output_format = ImageFormat::RGB}) and nodes::Output(\"rgb\"), "
            "pull each image from \"rgb\" and push it into the Input \"image\" of the GenAI Run");
    return q;
  }
  const std::size_t n = view.vertices.size();
  enum class Kind { None, In, Out, Fragment, Camera, Caps, Rate, Queue, Sender };
  std::vector<Kind> kind(n, Kind::None);
  std::vector<std::size_t> fragments;
  // A camera graph: its source and the nodes of the chain behind it (DataflowMediaSource.h).
  const bool camera = std::any_of(view.vertices.begin(), view.vertices.end(), [](const auto& node) {
    return node && dataflow_camera_node(*node) == DataflowCameraNode::Source;
  });
  std::vector<std::size_t> sources;
  // A video sender is one vertex, the first of its nodes; the others are no part of the graph here.
  std::vector<DataflowSenderEdge> edges;
  for (const DataflowGraphView::Edge& edge : view.edges) {
    edges.push_back(
        {edge.from, edge.to, edge.policy == GraphLinkPolicy::Default && edge.stream_id.empty()});
  }
  q.senders = dataflow_senders(view.vertices, edges, &q.declined);
  if (q.declined) {
    return q;
  }
  std::vector<bool> sending(n, false);
  for (const DataflowSender& sender : q.senders) {
    for (const std::size_t vertex : sender.vertices) {
      sending[vertex] = true;
    }
    kind[sender.vertices.front()] = Kind::Sender;
  }
  const auto drops = [&view](std::size_t queue) {
    const OverflowPolicy policy = nodes_internal::queue_of(*view.vertices[queue])->overflow_policy;
    return policy == OverflowPolicy::KeepLatest || policy == OverflowPolicy::DropIncoming;
  };
  // The decoder (or the CameraInput) above a vertex, up the edges into it; n when there is none.
  // With `passed`: right behind it, with nothing between the two but connections, Queues and the
  // nodes of a frame rate, which go into `passed`, and no other node into them.
  const auto decoder_above = [&view, n](std::size_t vertex,
                                        std::vector<std::size_t>* passed = nullptr) {
    for (std::size_t hops = 0; hops < n; ++hops) {
      const auto into = [vertex](const auto& edge) { return edge.to == vertex; };
      const auto in = std::find_if(view.edges.begin(), view.edges.end(), into);
      if (in == view.edges.end() || (passed && std::count_if(in, view.edges.end(), into) != 1)) {
        break;
      }
      vertex = in->from;
      const Node* const above = view.vertices[vertex].get();
      if (above && (dataflow_camera_node(*above) == DataflowCameraNode::Decoder ||
                    above->kind() == "CameraInput")) {
        return vertex;
      }
      if (passed && above && (nodes_internal::queue_of(*above) || dataflow_rate_node(*above))) {
        passed->push_back(vertex);
      } else if (passed && !dynamic_cast<const Input*>(above) &&
                 !dynamic_cast<const Output*>(above)) {
        break;
      }
    }
    return n;
  };
  // The frames of the camera chain a vertex is in: its decoder's (NV12 when it has none).
  const auto chain_frames = [&](std::size_t vertex) -> std::string_view {
    const std::size_t decoder = decoder_above(vertex);
    return decoder < n ? dataflow_camera_frames(*view.vertices[decoder]) : "NV12";
  };
  std::vector<std::map<std::size_t, bool>> caps_behind(n); // a decoder's (CameraChain::caps)
  std::vector<int> limit(n, 0); // the rate that a CapsRaw behind a VideoRate limits a camera to
  // Whether `vertex` is a VideoRate or a CapsRaw that this backend carries: behind a camera's
  // decoder, or a VideoRate, and a CapsRaw behind that, behind a CameraInput that gives frames.
  const auto carried_rate_node = [&](std::size_t vertex) {
    const Node& node = *view.vertices[vertex];
    std::vector<std::size_t> passed;
    const std::size_t decoder =
        camera && dataflow_rate_node(node) ? decoder_above(vertex, &passed) : n;
    if (decoder == n) {
      return false;
    }
    const auto* const usb =
        simaai::neat::internal::camera::usb_camera_input_options(*view.vertices[decoder]);
    if (node.kind() == "VideoRate") {
      return !usb || dataflow_local_camera_format(*usb) != "MJPEG";
    }
    const bool limits = std::ranges::any_of(
        passed, [&view](std::size_t v) { return view.vertices[v]->kind() == "VideoRate"; });
    if (!limits && view.vertices[decoder]->kind() == "CameraInput") {
      return false;
    }
    limit[vertex] = limits ? std::max(dataflow_camera_caps(node)->fps_num, 0) : 0;
    caps_behind[decoder].emplace(vertex, limits);
    return true;
  };
  for (std::size_t vertex = 0; vertex < n; ++vertex) {
    const auto& node = view.vertices[vertex];
    if (!node || sending[vertex]) {
      continue;
    }
    const std::optional<QueueOptions> queue = nodes_internal::queue_of(*node);
    if (queue) {
      const std::optional<int> most = queue->max_buffers;
      if (most && *most < 1) { // of a loaded Graph: nodes::Queue takes no such one
        decline("node " + node_text(*node),
                "QueueOptions::max_buffers in its text is no whole number above 0");
        return q;
      }
      q.queue_texts.push_back(node_text(*node) + " (QueueOptions::max_buffers " +
                              (most ? "= " + std::to_string(*most) : "unset") + ")");
      q.queued += static_cast<std::size_t>(most.value_or(0));
    }
    if (dynamic_cast<const Input*>(node.get())) {
      kind[vertex] = Kind::In;
    } else if (dynamic_cast<const Output*>(node.get())) {
      kind[vertex] = Kind::Out;
    } else if (node->kind() == "UsbCameraInput") {
      // GStreamer's USB camera node: this backend carries the camera as a
      // CameraInput.
      decline("node " + node_text(*node),
              "it is the GStreamer backend's USB camera node; on this backend use "
              "nodes::CameraInput with CameraTransport::USB and the same camera ID");
      return q;
    } else if (node->kind() == "FileInput" &&
               std::ranges::none_of(view.edges, [&](const DataflowGraphView::Edge& edge) {
                 const Node* const next = view.vertices[edge.to].get();
                 return edge.from == vertex && next && next->kind() == "VideoTrackSelect";
               })) {
      decline("node " + node_text(*node), node_fact(node->kind())); // no MP4 or MOV file's chain
      return q;
    } else if (carried_rate_node(vertex)) {
      kind[vertex] = node->kind() == "VideoRate" ? Kind::Rate : Kind::Caps;
    } else if (camera && dataflow_camera_node(*node) != DataflowCameraNode::None) {
      kind[vertex] = Kind::Camera;
      if (dataflow_camera_node(*node) == DataflowCameraNode::Source) {
        sources.push_back(vertex);
      }
    } else if (std::string fact =
                   camera ? dataflow_camera_node_fact(*node, chain_frames(vertex)) : std::string();
               !fact.empty()) {
      decline("node " + node_text(*node), std::move(fact));
      return q;
    } else if (queue) {
      if (drops(vertex)) {
        decline("node " + node_text(*node),
                "it drops frames (QueueOptions::overflow_policy), and frames lost there are not "
                "counted: let it block, and drop at the push (RunOptions::overflow_policy)");
        return q;
      }
      kind[vertex] = Kind::Queue;
    } else if (dataflow_has_model_route() &&
               dynamic_cast<const NodeContractProvider*>(node.get())) {
      // A Node that describes what it runs, a Model's or the program's own: a stage.
      kind[vertex] = Kind::Fragment;
      fragments.push_back(vertex);
    } else {
      decline("node " + node_text(*node), node_fact(node->kind()));
      return q;
    }
  }
  const auto text = [&](std::size_t vertex) {
    return view.vertices[vertex] ? node_text(*view.vertices[vertex])
                                 : std::string("an empty vertex");
  };
  std::vector<std::size_t> explicit_in(n);
  std::vector<std::size_t> explicit_out(n);
  std::vector<std::vector<std::size_t>> outgoing(n);
  for (std::size_t e = 0; e < view.edges.size(); ++e) {
    const auto& edge = view.edges[e];
    if (edge.from >= n || edge.to >= n) {
      decline(kThisGraph, "a composition edge references an invalid vertex");
      return q;
    }
    outgoing[edge.from].push_back(e);
    if (!edge.implicit) {
      ++explicit_in[edge.to];
      ++explicit_out[edge.from];
    }
  }
  std::vector<bool> elide(n, false);
  q.queues.resize(n);
  // A public endpoint's index in q.inputs / q.outputs; read only for public endpoints.
  std::vector<std::size_t> input_of(n);
  std::vector<std::size_t> output_of(n);
  for (std::size_t vertex = 0; vertex < n; ++vertex) {
    elide[vertex] = (kind[vertex] == Kind::In && explicit_in[vertex] > 0U) ||
                    (kind[vertex] == Kind::Out && explicit_out[vertex] > 0U) ||
                    kind[vertex] == Kind::Queue || kind[vertex] == Kind::Caps ||
                    kind[vertex] == Kind::Rate;
    if (elide[vertex]) {
      continue;
    }
    if (kind[vertex] == Kind::In) {
      input_of[vertex] = q.inputs.size();
      q.inputs.push_back(vertex);
    } else if (kind[vertex] == Kind::Out) {
      output_of[vertex] = q.outputs.size();
      q.outputs.push_back(vertex);
    }
  }
  if (q.inputs.empty() && !camera) {
    decline(kThisGraph, "it has no public Input (a source graph)");
    return q;
  }
  if (q.outputs.empty() && q.senders.empty()) {
    decline(kThisGraph, "it has no public Output: add nodes::Output() as its last node, and pull "
                        "from it");
    return q;
  }

  // Every edge leaving a vertex that is not elided, followed through the elided boundaries it
  // enters, to the endpoint it reaches.
  // In a camera graph a link may pass one GraphLinkPolicy::RealtimeLatestByStream edge (several
  // cameras into one consumer: a merge); `link_realtime` keeps that edge per link (kNoEdge: none),
  // and `link_fps` the frame rate that a VideoRate limits it to (0: none).
  constexpr std::size_t kNoEdge = static_cast<std::size_t>(-1);
  std::vector<std::pair<std::size_t, std::size_t>> links;
  std::vector<std::size_t> link_realtime;
  std::vector<int> link_fps;
  // The Outputs and Inputs a link passes, and where it starts, name it as a branch of a match
  // (`name`: the last one's). Once in a matching Output (`match`, into q.matches), it is a branch
  // of that match: no link of its own from an Input, and from a camera or a Model a link to the
  // matching Output, which ends its chain there.
  constexpr std::size_t kNoMatch = static_cast<std::size_t>(-1);
  struct Path {
    std::size_t start;
    std::string name;
    std::size_t realtime = kNoEdge;
    std::size_t match = kNoMatch;
    std::size_t first = 0;   // its first edge, which orders a Combine's branches, as on GStreamer
    std::string leaves = {}; // what its last connection leaves, as GStreamer names a branch of a
                             // Combine that has no name
    std::vector<std::shared_ptr<Node>> queues = {}; // the Queues since `start`, or its match
    int fps = 0;                                    // link_fps
  };
  const auto endpoint_name = [&](std::size_t vertex) {
    const Node* node = view.vertices[vertex].get();
    const auto* input = dynamic_cast<const Input*>(node);
    const auto* output = dynamic_cast<const Output*>(node);
    return input ? input->endpoint_name() : output ? output->endpoint_name() : std::string();
  };
  // `path` reaches the vertex of the match `m` by the edge `e`: its branch; false when it cannot be
  // one.
  const auto add_branch = [&](Path& path, std::size_t m, std::size_t e) {
    Qualification::Match& match = q.matches[m];
    const DataflowGraphView::Edge& edge = view.edges[e];
    if (path.match != kNoMatch) {
      decline(q.matches[path.match].subject().text(),
              "its matches go on into " + match.subject().text() +
                  " (another match): join all of their inputs in one " +
                  (match.policy == CombinePolicy::None ? "Output" : "graphs::Combine"));
      return false;
    }
    if (path.name.empty() && match.policy != CombinePolicy::None) {
      path.name = path.leaves;
    }
    const std::string from = path.name.empty() ? text(path.start) : "\"" + path.name + "\"";
    if (match.model) {
      path.name = edge.to_endpoint;
    }
    const std::string branch = match.branch_text(path.name);
    if (edge.policy != GraphLinkPolicy::Default) {
      q.mistake = {error_codes::kOptionOutOfRange,
                   "the link of " + from + " into " +
                       (match.model ? branch : match.subject().text()) +
                       " has a GraphLinkPolicy, and a match keeps its own items",
                   "connect it without options"};
      return false;
    }
    if (path.realtime != kNoEdge) {
      decline(branch, "it joins several cameras (GraphLinkPolicy::RealtimeLatestByStream), and a "
                      "branch of a match is one source: connect each camera to \"" +
                          match.name + "\" by itself");
      return false;
    }
    const std::size_t into = e;
    if (match.policy != CombinePolicy::None) {
      e = path.first;
    }
    const auto at =
        std::upper_bound(match.edges.begin(), match.edges.end(), e) - match.edges.begin();
    match.branches.insert(match.branches.begin() + at, {path.name, text(path.start)});
    match.sources.insert(
        match.sources.begin() + at,
        {.vertex = path.start, .queues = std::exchange(path.queues, {}), .fps = path.fps});
    match.edges.insert(match.edges.begin() + at, e);
    match.into.insert(match.into.begin() + at, into);
    path.match = m;
    if (kind[path.start] != Kind::In) {
      links.emplace_back(path.start, match.vertex);
      link_realtime.push_back(kNoEdge);
      link_fps.push_back(path.fps);
    }
    return true;
  };
  std::vector<bool> visiting(n, false);
  std::function<bool(Path, std::size_t)> follow = [&](Path path, std::size_t e) {
    const auto& edge = view.edges[e];
    if (!edge.from_endpoint.empty()) {
      path.leaves = edge.from_endpoint;
    }
    const auto matching =
        std::find_if(q.matches.begin(), q.matches.end(),
                     [&edge](const auto& match) { return match.vertex == edge.to; });
    if (matching != q.matches.end() &&
        !add_branch(path, static_cast<std::size_t>(matching - q.matches.begin()), e)) {
      return false;
    }
    if (matching != q.matches.end() && matching->model) {
      return true; // the Model's stages follow the match: links of their own
    }
    if (edge.policy != GraphLinkPolicy::Default) {
      if (edge.policy != GraphLinkPolicy::RealtimeLatestByStream ||
          (camera ? path.realtime != kNoEdge : !q.matches.empty())) {
        decline(kThisGraph, "a link of it has a policy other than GraphLinkPolicy::Default");
        return false;
      }
      path.realtime = e;
    } else if (!edge.stream_id.empty() && (camera || !q.matches.empty())) {
      decline(kThisGraph, "a link of it has a stream_id ('" + edge.stream_id + "')" +
                              (camera ? "" : ": set Sample::stream_id of what you push instead"));
      return false;
    }
    const std::size_t to = edge.to;
    if (!elide[to] && path.match != kNoMatch) {
      Qualification::Match& match = q.matches[path.match];
      if (kind[to] == Kind::Fragment) { // a link of its own, of all the branches' paths
        if (std::ranges::count(links, std::pair{match.vertex, to}) == 0) {
          links.emplace_back(match.vertex, to);
          link_realtime.push_back(kNoEdge);
          link_fps.push_back(0);
          q.queues[to] = path.queues;
        }
        return true;
      }
      if (kind[to] != Kind::Out) {
        decline("Output \"" + match.name + "\"",
                "its matches go on into node " + text(to) +
                    ", and on this backend a match goes to Outputs and Nodes that run a kernel");
        return false;
      }
      if (std::find(match.outputs.begin(), match.outputs.end(), output_of[to]) ==
          match.outputs.end()) {
        match.outputs.push_back(output_of[to]);
      }
      q.queues[to] = path.queues;
      return true;
    }
    if (!elide[to]) {
      links.emplace_back(path.start, to);
      link_realtime.push_back(path.realtime);
      link_fps.push_back(path.fps);
      q.queues[to] = path.queues;
      return true;
    }
    if (visiting[to]) {
      decline(kThisGraph, "its public boundary declarations form a cycle");
      return false;
    }
    if (outgoing[to].empty()) {
      decline("node " + text(to), "it is an internal boundary that leads to no endpoint");
      return false;
    }
    if (path.match == kNoMatch && !endpoint_name(to).empty()) {
      path.name = endpoint_name(to);
    }
    if (limit[to] > 0 && path.fps > 0 && path.fps != limit[to]) {
      decline("node " + text(to), "a VideoRate in front of it states another rate: set one");
      return false;
    }
    path.fps = std::max(path.fps, limit[to]);
    if (kind[to] == Kind::Queue || kind[to] == Kind::Caps || kind[to] == Kind::Rate) {
      path.name.clear(); // a branch from here is this node's, as on GStreamer
    }
    if (kind[to] == Kind::Queue) {
      path.queues.push_back(view.vertices[to]);
    }
    visiting[to] = true;
    for (const std::size_t next : outgoing[to]) {
      if (!follow(path, next)) {
        return false;
      }
    }
    visiting[to] = false;
    return true;
  };
  for (std::size_t e = 0; e < view.edges.size(); ++e) {
    const std::size_t from = view.edges[e].from;
    std::vector<std::size_t> passed; // a camera's Queue, itself behind a VideoRate
    int fps = 0;
    if (kind[from] == Kind::Camera && decoder_above(from, &passed) < n) {
      for (const std::size_t above : passed) {
        fps = std::max(fps, limit[above]);
      }
    }
    if (!elide[from] && !sending[from] &&
        !follow(Path{.start = from, .name = endpoint_name(from), .first = e, .fps = fps}, e)) {
      return q;
    }
  }
  // `sender` behind the public Input `input`, or behind image Nodes; all of these feed it only.
  const auto check_pushed_sender = [&](DataflowSender& sender, std::size_t input) {
    std::string other;
    std::vector<std::size_t> line{input};
    line.insert(line.end(), sender.stages.begin(), sender.stages.end());
    line.push_back(sender.vertices.front());
    for (const auto& [source, to] : links) {
      const auto at = std::ranges::find(line, source);
      if (at != line.end() && to != at[1] && (kind[to] != Kind::Sender || at + 2 != line.end())) {
        other = "node " + text(to);
      }
    }
    for (const Qualification::Match& match : q.matches) {
      if (std::ranges::count(match.sources, input, &Qualification::Match::Source::vertex) != 0) {
        other = match.subject().text();
      }
    }
    if (!other.empty()) {
      decline("node " + text(input), "it feeds a VideoSender and " + other +
                                         ": give the VideoSender an Input of its own, and push the "
                                         "frame into both");
    } else if (sender.encoder.input_policy == EncoderInputPolicy::RequireDirect &&
               sender.stages.empty()) {
      q.declined = {error_codes::kOptionOutOfRange,
                    "option SimaEncodeOptions::input_policy = RequireDirect of " + sender.name,
                    "a pushed frame is copied or converted for the encoder: set "
                    "EncoderInputPolicy::Compatible, or put nodes::ColorConvert with "
                    "ImageSurfaceLayout::EncoderNv12 in front of it"};
    } else if (!sender.stages.empty() &&
               internal::ImageTransformAccess::policy(
                   static_cast<const Preproc&>(*view.vertices[sender.stages.back()]))
                       ->surface != ImageSurfaceLayout::EncoderNv12) {
      decline(
          "node " + text(sender.stages.back()),
          "a VideoSender takes its result: end in nodes::ColorConvert with ImageFormat::NV12 and "
          "ImageSurfaceLayout::EncoderNv12");
    } else if (sender.drops) {
      decline(sender.name, "the Queue in front of it drops frames (QueueOptions::overflow_policy): "
                           "let it block, and drop at the push (RunOptions::overflow_policy)");
    }
#if !defined(SIMANEAT_DATAFLOW_CAMERA)
    decline(sender.name, "this build of the Dataflow backend has no video encoder");
#endif
    sender.input = input_of[input];
  };
  for (DataflowSender& sender : q.senders) {
    std::vector<std::size_t> from;
    for (std::size_t at = sender.vertices.front();; at = from.front()) {
      from.clear();
      for (const auto& [source, to] : links) {
        if (to == at) {
          from.push_back(source);
        }
      }
      if (from.size() != 1U || !dataflow_image_node(*view.vertices[from.front()]) ||
          sender.stages.size() == n) {
        break;
      }
      sender.stages.insert(sender.stages.begin(), from.front());
    }
    if (sender.forwards && from.size() == 1U &&
        (kind[from.front()] != Kind::Camera || !sender.stages.empty())) {
      decline(sender.name,
              "it forwards a camera's encoded stream, and node " +
                  text(sender.stages.empty() ? from.front() : sender.stages.back()) +
                  " is no camera: connect it to the camera's groups::RtspEncodedInput, or push "
                  "frames, not encoded, into an Input and send them with "
                  "VideoSenderOptions::FromRaw");
    } else if (from.size() == 1U && kind[from.front()] == Kind::In) {
      check_pushed_sender(sender, from.front());
    } else if (from.size() != 1U || kind[from.front()] != Kind::Camera || !sender.stages.empty()) {
      decline(sender.name,
              from.empty() ? std::string("it is connected to no camera and no Input")
              : from.size() > 1U
                  ? "it is fed by " + std::to_string(from.size()) +
                        " nodes, and a sender's stream is one camera's or one Input's: "
                        "give each a VideoSender with a channel of its own"
                  : "it is behind node " +
                        text(sender.stages.empty() ? from.front() : sender.stages.back()) +
                        ", and this backend sends a camera's decoded frames and pushed "
                        "ones: pull these, and push them into an Input that feeds it");
    }
    if (q.declined) {
      return q;
    }
  }
  const auto successors = [&links](std::size_t vertex) {
    std::vector<std::size_t> next;
    for (const auto& [from, to] : links) {
      if (from == vertex) {
        next.push_back(to);
      }
    }
    return next;
  };
  // The branches of `match`, an Output's with Nodes behind it, in the order in which the first one
  // takes their tensors: the k-th is the Combine's k-th input, as the program declared them.
  const auto order_node_tensors = [](Qualification::Match& match) {
    std::vector<std::size_t> order(match.into.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, {}, [&match](std::size_t k) { return match.into[k]; });
    const auto sorted = [&order](const auto& of) {
      std::decay_t<decltype(of)> out;
      for (const std::size_t k : order) {
        out.push_back(of[k]);
      }
      return out;
    };
    match.branches = sorted(match.branches);
    match.sources = sorted(match.sources);
  };
  // The line that begins with `first` behind `match`, the stages of its Model or Nodes that an
  // Output's matches go on into, and the Outputs of its results; false when it is not that.
  const auto walk_behind_match = [&](Qualification::Match& match, std::size_t first) {
    std::vector<std::size_t> next{first};
    while (next.size() == 1U && kind[next.front()] == Kind::Fragment &&
           match.stages.size() < fragments.size()) {
      match.stages.push_back(next.front());
      next = successors(match.stages.back());
    }
    if (next.empty()) {
      decline("node " + text(match.stages.back()), "it is connected to no Output");
      return false;
    }
    for (const std::size_t to : next) {
      if (const auto other = std::find_if(q.matches.begin(), q.matches.end(),
                                          [to](const auto& m) { return m.vertex == to; });
          other != q.matches.end()) {
        if (match.model) {
          q.mistake = matched_results_matched(match.subject(), other->subject());
        } else {
          decline("node " + text(match.stages.back()),
                  "it is behind " + match.subject().text() + ", and its results go on into " +
                      other->subject().text() +
                      " (another match): pull them, and push them with their stamp");
        }
        return false;
      }
      if (!match.model && kind[to] != Kind::Out) {
        decline("node " + text(to), "it is behind node " + text(match.stages.back()) +
                                        ", which takes the matches of " + match.subject().text() +
                                        ", and on this backend the Nodes behind a match are one "
                                        "line whose results go to Outputs");
        return false;
      }
      if (kind[to] != Kind::Out) {
        decline("node " + text(to), "it is behind " + match.subject().text() +
                                        ", which matches its inputs, and on this backend the "
                                        "results of such a Model go to Outputs only");
        return false;
      }
      match.outputs.push_back(output_of[to]);
    }
    if (!match.model) {
      order_node_tensors(match);
    }
    return true;
  };
  // Every line behind an Output's matches is a match of its own of the same branches, beside the
  // one that its Outputs give: in turn, all of them match the same items.
  std::vector<Qualification::Match> lines;
  for (const Qualification::Match& match : q.matches) {
    q.mistake = match_branches_mistake(match.subject(), match_options(view, match), match.branches);
    if (q.mistake) {
      return q;
    }
    const std::vector<std::size_t> next =
        match.model ? std::vector{match.vertex} : successors(match.vertex);
    if (next.empty() || !match.outputs.empty()) {
      lines.push_back(match);
    }
    for (const std::size_t first : next) {
      Qualification::Match& line = lines.emplace_back(match);
      line.outputs.clear();
      if (!walk_behind_match(line, first)) {
        return q;
      }
    }
  }
  q.matches = std::move(lines);
  std::vector<bool> matched(q.outputs.size(), false); // fed by a match
  for (const Qualification::Match& match : q.matches) {
    for (const std::size_t output : match.outputs) {
      const std::size_t vertex = q.outputs[output];
      const auto links_in = std::count_if(
          links.begin(), links.end(), [vertex](const auto& link) { return link.second == vertex; });
      if (matched[output] ||
          (vertex != match.vertex && links_in > (match.stages.empty() ? 0 : 1))) {
        q.mistake = several_producers(match_output_name(view, vertex));
        return q;
      }
      matched[output] = true;
    }
  }
  // The RealtimeLatestByStream edge the link from -> to passes; kNoEdge: none.
  const auto realtime_at = [&](std::size_t from, std::size_t to) {
    for (std::size_t l = 0; l < links.size(); ++l) {
      if (links[l].first == from && links[l].second == to) {
        return link_realtime[l];
      }
    }
    return kNoEdge;
  };
  std::vector<std::size_t> fed(
      n, 0U); // per Output vertex: the Inputs, Models, chains or merges that feed it
  // What public Input `i` feeds beside its matches: its own Outputs, and the Models behind it, each
  // one line of stages whose results go to Outputs and matches. False and the graph declined
  // otherwise.
  const auto walk_input = [&](std::size_t i) {
    if (std::ranges::count(q.senders, std::optional(i), &DataflowSender::input) != 0) {
      return true; // it feeds nothing else
    }
    for (const std::size_t first : successors(q.inputs[i])) {
      if (realtime_at(q.inputs[i], first) != kNoEdge) {
        decline("node " + text(q.inputs[i]),
                "it joins node " + text(first) +
                    " through a GraphLinkPolicy::RealtimeLatestByStream link beside a match or a "
                    "Model of its own: push those frames into a second Input");
        return false;
      }
      if (kind[first] == Kind::Out) {
        q.producer[output_of[first]] = i;
        ++fed[first];
        continue;
      }
      Qualification::Model model{.input = i, .stages = {}, .outputs = {first}};
      while (model.outputs.size() == 1U && kind[model.outputs.front()] == Kind::Fragment) {
        const std::size_t stage = model.outputs.front();
        model.stages.push_back(stage);
        model.outputs = successors(stage);
      }
      for (const std::size_t to : model.outputs) {
        if (kind[to] != Kind::Out || realtime_at(model.stages.back(), to) != kNoEdge) {
          decline("node " + text(to), "it is behind node " + text(q.inputs[i]) +
                                          ", and on this backend an Input feeds Outputs, matches "
                                          "and Models, each one line of stages whose results go "
                                          "to Outputs and matches");
          return false;
        }
        ++fed[to];
      }
      if (model.outputs.empty()) {
        decline("node " + text(model.stages.back()), "it is connected to no Output");
        return false;
      }
      q.models.push_back(std::move(model));
    }
    return true;
  };

  // Which Input or camera each branch of a match is, once the cameras' chains are known; false and
  // the graph declined for a branch this backend does not match.
  const auto resolve_branches = [&] {
    using From = DataflowMatchConfig::From;
    for (Qualification::Match& match : q.matches) {
      for (std::size_t k = 0; k < match.sources.size(); ++k) {
        Qualification::Match::Source& source = match.sources[k];
        if (kind[source.vertex] == Kind::In) {
          source.index = input_of[source.vertex];
          continue;
        }
        const std::string branch = match.branch_text(match.branches[k].name);
        if (match.model && kind[source.vertex] == Kind::Fragment) {
          const bool prepared = view.vertices[source.vertex]->kind() == "Preproc";
          decline(branch, "it comes from node " + match.branches[k].from +
                              ", and the inputs that a Model matches take on this backend a "
                              "camera's frames and what is pushed into Inputs: " +
                              (prepared ? "connect the images here, and let the Model prepare them "
                                          "(Model::Options::preprocess)"
                                        : "pull these items, and push them with their stamp"));
          return false;
        }
        const std::vector<CameraChain>& chains = q.camera.chains;
        // The Inputs and cameras whose items the branch's Model takes: one, or its results would
        // not say whose they are.
        std::vector<std::size_t> behind;
        for (const Qualification::Model& model : q.models) {
          if (model.stages.back() == source.vertex) {
            source.from = From::InputModel;
            source.index = static_cast<std::size_t>(&model - q.models.data());
            behind.push_back(q.inputs[model.input]);
          }
        }
        for (const CameraChain& chain : chains) {
          if (!chain.stages.empty() && chain.stages.back() == source.vertex) {
            behind.push_back(chain.source);
          }
        }
        if (behind.size() > 1U) {
          decline(branch, "it comes from node " + match.branches[k].from +
                              ", which takes the items of node " + text(behind[0]) + " and node " +
                              text(behind[1]) +
                              ", and a branch of a match is one source: put a Model behind each");
          return false;
        }
        if (source.from == From::InputModel) {
          continue;
        }
        const auto chain = std::find_if(chains.begin(), chains.end(), [&](const CameraChain& c) {
          return source.vertex == c.frames_queue ||
                 std::find(c.nodes.begin(), c.nodes.end(), source.vertex) != c.nodes.end() ||
                 std::find(c.stages.begin(), c.stages.end(), source.vertex) != c.stages.end();
        });
        if (chain == chains.end()) {
          const bool merged = std::any_of(
              q.camera.merges.begin(), q.camera.merges.end(), [&source](const CameraMerge& merge) {
                return std::find(merge.stages.begin(), merge.stages.end(), source.vertex) !=
                       merge.stages.end();
              });
          decline(branch, "it comes from node " + match.branches[k].from +
                              (merged ? ", which takes the frames of several cameras "
                                        "(GraphLinkPolicy::RealtimeLatestByStream), and a branch "
                                        "of a match is one source: put a Model behind each camera"
                                      : ", and a match on this backend takes what is pushed into "
                                        "Inputs, a camera's decoded frames, and the results of "
                                        "the Models behind them"));
          return false;
        }
        if (chain->merge != kNoCameraMerge) {
          decline(branch, "its camera also feeds a merge (GraphLinkPolicy::"
                          "RealtimeLatestByStream), and on this backend a camera is in a merge or "
                          "in matches: use a second Graph for the merge");
          return false;
        }
        source.index = static_cast<std::size_t>(chain - chains.begin());
        if (!chain->stages.empty() && source.vertex == chain->stages.back()) {
          source.from = From::Model;
          source.fps = chain->fps_to(chain->stages.front());
        } else if (source.vertex == (chain->frames_queue != kNoCameraVertex ? chain->frames_queue
                                                                            : chain->decoder)) {
          source.from = From::Frames;
        } else {
          decline(branch, "it is the camera's encoded stream, and a match on this backend takes a "
                          "camera's decoded frames: put a decoder (SimaDecode) in front of \"" +
                              match.name + "\"");
          return false;
        }
      }
    }
    return true;
  };
  // What a Combine takes: what one Input or one camera gives, itself and through its Models; or
  // several Inputs of its own, with their Models. The frames of several wait until they are whole,
  // and what else such an Input feeds would wait with them.
  const auto check_combines = [&] {
    using From = DataflowMatchConfig::From;
    using Source = Qualification::Match::Source;
    const auto camera = [](const Source& source) {
      return source.from == From::Frames || source.from == From::Model;
    };
    const auto input = [&q](const Source& source) { // its own, or its Model's
      return source.from == From::Input ? source.vertex : q.inputs[q.models[source.index].input];
    };
    for (const Qualification::Match& match : q.matches) {
      const auto takes = [&match](std::size_t vertex) {
        return std::any_of(match.sources.begin(), match.sources.end(),
                           [vertex](const Source& source) { return source.vertex == vertex; });
      };
      const auto elsewhere = [&](std::size_t vertex) { // what it feeds beside this match
        const std::vector<std::size_t> next = successors(vertex);
        auto feeds = static_cast<std::size_t>(std::count_if(
            next.begin(), next.end(), [&match](std::size_t to) { return to != match.vertex; }));
        for (const Qualification::Match& any : q.matches) {
          feeds += static_cast<std::size_t>(
              std::count_if(any.sources.begin(), any.sources.end(), [&](const Source& source) {
                return any.vertex != match.vertex && source.vertex == vertex;
              }));
        }
        return feeds;
      };
      for (std::size_t k = 0; match.policy != CombinePolicy::None && k < match.sources.size();
           ++k) {
        const Source& source = match.sources[k];
        const Source& other = match.sources[k == 0U ? 1U : 0U];
        const std::string& name = match.branches[k].name;
        if (camera(source) != camera(other) || (camera(source) && other.index != source.index)) {
          q.mistake = {error_codes::kPipelineShape,
                       match.subject().text() + " combines by " +
                           (match.policy == CombinePolicy::ByFrame ? "frame_id" : "pts_ns") +
                           ", and \"" + name + "\" and \"" +
                           match.branches[k == 0U ? 1U : 0U].name +
                           "\" number their frames separately",
                       "set " + std::string(match.model ? "RouteOptions" : "OutputOptions") +
                           "::match_within to match them by capture time"};
          return;
        }
        if (camera(source) ||
            std::all_of(match.sources.begin(), match.sources.end(),
                        [&](const Source& any) { return input(any) == input(source); })) {
          continue;
        }
        std::size_t feeds = elsewhere(input(source));
        for (const Qualification::Model& model : q.models) {
          if (q.inputs[model.input] == input(source) && takes(model.stages.back())) {
            feeds += elsewhere(model.stages.back()) - 1U; // the Model is of this match
          }
        }
        if (feeds > 0U) {
          q.mistake = {error_codes::kPipelineShape,
                       (source.from == From::Input ? "Input \"" : "the Input of \"") + name +
                           "\" feeds something else beside " +
                           (match.model ? "model \"" : "the Combine \"") + match.name +
                           "\", which would wait for the " +
                           (match.model ? "Model's" : "Combine's") + " other inputs",
                       "give it an Input of its own, and push each item into both"};
          return;
        }
      }
    }
  };
  // What the Nodes behind a match take: what is pushed into Inputs, and the results of the Nodes
  // and Models behind Inputs and cameras. And whether they are alone there: two matches of the same
  // branches join the same items in turn only, not by their times.
  const auto check_node_branches = [&] {
    using Source = Qualification::Match::Source;
    using From = DataflowMatchConfig::From;
    for (const Qualification::Match& match : q.matches) {
      if (match.model || match.stages.empty()) {
        continue;
      }
      const std::string node = "node " + text(match.stages.front());
      const auto frames = std::ranges::find(match.sources, From::Frames, &Source::from);
      if (frames != match.sources.end()) {
        const MatchBranch& branch =
            match.branches[static_cast<std::size_t>(frames - match.sources.begin())];
        decline(match.branch_text(branch.name),
                "it is a camera's frames, and " + node +
                    " behind it takes on this backend what is pushed into Inputs and the results "
                    "of Nodes and Models: end in Output \"" +
                    match.name + "\", and push what you pull from it into a Graph with that Node");
        return;
      }
      if ((match.policy == CombinePolicy::None || match.sources.front().from == From::Model) &&
          std::ranges::count(q.matches, match.vertex, &Qualification::Match::vertex) > 1) {
        q.mistake = {error_codes::kPipelineShape,
                     match.subject().text() +
                         (match.policy == CombinePolicy::None ? " matches by capture time"
                                                              : " combines a camera's results") +
                         ", and its matches go on into " + node +
                         " and into something else beside it",
                     "let them go into one line of Nodes; or end in Output \"" + match.name +
                         "\", and push what you pull from it into a Graph for each of them"};
        return;
      }
    }
  };
  // Declines the graph when an Input feeds no Output and no match, or too many.
  const auto check_fan_out = [&] {
    for (const std::size_t input : q.inputs) {
      auto fed = static_cast<std::size_t>(std::count_if(
          links.begin(), links.end(), [input](const auto& link) { return link.first == input; }));
      for (const Qualification::Match& match : q.matches) {
        fed += static_cast<std::size_t>(
            std::count_if(match.sources.begin(), match.sources.end(),
                          [input](const auto& source) { return source.vertex == input; }));
      }
      if (fed == 0U) {
        decline("node " + text(input), "it is connected to no Output");
        return;
      }
      if (fed > df::kMaxFanOut) {
        decline("node " + text(input), "it feeds " + std::to_string(fed) +
                                           " Outputs: an Input feeds at most " +
                                           std::to_string(df::kMaxFanOut));
        return;
      }
    }
  };

  constexpr std::size_t kNone = static_cast<std::size_t>(-1);
  q.producer.assign(q.outputs.size(), kNone);
  q.latest.assign(q.outputs.size(), false);
  if (camera) {
    // A camera graph: no public Input, and one chain per camera, each a component of its own:
    //   RTSPInput -> Queue* -> the depacketizer (H.264, H.265, Motion JPEG)
    //     -> (Queue | H264CapsFixup | JpegParse | EncodedCapsFixup)* -> the decoder
    //     -> [Queue] -> any of { Output, a Model's stages -> Output+ (at most one Model) }
    // or one that ends encoded, the camera's units to its Outputs (no decoder; each node of its
    // own codec's chain, plan_dataflow_camera):
    //   RTSPInput -> Queue* -> the depacketizer
    //     -> (Queue | H264CapsFixup | H264Parse | JpegParse | EncodedCapsFixup)* -> Output+
    // and a decoded chain may hand its access units to Outputs beside the decoder (a tap, as
    // graphs::Branch behind RtspEncodedInput does), from any node after the depacketizer:
    //   ... H264Depacketize -> (Queue | H264CapsFixup)* -> { Output+, the decoder's line }
    // (H265Depacketize and RTPJpegDepacketize the same). From the same places the units go to the
    // video senders that forward them, beside a decoder, Outputs or neither.
    // A file's chain is FileInput -> Queue* -> VideoTrackSelect, an HTTP camera's HttpSource ->
    // Queue* -> MultipartJpegDemux, and each goes on to the decoder only (no tap).
    // A USB CameraInput of format "MJPEG" stands where the depacketizer does: CameraInput -> Queue*
    // -> the decoder, its tap from the camera or a Queue.
    // Every Output is fed by one camera, or by one merge: several decoded chains joined by
    // GraphLinkPolicy::RealtimeLatestByStream links into one Model's first stage or one Output
    // (CameraMerge), whose chains are one component.
    // The fact of a public Input that does not join a merge: the camera source named by its kind
    // (RTSPInput, CameraInput), the first source's in the graph's order.
    const auto with_public_input = [&] {
      return "it has a camera source (" + view.vertices[sources.front()]->kind() +
             ") and a public Input";
    };
    // A public Input joins a camera graph as a branch of a match, with Outputs of its own beside
    // it, or as an input of a merge: its one link passes a RealtimeLatestByStream edge into a
    // Model's first stage or an Output that cameras' decoded chains feed the same way (checked
    // with the merges below).
    std::vector<std::size_t> merging; // of q.inputs
    for (std::size_t i = 0; i < q.inputs.size(); ++i) {
      const std::size_t input = q.inputs[i];
      const std::vector<std::size_t> next = successors(input);
      const auto matched_from = [&q](std::size_t vertex) {
        return std::any_of(q.matches.begin(), q.matches.end(), [vertex](const auto& match) {
          return std::any_of(match.sources.begin(), match.sources.end(),
                             [vertex](const auto& source) { return source.vertex == vertex; });
        });
      };
      if (matched_from(input) || std::any_of(next.begin(), next.end(), [&](std::size_t to) {
            return kind[to] == Kind::Fragment && realtime_at(input, to) == kNoEdge;
          })) {
        if (!walk_input(i)) {
          return q;
        }
        if (matched_from(input) ||
            std::any_of(q.models.begin(), q.models.end(), [&](const auto& model) {
              return model.input == i && matched_from(model.stages.back());
            })) {
          continue;
        }
        decline(kThisGraph, with_public_input());
        return q;
      }
      merging.push_back(i);
      if (next.size() != 1U || realtime_at(input, next.front()) == kNoEdge ||
          (kind[next.front()] != Kind::Out && kind[next.front()] != Kind::Fragment)) {
        decline(kThisGraph, with_public_input());
        return q;
      }
    }
    static constexpr const char* kMergeFact =
        "it is fed through a GraphLinkPolicy::RealtimeLatestByStream link, which on this backend "
        "joins cameras' decoded frames (a decoder, or the Queue right behind it) into one Model's "
        "first stage or one Output";
    static constexpr const char* kUsbJpegFact =
        "it is fed a USB camera's JPEG frames (format \"MJPEG\"), which go on this backend to "
        "Outputs or to a SimaDecode of type MJPEG: put one in front of it, or set the camera's "
        "format to \"NV12\" or \"NV16\" for decoded frames";
    const auto role_of = [&](std::size_t vertex) {
      return kind[vertex] == Kind::Camera ? dataflow_camera_node(*view.vertices[vertex])
                                          : DataflowCameraNode::None;
    };
    // A Model's stages from `first`: one line, its last stage feeding Outputs only; false and the
    // graph declined otherwise.
    const auto walk_stages = [&](std::size_t first, std::vector<std::size_t>& stages,
                                 std::vector<std::size_t>& outputs) {
      std::size_t stage = first;
      for (std::size_t steps = 0;; ++steps) {
        if (steps > n || std::find(stages.begin(), stages.end(), stage) != stages.end()) {
          decline("node " + text(stage),
                  "it is a stage that is not behind the camera's decoder in the one "
                  "chain from the camera to its Output");
          return false;
        }
        stages.push_back(stage);
        const std::vector<std::size_t> after = successors(stage);
        for (const std::size_t v : after) {
          if (realtime_at(stage, v) != kNoEdge) {
            decline("node " + text(v), kMergeFact);
            return false;
          }
        }
        // Blocking Queues between the program's own Node and the next stage: that link's depth.
        std::vector<std::size_t> next = after;
        while (dataflow_image_node(*view.vertices[stage]) && next.size() == 1U &&
               role_of(next.front()) == DataflowCameraNode::Queue && !drops(next.front()) &&
               stages.size() < n) {
          stages.push_back(next.front());
          next = successors(stages.back());
        }
        if (next.size() == 1U && kind[next.front()] == Kind::Fragment &&
            realtime_at(stages.back(), next.front()) == kNoEdge) {
          stage = next.front();
          continue;
        }
        const bool outputs_only =
            !after.empty() && std::all_of(after.begin(), after.end(),
                                          [&](std::size_t v) { return kind[v] == Kind::Out; });
        if (after.empty()) {
          decline("node " + text(stage), "it is connected to no Output");
          return false;
        }
        if (!outputs_only) {
          // The first node behind the stage that is not an Output is named.
          const std::size_t odd = *std::find_if(
              after.begin(), after.end(), [&](std::size_t v) { return kind[v] != Kind::Out; });
          decline("node " + text(odd),
                  kind[odd] == Kind::Fragment
                      ? std::string("it is a stage that is not behind the camera's "
                                    "decoder in the one chain from the camera to its Output")
                  : role_of(odd) == DataflowCameraNode::Queue
                      ? std::string("it drops frames, or stands behind a Model's stage or the last "
                                    "Node, and the Queue that decides what happens to a camera's "
                                    "decoded frames stands right behind the decoder")
                      : std::string("it stands where a camera's chain on this backend has none "
                                    "(RTSPInput, Queue, the depacketizer, Queue, JpegParse or a "
                                    "caps fixup, the decoder, a Queue, a Model's stages, "
                                    "Outputs)"));
          return false;
        }
        for (const std::size_t output : after) {
          outputs.push_back(output);
          ++fed[output];
        }
        return true;
      }
    };
    // The sender at `vertex`, as CameraChain::senders names it.
    const auto sender_at = [&q](std::size_t vertex) {
      return static_cast<std::size_t>(
          std::ranges::find(q.senders, vertex,
                            [](const DataflowSender& sender) { return sender.vertices.front(); }) -
          q.senders.begin());
    };
    // Each decoded chain's links into a merge: the chain, the vertex it feeds, the realtime edge;
    // or a public Input's (`input`, its index in q.inputs; kNoEdge for a chain's).
    struct Feed {
      std::uint32_t chain = 0;
      std::size_t target = 0;
      std::size_t edge = 0;
      std::size_t input = kNoEdge;
    };
    std::vector<Feed> feeds;
    for (const std::size_t i : merging) {
      const std::size_t target = successors(q.inputs[i]).front();
      feeds.push_back({0U, target, realtime_at(q.inputs[i], target), i});
    }
    for (const std::size_t source : sources) {
      enum class At { Source, Depacketized, Decoded, Encoded };
      At at = At::Source;
      std::size_t vertex = source;
      CameraChain chain;
      chain.source = vertex;
      chain.nodes.push_back(vertex);
      // A local camera (CameraInput, MIPI or USB) gives frames itself: its chain is its source
      // alone, which is also the node whose frames go on.
      const auto* local =
          view.vertices[source]->kind() == "CameraInput"
              ? simaai::neat::internal::camera::camera_input_options(*view.vertices[source])
              : nullptr;
      // A USB camera of format "MJPEG" gives the camera's JPEGs: its chain goes on as an IP
      // camera's after its depacketizer (to Outputs, to a SimaDecode, or to a SimaDecode and to
      // Outputs beside it: a tap).
      const bool local_units = local != nullptr && local->transport == CameraTransport::USB &&
                               dataflow_local_camera_format(*local) == "MJPEG";
      if (local && !local_units) {
        at = At::Decoded;
        chain.decoder = vertex;
      } else if (local_units) {
        at = At::Depacketized;
      }
      const bool file = view.vertices[source]->kind() == "FileInput";
      const bool http = view.vertices[source]->kind() == "HttpSource";
      // The chain up to its decoder: one line.
      for (std::size_t steps = 0; at != At::Decoded && at != At::Encoded; ++steps) {
        std::vector<std::size_t> next_all = successors(vertex);
        const auto taker = std::ranges::find_if(next_all, [&](std::size_t v) {
          return kind[v] == Kind::Out || kind[v] == Kind::Sender;
        });
        if ((file || http) && taker != next_all.end()) {
          decline("node " + text(*taker),
                  file ? "it is fed the encoded video of a file, and this backend hands on a "
                         "file's decoded frames only: put it behind the decoder (nodes::groups::"
                         "VideoInputGroup ends in one)"
                       : "it is fed the JPEG pictures of an HTTP camera, and this backend hands on "
                         "that camera's decoded frames only: put it behind the decoder "
                         "(nodes::groups::HttpMjpegDecodedInput ends in one)");
          return q;
        }
        if (at == At::Depacketized) {
          // The senders of the units, through a RealtimeLatestByStream link too: a sender takes
          // every unit at once, and leaves out units of its own when the network is slower.
          const std::size_t senders = std::erase_if(next_all, [&](std::size_t v) {
            const bool forwards = kind[v] == Kind::Sender && q.senders[sender_at(v)].forwards;
            if (forwards) {
              chain.senders.push_back(sender_at(v));
            }
            return forwards;
          });
          if (next_all.empty() && senders > 0U) {
            at = At::Encoded;
            break;
          }
        }
        if (at == At::Depacketized && next_all.size() > 1U && chain.unit_outputs.empty()) {
          // A tap: Outputs on the units, and one other node, the line on to the decoder.
          std::vector<std::size_t> taps;
          std::vector<std::size_t> others;
          for (const std::size_t v : next_all) {
            (kind[v] == Kind::Out ? taps : others).push_back(v);
          }
          if (!taps.empty() && others.size() == 1U) {
            for (const std::size_t output : taps) {
              if (realtime_at(vertex, output) != kNoEdge) {
                decline("node " + text(output), kMergeFact);
                return q;
              }
              chain.unit_outputs.push_back(output);
              ++fed[output];
            }
            next_all = std::move(others);
          }
        }
        const bool to_outputs =
            !next_all.empty() && std::all_of(next_all.begin(), next_all.end(),
                                             [&](std::size_t v) { return kind[v] == Kind::Out; });
        if (to_outputs && at == At::Depacketized && steps <= n) {
          // The chain ends encoded: its Outputs take the access units (never through a merge's
          // link, which joins decoded frames).
          for (const std::size_t output : next_all) {
            if (realtime_at(vertex, output) != kNoEdge) {
              decline("node " + text(output), kMergeFact);
              return q;
            }
            chain.outputs.push_back(output);
            ++fed[output];
          }
          at = At::Encoded;
          break;
        }
        if (steps > n || next_all.size() != 1U) {
          decline("node " + text(vertex),
                  next_all.empty() ? std::string("it is connected to no Output")
                                   : "it feeds " + std::to_string(next_all.size()) +
                                         " nodes, and a camera's chain is one line from its "
                                         "source to its decoder");
          return q;
        }
        const std::size_t next = next_all.front();
        if (const std::size_t edge = realtime_at(vertex, next); edge != kNoEdge) {
          if (at != At::Depacketized || role_of(next) != DataflowCameraNode::Decoder) {
            decline("node " + text(next), kMergeFact);
            return q;
          }
          // In front of the decoder it names the stream. No unit is dropped there, which would
          // damage every picture up to the next keyframe: a decoder that is late makes the source
          // go on at a keyframe.
          chain.units_stream_id = view.edges[edge].stream_id;
        }
        if (kind[next] == Kind::Out) {
          decline("node " + text(vertex),
                  at == At::Source
                      ? "it hands the camera's RTP packets to an Output, and a camera's chain on "
                        "this backend is RTSPInput, H264Depacketize and a decoder (SimaDecode)"
                      : "it hands the camera's encoded stream to an Output beside other nodes, "
                        "and a camera's encoded units go to Outputs only on this backend");
          return q;
        }
        if (local_units && kind[next] == Kind::Fragment) {
          decline("node " + text(next), kUsbJpegFact);
          return q;
        }
        if (kind[next] == Kind::Fragment) {
          decline("node " + text(next), "it is a stage that is not behind the camera's "
                                        "decoder in the one chain from the camera to its Output");
          return q;
        }
        const DataflowCameraNode role = role_of(next);
        if (role == DataflowCameraNode::Decoder && chain.parser != kNoCameraVertex && !file) {
          // A parser in front of the decoder: the decoded chain's units are the decoder's
          // contract (every keyframe with its parameter sets), not a parser's.
          decline("node " + text(chain.parser),
                  dataflow_camera_node_fact(*view.vertices[chain.parser],
                                            dataflow_camera_frames(*view.vertices[next])));
          return q;
        }
        const std::string next_kind = view.vertices[next]->kind();
        const bool own = file == (next_kind == "VideoTrackSelect") &&
                         http == (next_kind == "MultipartJpegDemux"); // of this source
        const bool fits = role == DataflowCameraNode::Queue ||
                          (role == DataflowCameraNode::Depacketize && at == At::Source && own) ||
                          (role == DataflowCameraNode::CapsFixup && at == At::Depacketized) ||
                          (role == DataflowCameraNode::Parse && at == At::Depacketized &&
                           chain.parser == kNoCameraVertex) ||
                          (role == DataflowCameraNode::Decoder && at == At::Depacketized);
        if (!fits && local_units) {
          decline("node " + text(next), kUsbJpegFact);
          return q;
        }
        if (!fits && http && at == At::Source) {
          decline("node " + text(source), node_fact("HttpSource"));
          return q;
        }
        if (!fits) {
          decline("node " + text(next),
                  kind[next] == Kind::Sender && at == At::Depacketized
                      ? "it is fed a camera's encoded stream, and it encodes decoded frames: "
                        "connect it to a groups::RtspDecodedInput, or make it with "
                        "VideoSenderOptions::Passthrough to send that stream as it is"
                  : (kind[next] == Kind::Sender || role == DataflowCameraNode::Decoder) &&
                          at == At::Source
                      ? std::string("it is fed the camera's RTP packets, with no depacketizer "
                                    "(H264Depacketize, H265Depacketize or RTPJpegDepacketize) "
                                    "in front of it")
                      : "it stands where a camera's chain on this backend has none (RTSPInput, "
                        "Queue, the depacketizer, Queue, JpegParse or a caps fixup, the decoder, "
                        "a Queue, a Model's stages, Outputs)");
          return q;
        }
        chain.nodes.push_back(next);
        if (role == DataflowCameraNode::Parse) {
          chain.parser = next;
        }
        if (role == DataflowCameraNode::Depacketize) {
          at = At::Depacketized;
        } else if (role == DataflowCameraNode::Decoder) {
          at = At::Decoded;
          chain.decoder = next;
        }
        vertex = next;
      }
      // Behind the decoder: the one Queue that decides what happens to its frames, then the
      // Outputs of its frames and at most one Model, whose last stage feeds its Outputs.
      if (at == At::Encoded) {
        // A chain outside any merge: the components below give it one of its own.
        q.camera.chains.push_back(std::move(chain));
        continue;
      }
      std::vector<std::size_t> tail = successors(vertex);
      if (tail.size() == 1U && role_of(tail.front()) == DataflowCameraNode::Queue &&
          realtime_at(vertex, tail.front()) == kNoEdge) {
        chain.frames_queue = tail.front();
        vertex = tail.front();
        tail = successors(vertex);
      }
      if (tail.empty()) {
        decline("node " + text(vertex), "it is connected to no Output");
        return q;
      }
      chain.caps = caps_behind[chain.decoder];
      for (std::size_t l = 0; l < links.size(); ++l) {
        if (links[l].first == vertex) {
          chain.fps.emplace(links[l].second, link_fps[l]);
        }
      }
      for (const std::size_t next : tail) {
        if (kind[next] == Kind::Sender) { // through a RealtimeLatestByStream link too: no merge
          chain.senders.push_back(sender_at(next));
          if (const DataflowSender& sender = q.senders[chain.senders.back()]; sender.forwards) {
            decline(sender.name, "it forwards a camera's encoded stream, and node " + text(vertex) +
                                     " gives decoded frames: connect it to the camera's "
                                     "groups::RtspEncodedInput, or make it with "
                                     "VideoSenderOptions::FromRaw");
            return q;
          }
          continue;
        }
        if (const std::size_t edge = realtime_at(vertex, next); edge != kNoEdge) {
          if (kind[next] != Kind::Out && kind[next] != Kind::Fragment) {
            decline("node " + text(next), kMergeFact);
            return q;
          }
          feeds.push_back(
              {static_cast<std::uint32_t>(q.camera.chains.size()), next, edge}); // this chain
          continue;
        }
        if (kind[next] == Kind::Out || q.matching(next)) {
          chain.outputs.push_back(next);
          ++fed[next];
          continue;
        }
        if (local && local->transport == CameraTransport::USB &&
            role_of(next) == DataflowCameraNode::Decoder &&
            dataflow_local_camera_format(*local) == "YUYV") {
          decline("node " + text(next),
                  "the camera's frames are uncompressed (format \"YUYV\"): remove this decoder, "
                  "or set format to \"MJPEG\" to decode the camera's JPEGs with it");
          return q;
        }
        if (local && local->transport == CameraTransport::USB &&
            role_of(next) == DataflowCameraNode::Decoder) {
          decline("node " + text(next),
                  "the camera's JPEGs are decoded inside CameraInput on this backend with format "
                  "\"NV12\" or \"NV16\": remove this decoder, or set format to \"MJPEG\" to "
                  "decode them with it");
          return q;
        }
        if (kind[next] != Kind::Fragment) {
          decline("node " + text(next),
                  role_of(next) == DataflowCameraNode::Queue
                      ? (chain.frames_queue != kNoCameraVertex
                             ? std::string("it is a second Queue behind the camera's decoder, and "
                                           "the one Queue right behind the decoder decides what "
                                           "happens to the decoded frames")
                             : std::string("it is a Queue beside other nodes behind the camera's "
                                           "decoder, and the one Queue that decides what happens "
                                           "to its frames stands alone right behind it"))
                      : "it stands where a camera's chain on this backend has none (RTSPInput, "
                        "Queue, the depacketizer, Queue, JpegParse or a caps fixup, the decoder, "
                        "a Queue, a Model's stages, Outputs)");
          return q;
        }
        if (!chain.stages.empty()) {
          decline("node " + text(next), "it is a second Model behind one camera's decoder, and "
                                        "a camera's frames feed one Model on this backend");
          return q;
        }
        if (!walk_stages(next, chain.stages, chain.stage_outputs)) {
          return q;
        }
      }
      q.camera.chains.push_back(std::move(chain));
    }
    // The merges: the feeds grouped by the vertex they feed, each merge's inputs in the order of
    // their edges, as GStreamer's fused merge lists its branches.
    std::stable_sort(feeds.begin(), feeds.end(),
                     [](const Feed& a, const Feed& b) { return a.edge < b.edge; });
    std::vector<std::uint32_t> merge_at(n, kNoCameraMerge);
    std::vector<std::vector<GraphLinkOptions>> merge_links;
    std::vector<std::size_t> merge_target;
    // A feed's place among the edges into its vertex, in edge order.
    const auto place = [&feeds](const Feed& feed) {
      std::size_t k = 0;
      for (const Feed& other : feeds) {
        if (&other == &feed) {
          break;
        }
        k += other.target == feed.target ? 1U : 0U;
      }
      return k;
    };
    for (const Feed& feed : feeds) {
      if (feed.input != kNoEdge) {
        continue; // the pushed Inputs join the merges the cameras made, below
      }
      CameraChain& chain = q.camera.chains[feed.chain];
      if (chain.merge != kNoCameraMerge) {
        decline("node " + text(feed.target),
                chain.merge == merge_at[feed.target]
                    ? "it is fed twice by one camera's decoder, and each camera is one input of "
                      "a merge"
                    : "it is a second merge behind one camera's decoder, and a camera's frames "
                      "join one merge on this backend");
        return q;
      }
      if (kind[feed.target] == Kind::Fragment && !chain.stages.empty()) {
        decline("node " + text(feed.target), "it is a second Model behind one camera's decoder, "
                                             "and a camera's frames feed one Model on this "
                                             "backend");
        return q;
      }
      std::uint32_t m = merge_at[feed.target];
      if (m == kNoCameraMerge) {
        m = static_cast<std::uint32_t>(q.camera.merges.size());
        merge_at[feed.target] = m;
        CameraMerge merge;
        if (kind[feed.target] == Kind::Out) {
          merge.outputs.push_back(feed.target);
          ++fed[feed.target];
        } else if (!walk_stages(feed.target, merge.stages, merge.outputs)) {
          return q;
        }
        q.camera.merges.push_back(std::move(merge));
        merge_links.emplace_back();
        merge_target.push_back(feed.target);
      }
      CameraMerge& merge = q.camera.merges[m];
      const DataflowGraphView::Edge& edge = view.edges[feed.edge];
      chain.merge = m;
      chain.merge_input = static_cast<std::uint32_t>(merge.chains.size());
      // GStreamer's name for a branch without one (fused_stream_ids_csv), by its place among every
      // edge into the merge (a pushed Input's included). The link into its decoder may have named
      // the stream already.
      chain.stream_id = !edge.stream_id.empty()          ? edge.stream_id
                        : !chain.units_stream_id.empty() ? chain.units_stream_id
                                                         : "stream" + std::to_string(place(feed));
      merge.chains.push_back(feed.chain);
      merge.counts.push_back(true);
      GraphLinkOptions link;
      link.policy = edge.policy;
      link.stream_id = edge.stream_id;
      link.max_inflight_per_stream = edge.max_inflight_per_stream;
      link.max_inflight_total = edge.max_inflight_total;
      merge_links[m].push_back(std::move(link));
    }
    // A pushed Input joins the merge its edge enters, after the cameras: an input that does not
    // count against the caps (GStreamer's merge gates only the decoders' frames).
    for (const Feed& feed : feeds) {
      if (feed.input == kNoEdge) {
        continue;
      }
      if (merge_at[feed.target] == kNoCameraMerge) {
        decline(kThisGraph, with_public_input());
        return q;
      }
      CameraMerge& merge = q.camera.merges[merge_at[feed.target]];
      const DataflowGraphView::Edge& edge = view.edges[feed.edge];
      merge.pushed.push_back(feed.input);
      merge.pushed_streams.push_back(edge.stream_id.empty() ? "stream" + std::to_string(place(feed))
                                                            : edge.stream_id);
    }
    for (std::size_t m = 0; m < q.camera.merges.size(); ++m) {
      CameraMerge& merge = q.camera.merges[m];
      const std::string subject = "node " + text(merge_target[m]);
      const std::size_t inputs = merge.chains.size() + merge.pushed.size();
      if (inputs > kDataflowMergeInputs) {
        decline(subject, "it is fed by " + std::to_string(inputs) +
                             (merge.pushed.empty() ? " cameras" : " cameras and Inputs") +
                             ", and a merge on this backend takes at most " +
                             std::to_string(kDataflowMergeInputs));
        return q;
      }
      // Sources of one buffer_name that meet are the application's mistake on both backends
      // (validate_unique_source_buffer_names): each frame carries it as the name of its camera. An
      // IP camera has none, and in a match the branch names the frame.
      const auto source_of = [&](std::size_t k) { return q.camera.chains[merge.chains[k]].source; };
      for (std::size_t i = 0; i < merge.chains.size(); ++i) {
        const std::string name = view.vertices[source_of(i)]->buffer_name_hint(0);
        for (std::size_t k = 0; !name.empty() && k < i; ++k) {
          if (view.vertices[source_of(k)]->buffer_name_hint(0) == name) {
            q.mistake = {error_codes::kPipelineShape,
                         "duplicate source buffer_name '" + name + "': the frames of " +
                             text(source_of(k)) + " and " + text(source_of(i)) + " meet in " +
                             subject + ", and each frame carries it as the name of its camera",
                         "give each camera a CameraInputOptions::buffer_name of its own"};
            return q;
          }
        }
      }
      std::vector<std::string> ids;
      for (const std::uint32_t c : merge.chains) {
        ids.push_back(q.camera.chains[c].stream_id);
      }
      ids.insert(ids.end(), merge.pushed_streams.begin(), merge.pushed_streams.end());
      for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::size_t k = 0; k < i; ++k) {
          if (ids[i] == ids[k]) {
            decline(subject, merge.pushed.empty()
                                 ? "two of its cameras' links carry one stream id ('" + ids[i] +
                                       "'), and each camera of a merge is a stream of its own"
                                 : "two of its inputs' links carry one stream id ('" + ids[i] +
                                       "'), and each input of a merge is a stream of its own");
            return q;
          }
        }
      }
      merge.counts.resize(inputs, false);
      merge.max_inflight_per_stream =
          pipeline_internal::resolved_realtime_max_inflight_per_stream(merge_links[m].front());
      for (const GraphLinkOptions& link : merge_links[m]) {
        const int per_stream = pipeline_internal::resolved_realtime_max_inflight_per_stream(link);
        if (per_stream != merge.max_inflight_per_stream) {
          decline(subject, "its cameras' links ask for different max_inflight_per_stream (" +
                               std::to_string(merge.max_inflight_per_stream) + " and " +
                               std::to_string(per_stream) +
                               "), and a merge on this backend has one per-stream cap for all "
                               "its cameras");
          return q;
        }
      }
      merge.max_inflight_total = pipeline_internal::resolved_realtime_max_inflight_total(
          merge_links[m],
          [](const GraphLinkOptions& link) -> const GraphLinkOptions& { return link; });
    }
    // The components: a chain outside any merge on its own, a merge's chains together, in the
    // order of their first chain.
    std::vector<bool> merge_placed(q.camera.merges.size(), false);
    for (std::uint32_t c = 0; c < q.camera.chains.size(); ++c) {
      const std::uint32_t m = q.camera.chains[c].merge;
      if (m == kNoCameraMerge) {
        q.camera.components.push_back(CameraComponent{.chains = {c}, .merge = kNoCameraMerge});
      } else if (!merge_placed[m]) {
        merge_placed[m] = true;
        q.camera.components.push_back(
            CameraComponent{.chains = q.camera.merges[m].chains, .merge = m});
      }
    }
    for (std::size_t o = 0; o < q.outputs.size(); ++o) {
      const std::size_t output = q.outputs[o];
      if (matched[o]) {
        continue;
      }
      if (fed[output] == 0U) {
        decline("node " + text(output), "it is connected to no camera");
        return q;
      }
      if (fed[output] > 1U) {
        decline("node " + text(output),
                "it is fed by " + std::to_string(fed[output]) +
                    " cameras, and several cameras feed one consumer on this backend only "
                    "through GraphLinkPolicy::RealtimeLatestByStream");
        return q;
      }
    }
    if (!resolve_branches()) {
      return q;
    }
    check_fan_out();
    check_combines();
    check_node_branches();
    return q;
  }
  // GraphLinkPolicy::RealtimeLatestByStream without a camera. As on GStreamer it does something
  // only where what the link leaves feeds several links: a link by itself loses nothing.
  for (std::size_t l = 0; l < links.size(); ++l) {
    if (std::exchange(link_realtime[l], kNoEdge) == kNoEdge) {
      continue;
    }
    const auto [from, to] = links[l];
    const auto into = std::ranges::count(links, to, &std::pair<std::size_t, std::size_t>::second);
    if (into > 1) {
      decline("node " + text(to),
              std::to_string(into) +
                  " links join in it with GraphLinkPolicy::RealtimeLatestByStream, and this "
                  "backend joins cameras so, not pushed Inputs: push all of the streams into one "
                  "Input, each item with its Sample::stream_id");
      return q;
    }
    if (std::ranges::count(links, from, &std::pair<std::size_t, std::size_t>::first) == 1) {
      continue;
    }
    if (kind[to] != Kind::Out) {
      decline("node " + text(to),
              "it is behind node " + text(from) +
                  " beside other links, by one with GraphLinkPolicy::RealtimeLatestByStream, and "
                  "this backend drops frames so in front of Outputs only: connect it without "
                  "options, and drop at the push (RunOptions::overflow_policy = KeepLatest)");
      return q;
    }
    q.latest[output_of[to]] = true;
  }
  if (!fragments.empty() && q.matches.empty()) {
    // The model route: exactly Input -> stage node -> ... -> stage node -> Output, every stage
    // node once. Another shape is walked from each Input below.
    bool chain =
        q.inputs.size() == 1U && q.outputs.size() == 1U && links.size() == fragments.size() + 1U;
    std::size_t at = chain ? q.inputs[0] : 0U;
    while (chain && q.stages.size() < fragments.size()) {
      std::size_t next = kNone;
      std::size_t found = 0;
      for (const auto& [from, to] : links) {
        if (from == at) {
          next = to;
          ++found;
        }
      }
      chain = found == 1U && kind[next] == Kind::Fragment &&
              std::find(q.stages.begin(), q.stages.end(), next) == q.stages.end();
      if (chain) {
        q.stages.push_back(next);
        at = next;
      }
    }
    if (chain && std::count(links.begin(), links.end(), std::pair{at, q.outputs[0]}) == 1) {
      q.producer[0] = 0;
      return q;
    }
    q.stages.clear();
  }
  for (std::size_t i = 0; i < q.inputs.size(); ++i) {
    if (!walk_input(i)) {
      return q;
    }
  }
  if (!resolve_branches()) {
    return q;
  }
  for (std::size_t o = 0; o < q.outputs.size(); ++o) {
    if (!matched[o] && fed[q.outputs[o]] != 1U) {
      if (fed[q.outputs[o]] == 0U) {
        decline("node " + text(q.outputs[o]), "it is connected to no Input");
      } else {
        q.mistake = several_producers(match_output_name(view, q.outputs[o]));
      }
      return q;
    }
  }
  check_fan_out();
  check_combines();
  check_node_branches();
  return q;
}

// The public names of a public Input's vertex, as compile_public_graph names it: its explicit name;
// else, for each named fragment holding it, the fragment's name when it is the fragment's only
// public Input, or that name and its index among them ("frames_1", add_fragment_named_candidates);
// kept only when the Graph lists it (its prune to Graph::inputs()). Sorted. `inputs` are the public
// Inputs' vertices.
std::vector<std::string> input_names(const DataflowGraphView& view,
                                     const std::vector<std::size_t>& inputs, std::size_t vertex,
                                     const std::vector<std::string>& listed) {
  std::vector<std::string> names;
  const auto* input = dynamic_cast<const Input*>(view.vertices[vertex].get());
  if (input && !input->endpoint_name().empty()) {
    names.push_back(input->endpoint_name());
  } else {
    for (const bool user_named : {true, false}) {
      for (const auto& named : view.named_fragments) {
        if (named.user_named != user_named || named.name.empty() || vertex < named.start ||
            vertex >= named.end) {
          continue;
        }
        std::size_t index = 0;
        std::size_t count = 0;
        for (const std::size_t endpoint : inputs) {
          if (endpoint >= named.start && endpoint < named.end) {
            if (endpoint == vertex) {
              index = count;
            }
            ++count;
          }
        }
        names.push_back(count > 1U ? named.name + "_" + std::to_string(index) : named.name);
      }
    }
  }
  std::erase_if(names, [&](const std::string& name) {
    return std::find(listed.begin(), listed.end(), name) == listed.end();
  });
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

// Whether a public Output carries a name of its own or of a named fragment of Outputs alone.
bool output_is_named(const DataflowGraphView& view, std::size_t vertex) {
  const auto* output = dynamic_cast<const Output*>(view.vertices[vertex].get());
  if (output && !output->endpoint_name().empty()) {
    return true;
  }
  return std::any_of(
      view.named_fragments.begin(), view.named_fragments.end(), [&](const auto& named) {
        return !named.name.empty() && vertex >= named.start && vertex < named.end &&
               std::all_of(view.vertices.begin() + static_cast<std::ptrdiff_t>(named.start),
                           view.vertices.begin() + static_cast<std::ptrdiff_t>(named.end),
                           [](const auto& node) {
                             return dynamic_cast<const Output*>(node.get()) != nullptr;
                           });
      });
}

// The public names of a public Output's vertex: the ones Graph::outputs() lists for it, as
// compile_public_graph binds them, sorted. A linear Graph's Output has none when its name comes
// from a fragment around it that holds other nodes as well (a named camera graph): GStreamer binds
// none there, and the Run stays a plain linear one.
std::vector<std::string> output_names(const DataflowGraphView& view, std::size_t vertex) {
  std::vector<std::string> names;
  if (view.linear && !output_is_named(view, vertex)) {
    return names;
  }
  for (const auto& [name, named_vertex] : view.output_names) {
    if (named_vertex == vertex) {
      names.push_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

// "" when no two Inputs share a name; otherwise compile_public_graph's error
// (add_named_endpoint).
std::string shared_input_name(const std::vector<DataflowInputConfig>& inputs) {
  std::set<std::string> seen;
  for (const DataflowInputConfig& input : inputs) {
    for (const std::string& name : input.names) {
      if (!seen.insert(name).second) {
        return "Graph endpoint name '" + name +
               "' is used by more than one input; choose unique names for "
               "multi-input/multi-output graphs";
      }
    }
  }
  return {};
}

// Every name of `endpoints`, sorted, once.
template <class Endpoint>
std::vector<std::string> sorted_union(const std::vector<Endpoint>& endpoints) {
  std::vector<std::string> out;
  for (const Endpoint& endpoint : endpoints) {
    out.insert(out.end(), endpoint.names.begin(), endpoint.names.end());
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

const char* policy_text(OverflowPolicy policy) {
  switch (policy) {
  case OverflowPolicy::Block:
    return "Block";
  case OverflowPolicy::KeepLatest:
    return "KeepLatest";
  case OverflowPolicy::DropIncoming:
    return "DropIncoming";
  }
  return "?";
}

std::string text_of(const DataflowGraphView& view, std::size_t vertex) {
  return view.vertices[vertex] ? node_text(*view.vertices[vertex]) : std::string("an empty vertex");
}

// The format of the frames that `stage`, the first stage of a Model, reads; "" for a stage that
// reads a ready tensor. A Model whose options leave the format unset reads the frames it is given:
// `stage` becomes the preproc of the same Model set to `format`, for a camera NV12, which is asked
// for each camera's own format (plan_frame_stage).
std::string frames_read(std::shared_ptr<Node>& stage, const std::string& format) {
  if (dataflow_image_node(*stage)) {
    return format; // of any camera
  }
  const auto* const preproc = dynamic_cast<const Preproc*>(stage.get());
  if (!preproc) {
    return {};
  }
  PreprocOptions options = preproc->options();
  if (options.compiled_contract && options.model_lineage &&
      options.model_lineage->preproc_input_format_unset) {
    auto contract = std::make_shared<CompiledProcessCvuContract>(*options.compiled_contract);
    options.input_img_type = contract->payload.input_img_type = format;
    options.compiled_contract = std::move(contract);
    stage = nodes::Preproc(options);
  }
  return options.input_img_type;
}

// The Input of a camera's frames in front of a Model's stages, as GStreamer's segment has it.
InputOptions camera_frames_input() {
  InputOptions frames;
  frames.payload_type = PayloadType::Image;
  frames.format = FormatTag::NV12;
  frames.memory_policy =
      pipeline_internal::legacy_input_memory_policy(pipeline_internal::InputMemoryTarget::Cma);
  return frames;
}

DataflowDecodedFrame::Format camera_format(const DataflowCameraConfig& camera) {
  using Format = DataflowDecodedFrame::Format;
  return camera.yuyv ? Format::YUYV : camera.yuv422 ? Format::NV16 : Format::NV12;
}

// Whether a preproc set to the frames `reads` takes those of `camera`: one that reads NV12 or NV16
// takes every camera's, one that reads YUYV a YUYV camera's.
bool reads_camera(const std::string& reads, const DataflowCameraConfig& camera) {
  return reads == "NV12" || reads == "NV16" || (camera.yuyv && dataflow_yuyv_format(reads));
}

// The frames of `camera` for `route` before it is connected, which plans the camera's own size: of
// the size its options state, else of the size the first resize gives, which it takes whatever its
// options, else 640x480, with `route` cut in front of a Node that may read one size only.
DataflowDecodedFrame expected_frames(const DataflowCameraConfig& camera,
                                     std::vector<std::shared_ptr<Node>>& route) {
  int width = camera.stated_width, height = camera.stated_height;
  for (std::size_t i = 1; width <= 0 && i + 1U < route.size(); ++i) {
    const auto* const node = dynamic_cast<const Preproc*>(route[i].get());
    if (!node && !nodes_internal::queue_of(*route[i])) {
      route.erase(route.begin() + static_cast<std::ptrdiff_t>(i), route.end() - 1);
    }
    const auto* const policy = node ? internal::ImageTransformAccess::policy(*node) : nullptr;
    if (node && (!policy || policy->dynamic_input())) {
      const auto model = internal::model_managed_preproc_max_input_shape(node->options());
      const auto within = [](int size, int most) { // a YUV frame's sizes are even
        return most > 0 && size > most ? most & ~1 : (size + 1) & ~1;
      };
      width =
          within(node->options().output_width(), policy ? policy->max_input_width : model.width);
      height =
          within(node->options().output_height(), policy ? policy->max_input_height : model.height);
    }
  }
  const auto w = static_cast<std::uint32_t>(width > 0 ? width : 640);
  const auto h = static_cast<std::uint32_t>(width > 0 ? height : 480);
  const std::uint64_t luma = std::uint64_t{w} * h;
  const std::uint64_t bytes = camera.yuyv || camera.yuv422 ? luma * 2U : luma + luma / 2U;
  return {
      w, h, camera.yuyv ? w * 2U : w, 0U, camera.yuyv ? 0U : luma, bytes, camera_format(camera)};
}

// The Model's route behind a camera's decoder, or behind a merge: an Input of the decoder's frames,
// the stages, the Output (`output`), planned for the decoder's frames into `route`; null and
// `why` when Dataflow does not carry it. `cameras`: the cameras in front (one, or the merge's).
// Throws the build's misconfig.media_format, before any camera connects, for a Model that takes a
// ready tensor or reads frames its preproc's request cannot be made for: one that reads NV12 or
// NV16 frames takes every camera, one that reads YUYV frames a YUYV camera (format "YUYV"). A
// Model's preproc of YUYV frames takes the camera's colour (dataflow_model_manifest).
std::shared_ptr<const DataflowModelRoute>
plan_camera_route(const DataflowGraphView& view, std::span<const std::size_t> stages,
                  std::size_t output, std::span<const DataflowCameraConfig> cameras,
                  std::vector<std::shared_ptr<Node>>& route, DataflowNotCarried* why) {
  InputOptions frames = camera_frames_input();
  if (cameras.size() == 1U) { // the rate the program asks of it, which an image result states
    const int den = static_cast<int>(cameras.front().local_fps_den);
    frames.fps_n =
        den > 0 ? static_cast<int>(cameras.front().local_fps_num) : cameras.front().stated_fps;
    frames.fps_d = std::max(den, 1);
  }
  route = {nodes::Input(frames)};
  for (const std::size_t stage : stages) {
    route.push_back(view.vertices[stage]);
  }
  route.push_back(view.vertices[output]);
  const std::string reads = frames_read(route[1], "NV12");
  // The frames of the first camera of NV16 or YUYV frames, else NV12. The camera is not yet
  // connected: its frames' size and a YUYV camera's colour are known once it is, and the route is
  // planned again for them (plan_camera_component).
  DataflowDecodedFrame camera_frames;
  for (const DataflowCameraConfig& camera : cameras) {
    if (camera_frames.format == DataflowDecodedFrame::Format::NV12) {
      camera_frames.format = camera_format(camera);
    }
    if (!reads_camera(reads, camera)) {
      throw_dataflow_camera_format(
          camera,
          reads.empty() ? "a ready tensor (the Model prepares no images)"
                        : reads + " (the Model's input format)",
          camera.yuyv     ? "YUYV (format \"YUYV\")"
          : camera.yuv422 ? "NV16 (out_format = NV16)"
                          : "NV12",
          {reads.empty()
               ? "Set preprocess.kind = InputKind::Image in the Model's options, and the "
                 "normalization the model was trained with (preprocess.preset or "
                 "preprocess.normalize): the Model then prepares the camera's frames."
               : "Leave preprocess.color_convert.input_format unset in the Model's options, which "
                 "takes the camera's own format, or set it to PreprocessColorFormat::NV12."});
    }
  }
  if (dataflow_image_node(*route[1])) {
    std::shared_ptr<const DataflowModelRoute> planned;
    for (const DataflowCameraConfig& camera : cameras) {
      std::vector<std::shared_ptr<Node>> early = route;
      const DataflowDecodedFrame frame = expected_frames(camera, early);
      planned = plan_dataflow_model_route(early, view.options, frames, {}, why, &frame);
      if (!planned) {
        if (camera.stated_width <= 0 && why->subject.starts_with("a camera's ")) { // no size yet
          why->subject =
              std::string("a camera's ") + dataflow_frame_format_name(frame.format) + " frame";
        }
        return nullptr;
      }
    }
    return planned;
  }
  return plan_dataflow_model_route(route, view.options, frames, {}, why, &camera_frames);
}

// One camera's chain and the Model's stages behind it (DataflowMediaSource.h); nullopt and `why`
// when Dataflow does not carry them. Everything that can be refused is refused here, before the
// camera is connected: the chain's nodes and options, the Model's route for the decoder's NV12
// frames (planned for frames of the size each one gives, the camera's size being known only once it
// is connected); the decoder itself last, in plan_cameras.
std::optional<DataflowCameraConfig> plan_camera_chain(const DataflowGraphView& view,
                                                      const CameraChain& chain,
                                                      DataflowNotCarried* why) {
  std::vector<std::shared_ptr<Node>> nodes;
  for (const std::size_t vertex : chain.nodes) {
    nodes.push_back(view.vertices[vertex]);
  }
#if !defined(SIMANEAT_WITH_DATAFLOW_MEDIA)
  *why = {nullptr, "node " + node_text(*nodes.front()),
          "this build of libsima_neat has no RTSP client on the Dataflow backend (its NeatDataflow "
          "package has no media component)"};
  return std::nullopt;
#endif
  std::optional<DataflowCameraConfig> camera =
      plan_dataflow_camera(nodes, chain.nodes, view.element_prefix, view.element_suffix, why);
  if (!camera) {
    return std::nullopt;
  }
  for (const auto& [caps, limits] : chain.caps) {
    if (!state_dataflow_camera_caps(*view.vertices[caps], limits, *camera, why)) {
      return std::nullopt;
    }
  }
  if (chain.frames_queue != kNoCameraVertex) {
    camera->frames_queue = nodes_internal::queue_of(*view.vertices[chain.frames_queue]);
  }
  if (!chain.stages.empty()) {
    const auto planned = plan_camera_route(view, chain.stages, chain.stage_outputs.front(),
                                           std::span(&*camera, 1), camera->model_route, why);
    if (!planned) {
      return std::nullopt;
    }
    if (camera->stated_width > 0 || !dataflow_image_node(*camera->model_route[1])) {
      camera->planned = planned;
    }
    camera->model_nodes = chain.stages;
    camera->graph_options = view.options;
  }
  if (chain.merge != kNoCameraMerge && camera->frames_queue &&
      dataflow_camera_frames_policy(*camera) != OverflowPolicy::KeepLatest &&
      chain.frames_queue == kNoCameraVertex) {
    // A local camera's own queue (CameraInputOptions::insert_queue, leaky_queue = false).
    *why = {nullptr, "node " + camera->source_text,
            "its queue keeps frames (insert_queue with leaky_queue = false) and its camera feeds a "
            "merge (GraphLinkPolicy::RealtimeLatestByStream), and the merge keeps each camera's "
            "newest frame: set leaky_queue = true"};
    return std::nullopt;
  }
  if (chain.merge != kNoCameraMerge && camera->frames_queue &&
      dataflow_camera_frames_policy(*camera) != OverflowPolicy::KeepLatest) {
    *why = {nullptr, "node " + text_of(view, chain.frames_queue),
            "it is a Queue that keeps frames behind a decoder whose camera feeds a merge "
            "(GraphLinkPolicy::RealtimeLatestByStream), and the merge keeps each camera's newest "
            "frame: only OverflowPolicy::KeepLatest is carried there"};
    return std::nullopt;
  }
  return camera;
}

// A camera graph's components (DataflowCameraGraph.h), into `config.cameras`, one per Session:
// each chain planned as plan_camera_chain plans it, and the Outputs each component feeds (indexes
// into config.outputs), then the decoder. The cameras of a group of matches (config.matched) are
// one component. `why` set when Dataflow does not carry one of them.
void plan_cameras(const DataflowGraphView& view, const Qualification& q, DataflowRunConfig& config,
                  DataflowNotCarried* why) {
  const auto output_index = [&q](std::size_t vertex) {
    return static_cast<std::size_t>(std::find(q.outputs.begin(), q.outputs.end(), vertex) -
                                    q.outputs.begin());
  };
  // Fed by a camera or its Model: an Output of theirs, or a match, whose Outputs are the match's.
  const auto add_outputs = [&](const CameraChain& chain, const std::vector<std::size_t>& vertices,
                               std::vector<std::size_t>& outputs,
                               DataflowCameraComponentConfig& planned) {
    for (const std::size_t vertex : vertices) {
      if (!q.matching(vertex)) {
        outputs.push_back(output_index(vertex));
        config.outputs[outputs.back()].fps = chain.fps_to(vertex);
        planned.outputs.push_back(output_index(vertex));
      }
    }
  };
  for (const CameraComponent& component : q.camera.components) {
    DataflowCameraComponentConfig planned;
    std::vector<std::uint32_t> chains = component.chains;
    for (std::size_t m = 0; m < config.matched.size(); ++m) {
      if (const std::set<std::size_t>& cameras = config.matched[m].cameras;
          cameras.contains(chains.front())) {
        planned.matched = m;
        chains.assign(cameras.begin(), cameras.end());
      }
    }
    if (chains.front() != component.chains.front()) {
      continue; // planned with the first camera of its matches
    }
    for (const std::uint32_t c : chains) {
      const CameraChain& chain = q.camera.chains[c];
      std::optional<DataflowCameraConfig> camera = plan_camera_chain(view, chain, why);
      if (!camera) {
        return;
      }
      if (!chain.unit_outputs.empty()) {
        if (camera->encoded) {
          *why = {nullptr, "node " + camera->source_text,
                  "it hands its access units to Outputs at two places of one chain with no "
                  "decoder, and an encoded camera's Outputs on this backend are fed from one node"};
          return;
        }
        if (component.merge != kNoCameraMerge) {
          *why = {nullptr, "node " + camera->source_text,
                  "it hands its access units to Outputs beside a decoder whose frames go into a "
                  "merge of several cameras, and a tap beside the decoder is carried only for a "
                  "camera of its own on this backend"};
          return;
        }
        // A tap beside the decoder: the source runs with the tap's interval.
        camera->parameter_set_interval = camera->units_parameter_set_interval;
        add_outputs(chain, chain.unit_outputs, camera->unit_outputs, planned);
      }
      for (const std::size_t sender : chain.senders) {
        if (q.senders[sender].forwards) {
          const EncodedSpec::Codec gives = dataflow_encoded_codec(camera->codec);
          if (const EncodedSpec::Codec sends = q.senders[sender].codec; sends != gives) {
            const auto name = [](EncodedSpec::Codec codec) {
              return codec == EncodedSpec::Codec::H264   ? "H.264"
                     : codec == EncodedSpec::Codec::H265 ? "H.265"
                                                         : "Motion JPEG";
            };
            *why = {nullptr, q.senders[sender].name,
                    std::string("it forwards ") + name(sends) + ", and node " +
                        camera->source_text + " gives " + name(gives) +
                        (gives == EncodedSpec::Codec::JPEG
                             ? ": set the camera to H.264 or H.265, or send its decoded frames "
                               "(VideoSenderOptions::FromRaw)"
                             : ": give VideoSenderOptions::Passthrough the camera's codec")};
            return;
          }
          // A viewer that joins late needs them at the next keyframe, whatever interval an Output
          // of the units asks.
          camera->parameter_set_interval = -1;
        } else if (camera->yuyv || camera->yuv422) {
          *why = {nullptr, q.senders[sender].name,
                  std::string("the encoder takes NV12 frames (4:2:0), and node ") +
                      camera->decoder_text + " gives " + (camera->yuyv ? "YUYV" : "NV16") +
                      ": use a camera or a camera format that gives NV12"};
          return;
        }
        camera->senders.push_back(q.senders[sender]);
        camera->senders.back().limit_fps = chain.fps_to(q.senders[sender].vertices.front());
      }
      add_outputs(chain, chain.outputs, camera->frame_outputs, planned);
      add_outputs(chain, chain.stage_outputs, camera->route_outputs, planned);
      camera->model_fps = chain.stages.empty() ? 0 : chain.fps_to(chain.stages.front());
      if (chain.merge != kNoCameraMerge) {
        const CameraMerge& merge = q.camera.merges[chain.merge];
        camera->merge_fps = chain.fps_to((merge.stages.empty() ? merge.outputs : merge.stages)[0]);
        camera->stream_name = chain.stream_id;
      } else if (!chain.units_stream_id.empty()) {
        camera->frames_label = std::exchange(camera->stream_name, chain.units_stream_id);
      }
      planned.chains.push_back(std::move(*camera));
    }
    if (planned.matched) {
      const auto file = std::ranges::find(planned.chains, DataflowCameraConfig::Bus::File,
                                          &DataflowCameraConfig::bus);
      bool& files = config.matched[*planned.matched].files;
      files = file != planned.chains.end();
      if (files && !std::ranges::all_of(planned.chains, [](const DataflowCameraConfig& c) {
            return c.bus == DataflowCameraConfig::Bus::File;
          })) {
        *why = {nullptr, "node " + file->source_text,
                "its pictures have the times of the file, and it is matched together with a "
                "camera, whose frames have the time of their capture: give each an Output of its "
                "own, and pair what you pull in the program"};
        return;
      }
    }
    if (component.merge != kNoCameraMerge) {
      const CameraMerge& merge = q.camera.merges[component.merge];
      DataflowCameraMergeConfig& merged = planned.merge.emplace();
      merged.max_inflight_per_stream = static_cast<std::uint32_t>(merge.max_inflight_per_stream);
      // A total of 0 (the environment's) caps nothing, as on GStreamer's merge: every stream's own
      // cap is the bound.
      merged.max_inflight_total = pipeline_internal::enforced_realtime_max_inflight_total(
          merge.max_inflight_total, merge.max_inflight_per_stream, merge.chains.size());
      // A camera whose frames the Model does not read is refused as it is alone in front of it.
      if (!merge.stages.empty()) {
        if (!plan_camera_route(view, merge.stages, merge.outputs.front(), planned.chains,
                               merged.model_route, why)) {
          return;
        }
        merged.model_nodes = merge.stages;
        merged.graph_options = view.options;
      }
      // Cameras of unlike frames (format, size, a MIPI camera's ISP layout beside a decoder's)
      // merge as they are: each frame is described, and in front of a Model run, by its own
      // camera's layout (plan_camera_component).
      for (const std::size_t vertex : merge.outputs) {
        (merge.stages.empty() ? merged.frame_outputs : merged.route_outputs)
            .push_back(output_index(vertex));
        planned.outputs.push_back(output_index(vertex));
      }
      // Each pushed Input of the merge: NV12 frames of one declared size, which the build
      // holds against the cameras' once they are open (plan_camera_component); its frames carry
      // its link's stream id. Its push copies each frame into a slot of the merge's own frame
      // spec, which is host-addressable device memory: the push itself is a host input's.
      // A camera of NV16 frames (4:2:2 Motion JPEG) or YUYV frames anywhere in the merge: a pushed
      // Input's frame is copied into an NV12 layout (DataflowInputPort::copy_into_frame), so it is
      // refused here, before any camera is opened.
      const auto not_nv12 =
          std::find_if(planned.chains.begin(), planned.chains.end(),
                       [](const DataflowCameraConfig& c) { return c.yuv422 || c.yuyv; });
      for (std::size_t k = 0; k < merge.pushed.size(); ++k) {
        DataflowInputConfig& input = config.inputs[merge.pushed[k]];
        if (not_nv12 != planned.chains.end()) {
          // A USB camera of format "NV16" decodes inside CameraInput; any other NV16 camera's
          // SimaDecode states out_format = NV16.
          const bool usb_nv16 =
              not_nv12->bus == DataflowCameraConfig::Bus::Usb && !not_nv12->local_units;
          const char* frames = not_nv12->yuyv ? "YUYV frames (format \"YUYV\")"
                               : usb_nv16     ? "NV16 frames (format \"NV16\")"
                                              : "NV16 frames (out_format = NV16)";
          *why = {nullptr, "Input " + dataflow_names_text(input.names),
                  "it joins a merge in which node " + not_nv12->decoder_text + " gives " + frames +
                      ", and a pushed Input of a merge on this backend takes NV12 frames"};
          return;
        }
        std::string fact;
        const std::optional<DataflowInputBinding> declared = bind_dataflow_input(
            input.input, nullptr, &fact, {config.where.c_str(), error_codes::kInputShape});
        const df::TensorSpec* spec =
            declared ? std::get_if<df::TensorSpec>(&declared->spec.payload) : nullptr;
        if (!spec || declared->planes != DataflowInputBinding::Planes::Nv12 ||
            !spec->shape.dims[0].fixed() || !spec->shape.dims[1].fixed()) {
          *why = {error_codes::kInputShape, "Input " + dataflow_names_text(input.names),
                  "it joins a merge of cameras (GraphLinkPolicy::RealtimeLatestByStream) without "
                  "a declared NV12 frame size (InputOptions::format NV12, width and height), and "
                  "a pushed Input of a merge on this backend takes NV12 frames of the cameras' "
                  "size"};
          return;
        }
        merged.pushed_inputs.push_back(merge.pushed[k]);
        merged.pushed_sizes.emplace_back(static_cast<std::uint32_t>(spec->shape.dims[1].max),
                                         static_cast<std::uint32_t>(spec->shape.dims[0].max));
        input.default_stream = merge.pushed_streams[k];
        input.input.memory_policy = pipeline_internal::legacy_input_memory_policy(
            pipeline_internal::InputMemoryTarget::SystemMemory);
      }
    }
    config.cameras.push_back(
        std::make_shared<const DataflowCameraComponentConfig>(std::move(planned)));
  }
  // The decoder last, after everything else was checked (merges included): the first camera's
  // that has one (a MIPI camera has none).
  if (std::string fact = dataflow_camera_decoder_fact(); !fact.empty()) {
    for (const auto& component : config.cameras) {
      for (const DataflowCameraConfig& camera : component->chains) {
        if (camera.bus != DataflowCameraConfig::Bus::Mipi && !*why) {
          *why = {nullptr, "node " + (camera.encoded ? camera.source_text : camera.decoder_text),
                  fact};
        }
      }
    }
  }
}

// The elements of a tensor of `shape`; negative when it is not fixed.
std::int64_t elements(const std::vector<std::int64_t>& shape) {
  std::int64_t count = 1;
  for (const std::int64_t dim : shape) {
    count = dim < 1 || count < 0 ? -1 : count * dim;
  }
  return count;
}

// The format of the images that an Input of `input` declares; "" when it declares none.
std::string declared_images(const InputOptions& input) {
  const bool image =
      input.payload_type == PayloadType::Image || input.payload_type == PayloadType::Auto;
  return image && input.shape.empty() ? dataflow_frame_format(input, {}) : std::string();
}

// Checks that `preproc`, the Model's for the input of `use`, prepares the images of `declared`, an
// Input's options, or of `camera`, and sets it to their format. Throws the build's mistake.
void check_image_input(const DataflowGraphView::ModelGraph& model, const ModelInputUse& use,
                       std::shared_ptr<Node>& preproc, const InputOptions& declared,
                       const DataflowCameraConfig* camera, const std::string& format) {
  if (!camera && (declared.width <= 0 || declared.height <= 0)) {
    throw_match_mistake("Graph::build", images_undeclared(use));
  }
  const std::string reads = frames_read(preproc, camera ? "NV12" : format);
  if (camera ? !reads_camera(reads, *camera) : reads != format) {
    throw_match_mistake("Graph::build", images_of_other_format(use, reads, format));
  }
  const auto size = [](int width, int height) {
    return std::to_string(width) + "x" + std::to_string(height);
  };
  const PreprocOptions& target = static_cast<const Preproc&>(*preproc).options();
  if ((model.image_width > 0 && model.image_width != target.output_width()) ||
      (model.image_height > 0 && model.image_height != target.output_height())) {
    throw_match_mistake("Graph::build",
                        images_of_other_size(use, size(model.image_width, model.image_height),
                                             size(target.output_width(), target.output_height())));
  }
}

// The Model of `found` behind its match into `match`, and which of its inputs each branch is. False
// with `why` set when Dataflow does not carry it.
bool plan_matched_model(const DataflowGraphView& view, const Qualification& q,
                        const DataflowRunConfig& config, const Qualification::Match& found,
                        DataflowMatchConfig& match, DataflowNotCarried* why) {
  const std::vector<std::string>& inputs = found.model->inputs;
  const std::vector<std::shared_ptr<Node>>& preprocs = found.model->image_inputs;
  std::vector<DataflowDecodedFrame> frames(match.branches.size()); // a camera's
  bool images = false;
  for (std::size_t k = 0; k < match.branches.size(); ++k) {
    DataflowMatchConfig::Branch& branch = match.branches[k];
    branch.item = static_cast<std::size_t>(std::find(inputs.begin(), inputs.end(), branch.name) -
                                           inputs.begin());
    std::optional<DataflowCameraConfig> camera;
    InputOptions declared = camera_frames_input();
    std::string format;
    if (branch.of_camera()) {
      camera = plan_camera_chain(view, q.camera.chains[branch.source], why);
      if (!camera) {
        return false;
      }
      branch.from_text = found.branches[k].from;
      frames[k].format = camera_format(*camera);
      format = dataflow_frame_format_name(frames[k].format);
    } else {
      const std::vector<std::string>& names = config.inputs[branch.source].names;
      branch.from_text = "\"" + (names.empty() ? "" : names.front()) + "\"";
      declared = *view.inputs[q.inputs[branch.source]];
      format = declared_images(declared);
    }
    const ModelInputUse use{found.subject(), branch.name, branch.from_text};
    const bool takes_images = branch.item < preprocs.size() && preprocs[branch.item];
    if (format.empty()) {
      if (takes_images && declared.shape.empty()) {
        throw_match_mistake("Graph::build", images_undeclared(use));
      }
      continue;
    }
    if (preprocs.empty()) {
      throw_match_mistake("Graph::build", images_not_prepared(use, format));
    }
    if (!takes_images) {
      std::vector<std::string> prepared;
      for (std::size_t i = 0; i < preprocs.size() && i < inputs.size(); ++i) {
        if (preprocs[i]) {
          prepared.push_back(inputs[i]);
        }
      }
      const std::vector<TensorConstraint>& specs = found.model->specs;
      const std::string takes =
          branch.item < specs.size() && !specs[branch.item].dtypes.empty()
              ? dataflow_tensor_text(specs[branch.item].dtypes.front(), specs[branch.item].shape)
              : "a ready tensor";
      throw_match_mistake("Graph::build", images_into_tensor(use, takes, prepared));
    }
    std::shared_ptr<Node> preproc = preprocs[branch.item];
    check_image_input(*found.model, use, preproc, declared, camera ? &*camera : nullptr, format);
    branch.images = {nodes::Input(declared), std::move(preproc), nodes::Output()};
    images = true;
  }
  if (!preprocs.empty() && !images) {
    throw_match_mistake("Graph::build", no_images(found.subject()));
  }
  match.model = plan_dataflow_match_model(match, frames, "Graph::build", why);
  if (!match.model) {
    return false;
  }
  if (match.model->inputs.size() != inputs.size()) {
    throw_match_mistake("Graph::build", model_without_common_stage(found.subject()));
  }
  for (DataflowMatchConfig::Branch& branch : match.branches) {
    // The route's shape has the same bytes, not always the same rank.
    const DataflowModelRoute::PackedInput& takes = match.model->inputs[branch.item];
    branch.shape = takes.shape;
    if (branch.item < found.model->specs.size()) {
      const std::vector<std::int64_t>& stated = found.model->specs[branch.item].shape;
      if (elements(stated) == elements(takes.shape)) {
        branch.shape = stated;
      }
    }
  }
  return true;
}

// The route of `model`, behind an Input that declares `declares`, to its Outputs and matches.
std::shared_ptr<const DataflowModelRoute> plan_input_model(
    const DataflowGraphView& view, const Qualification& q, const Qualification::Model& model,
    const InputOptions& declares, std::span<const Tensor> seed,
    const std::shared_ptr<DataflowDecodeGeometries>& geometries, DataflowNotCarried* why) {
  std::vector<std::shared_ptr<Node>> route{view.vertices[q.inputs[model.input]]};
  for (const std::size_t stage : model.stages) {
    route.insert(route.end(), q.queues[stage].begin(), q.queues[stage].end());
    route.push_back(view.vertices[stage]);
  }
  for (const std::size_t vertex : model.outputs) {
    route.push_back(view.vertices[vertex]);
  }
  return plan_dataflow_model_route(route, view.options, declares, seed, why, nullptr, {}, false,
                                   geometries);
}

// The tensor that branch `k` of `found` brings the Nodes behind it: the one its Input declares
// (none: it declares none), or the one result of the line behind that Input or that camera (none:
// it depends on the camera's frame size, which its connection says). None with `why` set for
// results that a Node behind a match does not take.
std::optional<Tensor> branch_tensor(const DataflowGraphView& view, const Qualification& q,
                                    const Qualification::Match& found, std::size_t k,
                                    DataflowNotCarried* why) {
  const Qualification::Match::Source& source = found.sources[k];
  if (source.from == DataflowMatchConfig::From::Input) {
    return dataflow_declared_tensor(*view.inputs[q.inputs[source.index]]);
  }
  std::shared_ptr<const DataflowModelRoute> route;
  if (source.from == DataflowMatchConfig::From::Model) {
    const auto camera = plan_camera_chain(view, q.camera.chains[source.index], why);
    route = camera ? camera->planned : nullptr;
  } else {
    const Qualification::Model& model = q.models[source.index];
    const InputOptions& declares = *view.inputs[q.inputs[model.input]];
    if (!dataflow_declared_tensor(declares) && (declares.width <= 0 || declares.height <= 0)) {
      return std::nullopt; // refused with every Input that declares no shape
    }
    route = plan_input_model(view, q, model, declares, {}, nullptr, why);
  }
  return route
             ? dataflow_result_tensor(route->output, found.branch_text(found.branches[k].name), why)
             : std::nullopt;
}

// The Nodes of `found` behind its Output's match into `match`, the program's own and a Model's,
// planned when every branch's tensor is known, else once the cameras are connected or with a
// Combine's first whole frame. False with `why` set when Dataflow does not carry them.
bool plan_matched_nodes(const DataflowGraphView& view, const Qualification& q,
                        const Qualification::Match& found, DataflowMatchConfig& match,
                        DataflowNotCarried* why) {
  match.node = true;
  const std::size_t first = found.stages.front();
  match.of_model = view.model_stage[first] || view.vertices[first]->kind() == "ModelFragment";
  std::vector<Tensor> tensors;
  for (std::size_t k = 0; k < match.branches.size(); ++k) {
    match.branches[k].item = k;
    if (std::optional<Tensor> tensor = branch_tensor(view, q, found, k, why)) {
      tensors.push_back(std::move(*tensor));
    } else if (!*why && match.branches[k].from == DataflowMatchConfig::From::Input &&
               !match.waits()) {
      *why = {error_codes::kInputShape, "Input \"" + match.branches[k].name + "\"",
              "it declares no tensor, and node " + text_of(view, first) +
                  " behind the match is made for what it reads when the graph is built: set "
                  "InputOptions::shape and dtype"};
    }
    if (*why) {
      return false;
    }
  }
  if (tensors.size() < match.branches.size()) {
    return true;
  }
  match.model = plan_dataflow_match_nodes(match, tensors, why);
  if (!match.model && match.waits() && !match.of_models() && why->code &&
      std::string_view(why->code) == error_codes::kInputShape) {
    *why = {}; // a contract that needs the tensors themselves
    return true;
  }
  return match.model != nullptr;
}

// What is behind the match `found` into `match`: its route, planned as a Model's that matches its
// inputs or as Nodes', and first the branch that gives a result its identity. False with `why` set
// when Dataflow does not carry it.
bool plan_behind_match(const DataflowGraphView& view, const Qualification& q,
                       const DataflowRunConfig& config, const Qualification::Match& found,
                       DataflowMatchConfig& match, DataflowNotCarried* why) {
  match.model_route = {nodes::Input(
      found.model ? found.model->input : InputOptions{.payload_type = PayloadType::Tensor})};
  for (const std::size_t stage : found.stages) {
    match.model_route.insert(match.model_route.end(), q.queues[stage].begin(),
                             q.queues[stage].end());
    match.model_route.push_back(view.vertices[stage]);
    match.model_nodes.push_back(stage);
  }
  for (const std::size_t o : found.outputs) {
    match.model_route.push_back(view.vertices[q.outputs[o]]);
  }
  match.graph_options = view.options;
  if (!(found.model ? plan_matched_model(view, q, config, found, match, why)
                    : plan_matched_nodes(view, q, found, match, why))) {
    return false;
  }
  if (match.in_turn()) { // the first input's; else that of the first branch that is used once
    std::ranges::sort(match.branches, {}, &DataflowMatchConfig::Branch::item);
  }
  const auto once = std::find_if(match.branches.begin(), match.branches.end(),
                                 [](const auto& branch) { return !branch.reuse; });
  std::rotate(match.branches.begin(), once, std::next(once));
  return true;
}

// The matches of the graph into `config.matched`: every match with an Input or a camera in common
// with another one is in the same component, which is one Session. False with `why` set when
// Dataflow does not carry the Model of one.
bool group_matches(const DataflowGraphView& view, const Qualification& q, DataflowRunConfig& config,
                   DataflowNotCarried* why) {
  for (const Qualification::Match& found : q.matches) {
    const OutputOptions& options = match_options(view, found);
    DataflowMatchConfig match{.name = found.name,
                              .within = options.match_within.value_or(std::chrono::milliseconds{0}),
                              .policy = found.policy,
                              .outputs = found.outputs};
    DataflowMatchedConfig component;
    for (std::size_t k = 0; k < found.branches.size(); ++k) {
      const Qualification::Match::Source& source = found.sources[k];
      const auto reused = options.reuse_last.find(found.branches[k].name);
      match.branches.push_back({.name = found.branches[k].name,
                                .from = source.from,
                                .source = source.index,
                                .reuse = reused == options.reuse_last.end()
                                             ? std::nullopt
                                             : std::optional(reused->second),
                                .fps = source.fps});
      for (const std::shared_ptr<Node>& queue : source.queues) {
        match.branches.back().queues.add(*queue);
      }
      if (match.branches.back().of_camera()) {
        component.cameras.insert(source.index);
        continue;
      }
      if (source.from == DataflowMatchConfig::From::InputModel) {
        DataflowMatchConfig::Branch& branch = match.branches.back();
        branch.source = q.models[source.index].input;
        branch.model = static_cast<std::size_t>(std::count_if(
            q.models.begin(), q.models.begin() + static_cast<std::ptrdiff_t>(source.index),
            [&branch](const auto& other) { return other.input == branch.source; }));
      } else {
        ++config.inputs[source.index].match_links;
      }
      component.inputs.insert(match.branches.back().source);
    }
    if (!found.stages.empty() && !plan_behind_match(view, q, config, found, match, why)) {
      return false;
    }
    const auto in_common = [](const std::set<std::size_t>& a, const std::set<std::size_t>& b) {
      return std::any_of(a.begin(), a.end(), [&b](std::size_t i) { return b.contains(i); });
    };
    std::vector<DataflowMatchedConfig> apart;
    for (DataflowMatchedConfig& other : config.matched) {
      if (!in_common(other.inputs, component.inputs) &&
          !in_common(other.cameras, component.cameras)) {
        apart.push_back(std::move(other));
        continue;
      }
      component.inputs.merge(other.inputs);
      component.cameras.merge(other.cameras);
      std::move(other.matches.begin(), other.matches.end(), std::back_inserter(component.matches));
    }
    component.matches.push_back(std::move(match));
    apart.push_back(std::move(component));
    config.matched = std::move(apart);
  }
  // An Input whose Models no match takes has a Session of the same kind, without a match.
  for (const Qualification::Model& model : q.models) {
    if (std::none_of(config.matched.begin(), config.matched.end(), [&model](const auto& component) {
          return component.inputs.contains(model.input);
        })) {
      config.matched.push_back({.inputs = {model.input}, .cameras = {}, .matches = {}});
    }
  }
  // A branch's camera by its place in the component, whose chains these cameras are
  // (plan_cameras).
  for (DataflowMatchedConfig& component : config.matched) {
    for (DataflowMatchConfig& match : component.matches) {
      for (DataflowMatchConfig::Branch& branch : match.branches) {
        if (branch.of_camera()) {
          branch.source = static_cast<std::size_t>(
              std::distance(component.cameras.begin(), component.cameras.find(branch.source)));
        }
      }
    }
  }
  return true;
}

// `input` in front of the Nodes behind `match`. A declared size up to a bound is the bound, as in
// front of a Node behind one Input. Where the first whole frame or a connected camera plans the
// Nodes, the Input is bound before it is known which core runs them: to the memory that both reach.
void fit_node_input(DataflowInputConfig& input, const DataflowMatchConfig& match) {
  input.matched_by_node = true;
  input.matched_on_a65 |= !match.model || !match.model->ev74_input;
  input.matched_on_ev74 |= !match.model || match.model->ev74_input;
  if (input.matched_on_ev74) {
    input.input.memory_policy =
        pipeline_internal::legacy_input_memory_policy(pipeline_internal::InputMemoryTarget::Cma);
  }
  for (const std::shared_ptr<Node>& node : match.model_route) {
    if (dynamic_cast<const SimaBoxDecode*>(node.get())) {
      input.fixed_decode = "node " + node_text(*node);
    }
  }
  if (const std::optional<Tensor> declared = dataflow_declared_tensor(input.input)) {
    input.input.shape = declared->shape;
    input.input.max_shape.clear();
  }
}

// Input `i` as a branch of Models that match their inputs: what it declares (images, or the tensor
// the Model's input takes), or that tensor when it declares none. Throws the build's
// misconfig.input_shape for one that is not that tensor.
void fit_matched_input(DataflowRunConfig& config, std::size_t i) {
  DataflowInputConfig& input = config.inputs[i];
  const auto fit = [&](const DataflowMatchConfig& match,
                       const DataflowMatchConfig::Branch& branch) {
    const DataflowModelRoute::PackedInput& takes = match.model->inputs[branch.item];
    (match.model->ev74_input ? input.matched_on_ev74 : input.matched_on_a65) = true;
    if (match.model->fixed_decode) {
      input.fixed_decode = MatchSubject{match.name, true}.text();
    }
    // A device pool whatever was declared: the kernels read its slots in place.
    input.input.memory_policy = pipeline_internal::legacy_input_memory_policy(
        input.matched_on_ev74 ? pipeline_internal::InputMemoryTarget::Cma
                              : pipeline_internal::InputMemoryTarget::Dms0);
    if (!branch.images.empty()) {
      input.matched_images = true;
      return; // of the size it declares (plan_image_input)
    }
    std::string fact;
    std::optional<DataflowInputBinding> declared = bind_dataflow_input(
        input.input, nullptr, &fact, {config.where.c_str(), error_codes::kInputShape});
    if (!declared) {
      if (fact.empty()) {
        input.input.payload_type = PayloadType::Tensor;
        input.input.shape = branch.shape;
        input.input.dtype = takes.dtype;
      }
      return; // else refused with every Input whose declaration does not bind
    }
    const auto* spec = std::get_if<df::TensorSpec>(&declared->spec.payload);
    if (spec && std::holds_alternative<df::Dense>(spec->layout) &&
        declared->planes == DataflowInputBinding::Planes::None && declared->dtype == takes.dtype &&
        std::all_of(spec->shape.dims.begin(), spec->shape.dims.begin() + spec->shape.rank,
                    [](const df::Dim& dim) { return dim.fixed(); }) &&
        df::slot_bytes(declared->spec) == takes.bytes) {
      return;
    }
    throw_match_mistake(config.where,
                        {error_codes::kInputShape,
                         "Input \"" + (input.names.empty() ? std::string() : input.names.front()) +
                             "\" declares " + declared->text + ", and input \"" + branch.name +
                             "\" of " + MatchSubject{match.name, true}.text() + " takes " +
                             dataflow_tensor_text(takes.dtype, branch.shape),
                         "remove the InputOptions: the Model declares them; and give each input an "
                         "Input of its own"});
  };
  for (const DataflowMatchedConfig& component : config.matched) {
    for (const DataflowMatchConfig& match : component.matches) {
      for (const DataflowMatchConfig::Branch& branch : match.branches) {
        if (branch.from != DataflowMatchConfig::From::Input || branch.source != i) {
          continue;
        }
        input.timed_match |= match.in_turn() && !match.waits();
        if (match.node) {
          fit_node_input(input, match);
        } else if (match.model) {
          fit(match, branch);
        }
      }
    }
  }
}

// The stream_id of the links from an Input to Output `vertex`: the last that states one. (A graph
// with a camera or a match has none: qualify.)
std::string link_stream(const DataflowGraphView& view, std::size_t vertex) {
  for (std::size_t steps = 0; steps < view.edges.size(); ++steps) {
    const auto edge = std::find_if(view.edges.begin(), view.edges.end(),
                                   [vertex](const auto& link) { return link.to == vertex; });
    if (edge == view.edges.end() || !edge->stream_id.empty()) {
      return edge == view.edges.end() ? std::string() : edge->stream_id;
    }
    vertex = edge->from;
  }
  return {};
}

// The Models behind an Input that shares a Session (`models`), into `input.models`: each one's
// route, and its own Outputs. All read the pushed item as it is, so their first stages must take
// the same item, of the one size the Input declares, or else that of `seed`, the build's first
// item. False with `why` set otherwise.
bool plan_input_models(const DataflowGraphView& view, const Qualification& q,
                       const std::vector<const Qualification::Model*>& models,
                       const DataflowRunConfig& config, DataflowInputConfig& input,
                       std::span<const Tensor> seed, DataflowNotCarried* why) {
  InputOptions& declares = input.input;
  if (seed.size() == 1U && !seed.front().is_composite() && declares.shape.empty() &&
      declares.width <= 0 && declares.height <= 0 && declares.max_width <= 0 &&
      declares.max_height <= 0) {
    declares.shape = seed.front().shape;
    declares.dtype = seed.front().dtype;
  }
  const std::string name = "Input " + dataflow_names_text(input.names);
  const auto refuse = [&](std::string subject, std::string fact, const char* code) {
    *why = {code, std::move(subject), std::move(fact)};
    return false;
  };
  const auto geometries = std::make_shared<DataflowDecodeGeometries>();
  for (const Qualification::Model* model : models) {
    DataflowInputConfig::Results& behind = input.models.emplace_back();
    behind.nodes = model->stages;
    for (const std::size_t vertex : model->outputs) {
      if (!q.matching(vertex)) {
        behind.outputs.push_back(static_cast<std::size_t>(
            std::find(q.outputs.begin(), q.outputs.end(), vertex) - q.outputs.begin()));
      }
    }
    behind.model = plan_input_model(view, q, *model, input.input, seed, geometries, why);
    if (!behind.model) {
      return false;
    }
    for (const DataflowMatchedConfig& matched : config.matched) {
      matched.place_results(behind.model, DataflowMatchConfig::From::InputModel, model->input,
                            input.models.size() - 1U);
    }
    if (!behind.model->inputs.empty()) {
      return refuse("node " + text_of(view, model->stages.front()),
                    "it is a Model of " + std::to_string(behind.model->inputs.size()) +
                        " inputs beside a match or another branch of its Input, and on this "
                        "backend such a Model is alone behind its Input: pull its results, and "
                        "push them with the stamp of their frame",
                    error_codes::kPipelineShape);
    }
    if (behind.model->ev74_input) {
      input.input.memory_policy =
          pipeline_internal::legacy_input_memory_policy(pipeline_internal::InputMemoryTarget::Cma);
    }
  }
  input.model = input.models.front().model;
  input.geometries = geometries->empty() ? nullptr : geometries;
  input.match_links += input.models.size();
  std::string fact;
  const std::optional<DataflowInputBinding> declared = bind_dataflow_input(
      input.input, nullptr, &fact, {config.where.c_str(), error_codes::kInputShape});
  if (!declared) {
    return true; // refused with every Input that declares no shape
  }
  const bool sized = declared->planes == DataflowInputBinding::Planes::None ||
                     (input.input.width > 0 && input.input.height > 0);
  std::optional<DataflowInputBinding> first; // the first Model's port
  for (std::size_t m = 0; m < models.size(); ++m) {
    const DataflowModelRoute& model = *input.models[m].model;
    if (model.frame_input && ((model.frames && !model.planar_input) || !sized)) {
      return refuse(name,
                    "it declares no one frame size, and the frames that a Model and other "
                    "branches share have one: set InputOptions::width and height, and resize the "
                    "frames before the push",
                    error_codes::kInputShape);
    }
    DataflowInputBinding port = *declared;
    if (std::string mismatch = bind_dataflow_model_input(model, input.input, port);
        !mismatch.empty()) {
      return refuse(name, "what it declares does not fit its Model: " + mismatch,
                    error_codes::kInputShape);
    }
    if (model.planar_input && df::slot_bytes(declared->spec) != model.input_bytes) {
      return refuse(name,
                    "it declares NV12 frames of a size its Model does not take as they are: "
                    "declare an even width and height, within the Model's largest frame",
                    error_codes::kInputShape);
    }
    const DataflowModelRoute& beside = *input.models.front().model;
    if (!first) {
      first = std::move(port);
    } else if (port.spec != first->spec || model.kernel_input != beside.kernel_input ||
               model.ev74_input != beside.ev74_input || model.frame_format != beside.frame_format) {
      return refuse("node " + text_of(view, models[m]->stages.front()),
                    "it reads what is pushed into " + name +
                        " in another form than the Model beside it, and the Models behind one "
                        "Input on this backend read one form: give it an Input of its own, and "
                        "push each item into both",
                    error_codes::kOptionOutOfRange);
    }
  }
  return true;
}

// The Run's configuration; `why` set when this graph's options, or its model's route, are what
// Dataflow does not carry. Throws what GStreamer's build throws for endpoint names two endpoints
// share.
DataflowRunConfig derive_config(const Graph& graph, const DataflowGraphView& view,
                                const Qualification& q, const RunOptions& opt,
                                std::span<const Tensor> seed, DataflowNotCarried* why) {
  DataflowRunConfig config;
  config.nodes = view.vertices;
  const std::vector<std::string> listed_inputs = graph.inputs();
  config.inputs.resize(q.inputs.size());
  config.outputs.resize(q.outputs.size());
  for (std::size_t i = 0; i < q.inputs.size(); ++i) {
    config.inputs[i].names = input_names(view, q.inputs, q.inputs[i], listed_inputs);
  }
  const std::string shared = shared_input_name(config.inputs);
  // Inputs without a name share their default one, which the program never wrote.
  std::size_t unnamed = 0;
  for (std::size_t i = 0; i < q.inputs.size(); ++i) {
    const auto* input = dynamic_cast<const Input*>(view.vertices[q.inputs[i]].get());
    const bool counts = input && input->endpoint_name().empty() &&
                        std::ranges::any_of(config.inputs[i].names, [&](const std::string& name) {
                          return shared.find("'" + name + "'") != std::string::npos;
                        });
    unnamed += counts ? 1U : 0U;
  }
  if (unnamed > 1) {
    throw std::runtime_error("the graph has " + std::to_string(unnamed) +
                             " Inputs without a name: give each a name, such as "
                             "nodes::Input(\"left\"), and push to it by that name");
  }
  if (!shared.empty()) {
    throw std::runtime_error(shared);
  }
  std::map<std::string, std::size_t> owners; // the vertex of each public Output name
  for (std::size_t o = 0; o < q.outputs.size(); ++o) {
    config.outputs[o].names = output_names(view, q.outputs[o]);
    if (q.camera.empty() && q.matches.empty()) {
      config.outputs[o].stream_id = link_stream(view, q.outputs[o]);
    }
    for (const std::string& name : config.outputs[o].names) {
      if (const auto [owner, added] = owners.emplace(name, q.outputs[o]); !added) {
        throw_shared_output_name(name, view.vertices, owner->second, q.outputs[o]);
      }
    }
  }
  if (!group_matches(view, q, config, why)) {
    return config;
  }
  config.queued = q.queued;
  for (const std::string& queue : q.queue_texts) {
    config.queues += (config.queues.empty() ? "" : ", ") + queue;
  }
  config.input_names = sorted_union(config.inputs);
  config.output_names = sorted_union(config.outputs);
  // The path GStreamer takes for the same graph: a connected or named graph is a graph Run, a plain
  // linear Run one pipeline segment (RunCore::start, through runs_as_one_segment).
  const bool graph_path =
      !view.linear || !config.input_names.empty() || !config.output_names.empty();
  config.graph_run = graph_path;
  config.push_timeout_ms = graph_path ? GraphRuntimeOptions{}.push_timeout_ms : -1;

  // RunOptions resolved as GStreamer resolves them for either path, by the same code,
  // resolve_build_opt: a plain linear Run's (prepare_build_input_context, in
  // RunCore::start_pipeline_segment, kept by start_single_pipeline), and a graph Run's ingress
  // (graph_runtime_options_from_run_options: its queue the resolved queue_depth, its policy the
  // resolved overflow_policy). RunPreset fills queue_depth where it equals its RunOptions{}
  // default and overflow_policy where it is OverflowPolicy::Auto, so an explicit Block under
  // Realtime stays Block, and Realtime with Auto is KeepLatest at the preset's depth.
  config.run = session_build_resolve_build_opt(RunMode::Async, opt);
  config.link_policy = config.run.overflow_policy;

  // One link stands in for both of Core's queues on the way to each Output (RunOptions):
  // GStreamer's input queue (RunOptions::queue_depth) and the public Output's terminal queue
  // (OutputOptions::max_buffers). It is as deep as the deeper of the two:
  //   link depth = max(queue_depth, max_buffers)
  // not their sum: with a pusher faster than the puller the link stays full, so the latency and
  // the tensors the application must keep alive both scale with the depth, and the sum doubled
  // them whenever the two were set equal. A queue GStreamer leaves unbounded (queue_depth or
  // max_buffers <= 0) has no link to stand for it: not carried.
  // The Output's drop flag makes its link lossy for every push, as appsink drop=true is;
  // otherwise RunOptions' overflow policy applies to try_push (KeepLatest is DropOldest). Either
  // acts only when the link holds the whole depth. In a fan-out each Output's link has its own.
  const auto unbounded = [why](std::string option, int value) {
    why->subject = "option " + std::move(option) + " = " + std::to_string(value);
    why->fact = "it leaves a queue unbounded, and every link of this backend holds a bounded "
                "number of items";
    why->code = error_codes::kOptionOutOfRange;
  };
  if (config.run.queue_depth <= 0) {
    unbounded("RunOptions::queue_depth", config.run.queue_depth);
    return config;
  }
  const auto ingress_depth = static_cast<std::uint32_t>(config.run.queue_depth);
  for (std::size_t o = 0; o < q.outputs.size(); ++o) {
    DataflowOutputConfig& output = config.outputs[o];
    output.output = dynamic_cast<const Output*>(view.vertices[q.outputs[o]].get())->options();
    if (output.output.max_buffers <= 0) {
      unbounded("OutputOptions::max_buffers", output.output.max_buffers);
      return config;
    }
    if (output.output.placement != OutputPlacement::Auto) { // DataflowModelRoute::dsp_output
      const std::vector<std::size_t>* behind = &q.stages;
      for (const Qualification::Model& model : q.models) {
        behind = std::ranges::count(model.outputs, q.outputs[o]) != 0 ? &model.stages : behind;
      }
      for (const Qualification::Match& match : q.matches) {
        behind = !match.model && std::ranges::count(match.outputs, o) != 0 ? &match.stages : behind;
      }
      if (behind->empty() && q.camera.empty() && !q.matching(q.outputs[o])) {
        // It gives what the program pushed. GStreamer refuses it too.
        throw_match_mistake(config.where,
                            {error_codes::kPipelineShape,
                             "Output '" + (output.names.empty() ? "output" : output.names.front()) +
                                 "': DSP placement requires a Core-allocated tensor output",
                             "use Tensor::dsp() to copy an imported output"});
      }
      if (behind->empty() || !q.camera.empty() || q.matching(q.outputs[o]) ||
          config.run.output_memory == OutputMemory::Owned ||
          std::ranges::any_of(*behind, [&view](std::size_t stage) {
            return view.model_stage[stage] || view.vertices[stage]->kind() == "ModelFragment";
          })) {
        why->subject =
            "option OutputOptions::placement = DSP of Output " + dataflow_names_text(output.names);
        why->fact = "this backend places there the results of a Node of the program's own only, "
                    "not behind a camera, with RunOptions::output_memory Auto or ZeroCopy: copy "
                    "the pulled tensor with Tensor::dsp()";
        why->code = error_codes::kOptionOutOfRange;
        return config;
      }
    }
    if (output.output.sync) {
      why->subject = "option OutputOptions::sync";
      why->fact = "it paces the Output by GStreamer's pipeline clock, and this backend's Outputs "
                  "hand each item over when it is ready";
      why->code = error_codes::kOptionOutOfRange;
      return config;
    }
    output.ingress_depth = ingress_depth;
    output.terminal_depth = static_cast<std::uint32_t>(output.output.max_buffers);
    for (const std::shared_ptr<Node>& queue : q.queues[q.outputs[o]]) {
      output.queues.add(*queue);
    }
    output.terminal_drop = output.output.drop;
    if (q.latest[o] && !output.terminal_drop) {
      // It never makes the producer wait: the queue of the Output and the item that waits at it.
      output.terminal_drop = true;
      ++output.terminal_depth;
    }
    output.input = q.producer[o];
  }
  for (std::size_t i = 0; i < q.inputs.size(); ++i) {
    DataflowInputConfig& input = config.inputs[i];
    input.input = *view.inputs[q.inputs[i]];
    std::vector<const Qualification::Model*> models;
    for (const Qualification::Model& model : q.models) {
      if (model.input == i) {
        models.push_back(&model);
      }
    }
    const auto sender = std::ranges::find(q.senders, std::optional(i), &DataflowSender::input);
    const bool sends = sender != q.senders.end();
    const std::vector<std::size_t>& stages = sends            ? sender->stages
                                             : models.empty() ? q.stages
                                                              : models.front()->stages;
    const bool behind_model = !stages.empty(); // a Model or a Node is behind it
    // The Nodes behind a Combine of it read tensors, as a Node behind it does.
    const bool joined_by_node = std::ranges::any_of(q.matches, [&](const auto& match) {
      return !match.model && !match.stages.empty() &&
             std::ranges::count(match.sources, q.inputs[i],
                                &Qualification::Match::Source::vertex) != 0;
    });
    // A model route's Input carries the Model's own options (Model::input_appsrc_options), not
    // the caller's.
    const bool of_model = std::any_of(stages.begin(), stages.end(), [&view](std::size_t stage) {
      return view.model_stage[stage] || view.vertices[stage]->kind() == "ModelFragment";
    });
    if (!input.input.caps_override.empty() && !of_model &&
        !((behind_model || joined_by_node) && states_tensor_list(input.input.caps_override)) &&
        !repeats_options(input.input)) {
      // Refused as it is: whether the caps parse is GStreamer's to say, on GStreamer.
      why->subject = "option InputOptions::caps_override of Input " +
                     dataflow_names_text(config.inputs[i].names);
      why->fact = "it is a GStreamer caps string, and this backend's inputs take the spec of what "
                  "is pushed";
      why->code = error_codes::kOptionOutOfRange;
      return config;
    }
    // GStreamer's seed capacity (DataflowInputConfig::seed_is_capacity): a linear Graph's Input
    // whose media is left to the seed; the seed reaches GStreamer's plan only in a linear build.
    input.seed_is_capacity =
        behind_model || (view.linear && resolve_input_media_type(input.input).empty() &&
                         input.input.caps_override.empty());
    if (view.origin && input.input.payload_type == PayloadType::Image) {
      // A Model's own build gives its Input the size of the seed's frame (GStreamer's first caps)
      // and the model's capacity as the bound: each frame brings its own size up to the bound,
      // as on GStreamer.
      input.input.width = 0;
      input.input.height = 0;
    }
    for (const DataflowSender& sender : q.senders) {
      if (sender.input == i) {
        input.senders.push_back(std::make_shared<const DataflowSender>(sender));
      }
    }
    // The Input and what it feeds, as the nodes of GStreamer's segment for it.
    std::vector<std::shared_ptr<Node>> route{view.vertices[q.inputs[i]]};
    for (const std::size_t stage : stages) {
      route.insert(route.end(), q.queues[stage].begin(), q.queues[stage].end());
      route.push_back(view.vertices[stage]);
    }
    for (std::size_t o = 0; o < q.outputs.size(); ++o) {
      if (q.producer[o] == i) {
        input.outputs.push_back(o); // output (vertex) order
        route.push_back(view.vertices[q.outputs[o]]);
      }
    }
    for (const Qualification::Match& match : q.matches) {
      if (std::any_of(match.sources.begin(), match.sources.end(),
                      [&](const auto& source) { return source.vertex == q.inputs[i]; })) {
        route.push_back(view.vertices[match.model || match.stages.empty() ? match.vertex
                                                                          : match.stages.front()]);
      }
    }
    input.nodes = stages;
    if (sends) { // plan_dataflow_input_route may put a ColorConvert behind them
      input.nodes.push_back(sender->convert_vertex);
    }
    // Where the input's pool lives, by the function GStreamer's build asks
    // (GraphBuildInput.cpp, ExecutionGraphCompiler.cpp resolve_pipeline_input_memory): an explicit
    // memory_policy as given (Ev74, Dms0: a device pool); use_simaai_pool = false and Auto in front
    // of an Output: system memory, a host pool. An Input a Model made takes the pool the Model
    // planned for it (its pre stage may run on the A65), not the one its first stage's kind
    // suggests. Kept in the input's options: from here on memory_policy is never Auto.
    input.input.memory_policy = pipeline_internal::legacy_input_memory_policy(
        pipeline_internal::resolve_input_memory(input.input, route,
                                                view.input_allocations[q.inputs[i]])
            .allocation);
    if (!seed.empty()) {
      // What GStreamer's build asks of its seed, in its form for this Input: named inputs first.
      if (const auto& ordered = view.ordered[q.inputs[i]]) {
        pipeline_internal::validate_ordered_public_input(*ordered, seed);
      }
      const TensorList tensors(seed.begin(), seed.end());
      session_build_validate_seed(
          route, input.input,
          view.origin ? sample_from_tensors(tensors)
                      : pipeline_internal::sample_from_tensors_for_input(tensors, input.input));
    }
    if (!q.stages.empty() ||
        (sends && (!stages.empty() || input.input.format.tag != FormatTag::NV12))) {
      input.node = !of_model || dataflow_image_node(*view.vertices[stages.front()]);
      input.ordered = view.ordered[q.inputs[i]];
      if (!plan_dataflow_input_route(input, route, view.options, seed, why)) {
        if (!input.node || !seed.empty() || !why->code ||
            std::string_view(why->code) != error_codes::kInputShape) {
          return config;
        }
        // A Node of the program's own whose contract needs the tensors it reads.
        *why = {};
        input.unplanned = std::make_shared<const DataflowInputConfig::Unplanned>(
            DataflowInputConfig::Unplanned{route, view.options});
      }
    }
    // First, so that its other Models are checked against the tensor that a matching one gives it.
    fit_matched_input(config, i);
    if (!models.empty() && !plan_input_models(view, q, models, config, input, seed, why)) {
      return config;
    }
    // A declared shape allows Run::alloc, whose slot the application holds while a push takes
    // another: the pool is sized for both.
    input.feed_loans = input.input.shape.empty() ? 1U : 2U;
    // GStreamer stamps an empty stream_id with the input's public name, or "default" when it has
    // none, on its graph path; on a plain linear Run its ingress meta stamps "0".
    input.default_stream =
        graph_path ? (input.names.empty() ? "default" : input.names.front()) : "0";
    // A blocking push into a fan-out waits for room on the links of the Outputs without
    // OutputOptions::drop and evicts on the others. The runtime's waiting push waits on every link
    // whatever its policy (Session::push_waiting), its policy push only on Block links
    // (Session::push): with both kinds of Output under a try_push policy other than Block, neither
    // does that.
    bool lossy = false;
    bool lossless = input.match_links > 0U;
    for (const std::size_t o : input.outputs) {
      (config.outputs[o].terminal_drop && !input.routed() ? lossy : lossless) = true;
    }
    if (lossy && lossless && config.link_policy != OverflowPolicy::Block) {
      why->subject = "Input " + dataflow_names_text(input.names);
      why->fact = "it feeds Outputs with and without OutputOptions::drop (or a link with "
                  "GraphLinkPolicy::RealtimeLatestByStream) under OverflowPolicy::" +
                  std::string(policy_text(config.link_policy)) +
                  ": a blocking push would wait for room on some of its links and evict on the "
                  "others";
      why->code = error_codes::kOptionOutOfRange;
      return config;
    }
    if (input.match_links > 0U) {
      bool combined = false;
      bool first_binds = false; // its first item: the Session is made when a frame is whole
      for (const DataflowMatchedConfig& matched : config.matched) {
        for (const DataflowMatchConfig& match : matched.matches) {
          if (match.in_turn() && match.takes(i)) {
            combined = true;
            first_binds = match.waits() && !match.of_models();
          }
        }
      }
      if (combined && config.link_policy == OverflowPolicy::KeepLatest) {
        why->subject = "option RunOptions::overflow_policy = KeepLatest in front of a Combine";
        why->fact = "it drops one item of a frame and leaves the others without a partner: for the "
                    "newest frames set OutputOptions::Latest()";
        why->code = error_codes::kOptionOutOfRange;
        return config;
      }
      std::string fact;
      if (!bind_dataflow_input(input.input, nullptr, &fact,
                               {config.where.c_str(), error_codes::kInputShape}) &&
          !(first_binds && fact.empty())) {
        const std::string name = input.names.empty() ? std::string() : input.names.front();
        why->subject = "Input \"" + name + "\"";
        why->fact =
            !fact.empty()
                ? fact
                : std::string("it declares no shape, and an Input ") +
                      (q.matches.empty() ? "of a Model and other branches" : "of a match") +
                      " is bound when the graph is built: declare it with "
                      "nodes::Input(\"" +
                      name + "\", options) or Graph::input(name, shape, dtype, max_shape)" +
                      (q.matches.empty() ? ", or build the graph with its first tensor" : "");
        why->code = error_codes::kInputShape;
        return config;
      }
    }
  }
  if (!q.camera.empty()) {
    plan_cameras(view, q, config, why);
    if (*why) {
      return config;
    }
  }
  config.label = view.name;
  return config;
}

} // namespace

bool plan_dataflow_input_route(DataflowInputConfig& input, std::vector<std::shared_ptr<Node>> route,
                               const GraphOptions& options, std::span<const Tensor> seed,
                               DataflowNotCarried* why) {
  if (!input.senders.empty() && route.size() == 1U) { // the frames as they are, or made NV12 here
    DataflowInputBinding pushed;
    pushed.semantic = seed.empty() ? Semantic{} : seed.front().semantic;
    const std::string format = dataflow_frame_format(input.input, pushed);
    if (format != "RGB" && format != "BGR" && !(format.empty() && seed.empty())) {
      return true; // as they are; bind_dataflow_sender refuses all but NV12
    }
    const int stated = input.input.max_height > 0 ? 0 : input.input.height;
    const int height = seed.empty() ? stated : seed.front().height();
    if (format.empty() || height <= 0) {
      why->code = error_codes::kInputShape; // the first push says it
      return false;
    }
    if (!seed.empty() && input.input.max_width >= seed.front().width() &&
        input.input.max_height >= height) { // the first frame's size is that of all
      input.input.width = seed.front().width();
      input.input.height = height;
      input.input.max_width = input.input.max_height = -1;
    }
    // The one place that chooses the colour, which the stream states: GStreamer's matrix for the
    // size, and the full range, the only one that the kernel makes of RGB.
    route.push_back(nodes::ColorConvert(
        {.output_format = ImageFormat::NV12,
         .color = {.matrix = height <= 576 ? ImageColorMatrix::Bt601 : ImageColorMatrix::Bt709,
                   .range = ImageYuvRange::Full},
         .surface = ImageSurfaceLayout::EncoderNv12}));
  }
  if (input.node) { // an own Preproc may leave its input's size and format open
    try {
      if (!seed.empty()) {
        session_build_apply_input_contract(
            route, sample_from_tensors(TensorList(seed.begin(), seed.end())));
      } else { // what the Input declares
        std::vector<std::shared_ptr<Node>> nodes = route;
        session_build_apply_derived_input_contracts(&nodes);
        if (std::any_of(route.begin(), route.end(), [](const auto& node) {
              return dataflow_image_node(*node) &&
                     static_cast<const Preproc&>(*node).options().input_width() <= 0;
            })) {
          why->code = error_codes::kInputShape; // the first push says the size and the format
          return false;
        }
      }
    } catch (const NeatError&) { // GStreamer's own error for the Node's options
      throw;
    } catch (const std::exception& error) { // the Node says what the tensor lacks
      *why = {seed.empty() ? error_codes::kPipelineShape : error_codes::kInputShape,
              (seed.empty() ? "a frame as declared by Input " : "the tensor given to Input ") +
                  dataflow_names_text(input.names),
              error.what()};
      return false;
    }
  }
  // Their colour is what the last ColorConvert makes; a Resize keeps the one it gets.
  for (const auto& node : route) {
    const auto* const image = dynamic_cast<const Preproc*>(node.get());
    const auto* const policy = image ? internal::ImageTransformAccess::policy(*image) : nullptr;
    if (policy && policy->mode == internal::ImageTransformMode::ColorConvert) {
      input.colour = policy->colorimetry.empty() ? std::optional(policy->color) : std::nullopt;
    }
  }
  // The stages, from the contracts GStreamer's build compiles and lowers for the same nodes under
  // the same Graph options. The input's pool is where GStreamer puts it: Dms0 in front of a model
  // fragment (Auto), or as declared.
  const auto geometries = std::make_shared<DataflowDecodeGeometries>();
  input.model = plan_dataflow_model_route(route, options, input.input, seed, why, nullptr, {},
                                          input.node, geometries);
  input.geometries = geometries->empty() ? nullptr : geometries;
  if (input.model && input.model->frame_input && !input.model->input_shape.empty() &&
      !input.input.shape.empty()) { // a pushed frame gets the stage's batch axis before its check
    input.input.shape = input.model->input_shape;
    input.input.max_shape.clear();
  }
  if (input.model && input.model->ev74_input) {
    // In front of a kernel on the EV74 the pool is linux,cma whatever was declared: the EV74
    // reaches no other memory. A pushed tensor of the DMS heap is copied into a slot.
    input.input.memory_policy =
        pipeline_internal::legacy_input_memory_policy(pipeline_internal::InputMemoryTarget::Cma);
  }
  return input.model != nullptr;
}

void throw_no_default_input(const char* where) {
  throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                           ": graph has no unambiguous default input; build without a seed or "
                           "make the connected graph topology unambiguous");
}

InputOptions dataflow_seed_input_options(const Graph& graph) {
  const DataflowGraphView view = DataflowGraphAccess::view(graph);
  const Qualification q = qualify(view);
  return !q.declined && !q.mistake && q.inputs.size() == 1U ? *view.inputs[q.inputs.front()]
                                                            : InputOptions{};
}

std::optional<DataflowRunConfig> plan_dataflow_run(const Graph& graph, const RunOptions& opt,
                                                   const DataflowSeed& seed, const char* where,
                                                   DataflowNotCarried* why) {
  DataflowGraphView view = DataflowGraphAccess::view(graph);
  for (std::shared_ptr<Node>& node : view.vertices) {
    // A Preproc keeps the first size and format it is given (plan_dataflow_input_route).
    if (const auto* preproc = seed.trial ? dynamic_cast<const Preproc*>(node.get()) : nullptr) {
      node = std::make_shared<Preproc>(*preproc);
    }
  }
  if (view.linear && (!seed.tensors.empty() || !seed.unsupported.empty())) {
    // A seeded build of a linear graph without an Input, or with a source, is the application's
    // mistake: GStreamer's build refuses it first, and so does this one, with its text.
    enforce_push_run_mode(view.vertices, "Graph::build(input)");
  }
  Qualification q = qualify(view);
  const char* const call = where ? where : "Graph::build";
  if (q.mistake) {
    throw_match_mistake(call, *q.mistake);
  }
  if (q.declined) {
    *why = std::move(q.declined);
    return std::nullopt;
  }
  if (!q.matches.empty() &&
      (q.matches.front().policy == CombinePolicy::None || q.inputs.size() == 1U) &&
      (!seed.tensors.empty() || !seed.unsupported.empty())) {
    throw_match_mistake(call, {error_codes::kInputShape,
                               "\"" + q.matches.front().name +
                                   "\" matches several branches, which one seed cannot give",
                               "build without a seed"});
  }
  if (!seed.unsupported.empty()) {
    *why = DataflowNotCarried{error_codes::kInputShape, "the seed", seed.unsupported};
    return std::nullopt;
  }
  if (!seed.tensors.empty() && q.inputs.size() != 1U) {
    throw_no_default_input(where);
  }
  DataflowNotCarried declined;
  DataflowRunConfig config = derive_config(graph, view, q, opt, seed.tensors, &declined);
  if (declined) {
    *why = std::move(declined);
    return std::nullopt;
  }
  return config;
}

#endif // SIMANEAT_WITH_DATAFLOW

} // namespace simaai::neat::runtime
