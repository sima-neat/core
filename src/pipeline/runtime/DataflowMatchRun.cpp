// The Session of a graph's matches by capture time (DataflowMatchRun.h): its Net, what a push into
// it checks, and why a pull of it found nothing.

#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowMatchRun.h"

#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowMatch.h"
#include "pipeline/runtime/DataflowTensorCodec.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <utility>

namespace simaai::neat::runtime {

namespace {

// A branch whose last item is used again keeps more items when they are small (the slots are its
// producer's own pool's): a position pushed at 100 Hz beside a slow model needs them.
constexpr std::uint32_t kHeldReused = 256;
constexpr std::size_t kSmallItem = 4096;
// Of a camera in front of a Model whose other inputs are all reused: no frame waits for an item.
constexpr std::uint32_t kHeldAlone = 2;

std::chrono::nanoseconds to_ns(std::chrono::milliseconds ms) {
  constexpr auto kMax = std::chrono::nanoseconds::max();
  return ms > std::chrono::duration_cast<std::chrono::milliseconds>(kMax)
             ? kMax
             : std::chrono::nanoseconds(ms);
}

void check(const df::Status& status, const char* where) {
  if (status) {
    pipeline_internal::throw_dataflow_error(*status, where, {},
                                            pipeline_internal::DataflowErrorSite::Build);
  }
}

// Boxes are in the pixels of one image. Refuses a box decode behind images that are not alike,
// which would map them by one image without saying which.
void check_boxes(const DataflowMatchConfig& match, std::span<const DataflowImageInput> images,
                 const char* where) {
  const bool boxes = std::ranges::any_of(match.model_route, [](const std::shared_ptr<Node>& node) {
    const auto* decode = dynamic_cast<const SimaBoxDecode*>(node.get());
    return decode && decode->decode_type_internal() != BoxDecodeType::SuperPoint; // points: of none
  });
  if (!boxes || images.empty()) {
    return;
  }
  const PreprocessRuntimeMeta& first = *images.front().route->output.preprocess;
  bool alike = true;
  bool one_size = true;
  std::string sizes;
  std::string resized;
  for (const DataflowImageInput& image : images) {
    const PreprocessRuntimeMeta& facts = *image.route->output.preprocess;
    const auto branch =
        std::ranges::find(match.branches, image.item, &DataflowMatchConfig::Branch::item);
    const auto text = [&](int width, int height) {
      return (&image == &images.front()  ? ""
              : &image == &images.back() ? " and "
                                         : ", ") +
             std::to_string(width) + "x" + std::to_string(height) + " (\"" + branch->name + "\")";
    };
    sizes += text(facts.original_width, facts.original_height);
    resized += text(facts.resized_width, facts.resized_height);
    alike = alike && same_decode_facts(facts, first);
    one_size = one_size && facts.original_width == first.original_width &&
               facts.original_height == first.original_height;
  }
  if (!alike) {
    throw_match_mistake(
        where, boxes_of_several_images({match.name, true}, one_size ? resized : sizes, one_size));
  }
}

} // namespace

std::shared_ptr<const DataflowModelRoute>
plan_dataflow_match_model(const DataflowMatchConfig& match,
                          std::span<const DataflowDecodedFrame> cameras, const char* where,
                          pipeline_internal::DataflowNotCarried* why) {
  const auto options = [](const auto& route) -> const InputOptions& {
    return static_cast<const Input&>(*route.front()).options();
  };
  std::vector<DataflowImageInput> images;
  for (std::size_t k = 0; k < match.branches.size(); ++k) {
    const DataflowMatchConfig::Branch& branch = match.branches[k];
    if (branch.images.empty()) {
      continue;
    }
    const InputOptions& declared = options(branch.images);
    DataflowDecodedFrame frame = cameras[k];
    if (!branch.of_camera()) { // an NV12 Input's, both planes tight: of the one size it declares
      frame.width = frame.pitch = static_cast<std::uint32_t>(declared.width);
      frame.height = static_cast<std::uint32_t>(declared.height);
      frame.uv_offset = std::uint64_t{frame.pitch} * frame.height;
      frame.bytes = frame.uv_offset + frame.uv_offset / 2U;
    }
    const bool planar = branch.of_camera() || dataflow_frame_format(declared, {}) == "NV12";
    images.push_back(
        {branch.item, plan_dataflow_model_route(branch.images, match.graph_options, declared, {},
                                                why, planar ? &frame : nullptr)});
    if (!images.back().route) {
      if (why->remedy == pipeline_internal::DataflowRemedy::Backend) {
        throw_match_mistake(
            where, images_refused({{match.name, true}, branch.name, branch.from_text}, why->fact));
      }
      return nullptr;
    }
  }
  check_boxes(match, images, where);
  auto model =
      plan_dataflow_model_route(match.model_route, match.graph_options, options(match.model_route),
                                {}, why, /*decoded=*/nullptr, images);
  if (!model && !images.empty() && why->remedy == pipeline_internal::DataflowRemedy::Backend) {
    throw_match_mistake(
        where,
        {why->code ? why->code : error_codes::kPipelineShape, why->subject + ": " + why->fact, {}});
  }
  return model;
}

namespace {
// The one of the Nodes behind `match` that takes its tensors.
std::string first_node(const DataflowMatchConfig& match) {
  const auto first = std::ranges::find_if(match.model_route, [](const std::shared_ptr<Node>& node) {
    return dynamic_cast<const NodeContractProvider*>(node.get()) != nullptr;
  });
  return "node " + (*first)->kind();
}
} // namespace

void DataflowMatchedConfig::place_results(std::shared_ptr<const DataflowModelRoute>& route,
                                          DataflowMatchConfig::From from, std::size_t source,
                                          std::size_t model) const {
  const bool read = std::ranges::any_of(matches, [&](const DataflowMatchConfig& match) {
    return match.node && (!match.model || match.model->ev74_input) &&
           std::ranges::any_of(match.branches, [&](const DataflowMatchConfig::Branch& branch) {
             return branch.from == from && branch.source == source && branch.model == model;
           });
  });
  if (read) {
    auto placed = std::make_shared<DataflowModelRoute>(*route);
    placed->dsp_output = true;
    route = std::move(placed);
  }
}

std::optional<Tensor> dataflow_result_tensor(const DataflowPulledTensor& result, std::string branch,
                                             pipeline_internal::DataflowNotCarried* why) {
  std::string fact;
  if (!result.more.empty()) {
    fact = "it gives " + std::to_string(result.more.size() + 1U) +
           " tensors, and a Node behind a match takes one of each branch: pull them, and push each "
           "into an Input of its own";
  } else if (result.tess || result.wire || !result.planes.empty()) {
    fact = "its result is no dense tensor, and a Node behind a match takes one of each branch: "
           "pull it, and push the tensor that the Node reads into an Input of its own";
  }
  if (!fact.empty()) {
    *why = {error_codes::kPipelineShape, std::move(branch), std::move(fact)};
    return std::nullopt;
  }
  InputOptions given;
  given.shape = result.shape;
  given.dtype = result.dtype;
  std::optional<Tensor> tensor = dataflow_declared_tensor(given);
  if (tensor) {
    tensor->semantic.quant = result.quant;
  }
  return tensor;
}

std::shared_ptr<const DataflowModelRoute>
plan_dataflow_match_nodes(const DataflowMatchConfig& match, std::span<const Tensor> tensors,
                          pipeline_internal::DataflowNotCarried* why) {
  std::shared_ptr<const DataflowModelRoute> route =
      plan_dataflow_model_route(match.model_route, match.graph_options,
                                static_cast<const Input&>(*match.model_route.front()).options(),
                                tensors, why, /*decoded=*/nullptr, {}, /*node=*/!match.of_model);
  if (!route) {
    return nullptr;
  }
  const auto decline = [&](std::string fact) {
    *why = {nullptr, first_node(match), std::move(fact)};
    return nullptr;
  };
  const std::string given =
      MatchSubject{match.name}.text() + " gives " + std::to_string(tensors.size());
  if (route->inputs.size() != tensors.size()) {
    const std::size_t takes = std::max<std::size_t>(route->inputs.size(), 1U);
    return decline("it takes " + (takes == 1U ? "one tensor" : std::to_string(takes) + " tensors") +
                   ", and " + given +
                   (takes == 1U ? ": put a Node that reads all of them in front of it"
                                : ": connect one branch for each to it"));
  }
  if (!route->constants.bytes.empty()) {
    return decline("its kernel reads constants beside its inputs, which " +
                   MatchSubject{match.name}.text() +
                   " does not give: connect it to one Input that takes all of its tensors");
  }
  for (std::size_t k = 0; k < tensors.size(); ++k) {
    const DataflowModelRoute::PackedInput& takes = route->inputs[k];
    if (takes.dtype != tensors[k].dtype || takes.bytes != tensors[k].dense_bytes_tight()) {
      return decline(
          "it reads " + dataflow_tensor_text(takes.dtype, takes.shape) + " from \"" +
          std::ranges::find(match.branches, k, &DataflowMatchConfig::Branch::item)->name +
          "\", which gives " + dataflow_tensor_text(tensors[k].dtype, tensors[k].shape));
    }
  }
  return route;
}

namespace {

// The Model, or the Nodes, `model` of `match` behind its TimeMatch `op`: each output of the match
// into the input port of that branch, and the results into a Fetch per Output, added to `run`.
void add_matched_model(df::Net& net, const DataflowRunConfig& config,
                       const DataflowMatchConfig& match, const DataflowModelRoute& model,
                       std::size_t index, std::span<const DataflowMatchSource> sources,
                       df::OperatorRef<df::TimeMatch> op, DataflowMatchRun& run) {
  const char* const where = config.where.c_str();
  DataflowRouteBranches branches;
  for (std::size_t k = 0; k < sources.size(); ++k) {
    branches.ports.push_back(*sources[k].spec);
    const DataflowMatchConfig::Branch& branch = match.branches[k];
    branches.items.push_back(branch.item);
    branches.offsets.push_back(
        sources[k].result ? static_cast<std::size_t>(sources[k].result->byte_offset) : 0U);
    branches.reused |= std::uint64_t{branch.reuse ? 1U : 0U} << k;
  }
  std::vector<DataflowRouteOutput> outputs;
  for (const std::size_t o : match.outputs) {
    outputs.push_back({"output " + std::to_string(o),
                       config.outputs[o].depth(model.stages.back().output_bytes,
                                               config.outputs[o].terminal_depth),
                       config.outputs[o].terminal_drop});
  }
  df::LinkPolicy into = kDataflowRouteLink;
  into.depth = std::max(into.depth, model.stages.front().queue);
  // Lines behind one Combine have its name, and may run the same Node.
  const std::string own =
      " (" + match.name + (index == 0U ? "" : " " + std::to_string(index)) + ")";
  const DataflowRoutePart part =
      add_dataflow_route(net, model, match.model_nodes, load_dataflow_model_route(model, where),
                         {op.out(0), branches.ports.front(), into}, outputs, where,
                         pipeline_internal::DataflowErrorSite::Build, /*joined=*/false,
                         /*media=*/false, {}, own, &branches);
  for (std::uint32_t k = 1; k < sources.size(); ++k) {
    check(net.connect(op.out(k), df::OperatorRef<df::Operator>{part.first}.in(k), into), where);
  }
  for (std::size_t k = 0; k < outputs.size(); ++k) {
    run.outputs.push_back({.output = match.outputs[k],
                           .match = index,
                           .fetch = df::OperatorRef<df::Fetch>{part.fetches[k]},
                           .bound = nullptr,
                           .times = run.times.get()});
  }
  run.timed.insert(run.timed.end(), part.timed.begin(), part.timed.end());
}

// The match `match` behind `sources` (per branch) into `net`: its TimeMatch, whose index it gives,
// its Model or Nodes `model` behind it (null: none), and a Fetch per Output, added to `run`.
std::uint32_t add_match(df::Net& net, const DataflowRunConfig& config,
                        const DataflowMatchConfig& match, const DataflowModelRoute* model,
                        std::size_t index, std::span<const DataflowMatchSource> sources,
                        DataflowMatchRun& run, df::Status& status) {
  df::TimeMatch::Options options;
  options.limit = to_ns(match.within);
  options.in_turn = match.in_turn();
  options.output = model ? df::TimeMatch::Output::Each : df::TimeMatch::Output::Set;
  std::size_t bytes = 0; // of a whole match
  for (std::size_t k = 0; k < sources.size(); ++k) {
    const auto& reuse = match.branches[k].reuse;
    bytes += df::slot_bytes(*sources[k].spec);
    options.inputs.push_back({.spec = *sources[k].spec,
                              .hold = reuse && df::slot_bytes(*sources[k].spec) <= kSmallItem
                                          ? kHeldReused
                                          : sources[k].hold,
                              .reuse_age = reuse ? std::optional(to_ns(*reuse)) : std::nullopt});
  }
  const df::OperatorRef<df::TimeMatch> op = net.add<df::TimeMatch>(
      "match " + std::to_string(index) + " (" + match.name + ")", std::move(options));
  for (std::uint32_t k = 0; !status && k < sources.size(); ++k) {
    status = net.connect(sources[k].from, op.in(k), sources[k].link);
  }
  if (model) {
    if (!status) {
      add_matched_model(net, config, match, *model, index, sources, op, run);
    }
    return op.index;
  }
  for (const std::size_t o : match.outputs) {
    const DataflowOutputConfig& output = config.outputs[o];
    const df::OperatorRef<df::Fetch> fetch =
        net.add<df::Fetch>("output " + std::to_string(o), df::TimeMatch::set_spec(),
                           df::Fetch::Options{.retained = 1});
    run.outputs.push_back({.output = o, .match = index, .fetch = fetch});
    if (!status) {
      status =
          net.connect(op.out(), fetch.in(),
                      df::LinkPolicy{.depth = output.depth(bytes, output.terminal_depth),
                                     .overflow = output.terminal_drop ? df::Overflow::DropOldest
                                                                      : df::Overflow::Block,
                                     .stale_after = {}});
    }
  }
  return op.index;
}

// How many items `match` keeps of each branch that is pushed. A pushed item reaches the match at
// once, and the results of a Model behind an Input come later: queue_depth items wait in front of
// it, two are in each of its stages and one behind it, and what its Queues hold. What is pushed at
// the same rate is as far ahead, and a store that is full gives up its newest item. So the slowest
// Model of the match says it for every pushed branch: queue_depth + 3 per stage and its Queues, and
// never fewer than 16. A match in turn keeps nothing itself: there it is the depth of the links
// beside the Model.
std::uint32_t held_of_pushed(const DataflowRunConfig& config, const DataflowMatchConfig& match) {
  std::size_t held = match.in_turn() ? static_cast<std::size_t>(config.run.queue_depth)
                                     : std::size_t{kDataflowMatchHeld};
  for (const DataflowMatchConfig::Branch& branch : match.branches) {
    if (branch.from == DataflowMatchConfig::From::InputModel) {
      const auto& behind = config.inputs[branch.source].models[branch.model];
      std::size_t ahead = static_cast<std::size_t>(config.run.queue_depth);
      for (const DataflowModelStage& stage : behind.model->stages) {
        ahead += 3U + stage.queue;
      }
      if (match.in_turn()) { // what waits behind the Model
        ahead += branch.queues.depth(behind.model->stages.back().output_bytes);
      }
      held = std::max(held, ahead);
    }
  }
  return static_cast<std::uint32_t>(held);
}

// The Inputs of a Combine that waits, in the order of its Feeds: the last one, which may wait for
// room, has a Model if any has.
std::vector<std::size_t> combine_inputs(const DataflowRunConfig& config,
                                        const DataflowMatchConfig& match) {
  std::vector<std::size_t> inputs;
  for (const DataflowMatchConfig::Branch& branch : match.branches) {
    if (std::ranges::count(inputs, branch.source) == 0) {
      inputs.push_back(branch.source);
    }
  }
  std::ranges::stable_partition(inputs,
                                [&](std::size_t i) { return config.inputs[i].models.empty(); });
  return inputs;
}

std::string quoted(const std::string& name) {
  return "\"" + name + "\"";
}

std::string duration_text(std::int64_t ns) {
  char text[32];
  if (ns >= 1'000'000'000) {
    std::snprintf(text, sizeof text, "%.1f s", static_cast<double>(ns) / 1e9);
  } else {
    std::snprintf(text, sizeof text, "%.0f ms", static_cast<double>(ns) / 1e6);
  }
  return text;
}

const char* clock_name(ClockId clock) {
  switch (clock) {
  case ClockId::None:
    return "ClockId::None";
  case ClockId::Monotonic:
    return "ClockId::Monotonic";
  case ClockId::Tai:
    return "ClockId::Tai";
  case ClockId::SensorLocal:
    return "ClockId::SensorLocal";
  }
  return "ClockId::?";
}

std::string call_of(const std::string& where, const std::vector<std::string>& input_names) {
  return where.substr(0, where.find('(')) +
         (input_names.empty() ? "" : "(" + quoted(input_names.front()) + ")");
}

// A push of the application's, for messages: Run::push("cloud"): . `where` is "Run::push", also as
// "Run::push(name)".
std::string call_text(const std::string& where, const std::vector<std::string>& input_names) {
  return call_of(where, input_names) + ": ";
}

// The rows of `match` in the Session's report, in its branches' order.
std::vector<df::MatchInputReport> rows_of(const df::Session& session,
                                          const DataflowMatchRun::Match& match) {
  std::vector<df::MatchInputReport> rows = session.report().matches;
  std::erase_if(rows, [&match](const auto& row) { return row.op != match.op; });
  return rows;
}

// The Nodes behind `match` for what `sources` (per branch) give, its cameras connected.
std::shared_ptr<const DataflowModelRoute>
plan_connected(const DataflowRunConfig& config, const DataflowMatchConfig& match,
               std::span<const DataflowMatchSource> sources) {
  pipeline_internal::DataflowNotCarried why;
  std::vector<Tensor> tensors(sources.size());
  for (std::size_t k = 0; !why && k < sources.size(); ++k) {
    const DataflowMatchConfig::Branch& branch = match.branches[k];
    std::optional<Tensor> given =
        sources[k].result
            ? dataflow_result_tensor(
                  *sources[k].result,
                  "branch " + quoted(branch.name) + " of " + MatchSubject{match.name}.text(), &why)
            : dataflow_declared_tensor(config.inputs[branch.source].input);
    if (given) {
      tensors[branch.item] = std::move(*given);
    }
  }
  auto nodes = why ? nullptr : plan_dataflow_match_nodes(match, tensors, &why);
  if (!nodes) {
    pipeline_internal::throw_dataflow_not_carried(config.where.c_str(), why);
  }
  return nodes;
}

} // namespace

void add_dataflow_matches(
    DataflowMatchRun* run, df::Net& net, const DataflowRunConfig& config,
    const DataflowMatchedConfig& matched, std::span<const std::unique_ptr<DataflowInputPort>> ports,
    const std::function<DataflowMatchSource(const DataflowMatchConfig&,
                                            const DataflowMatchConfig::Branch&)>& camera) {
  const char* const where = config.where.c_str();
  // `combined`: of an Input of a Combine, whose links into it lose nothing.
  const auto feed_link = [&config](std::uint32_t depth, bool drop, bool combined) {
    df::Overflow overflow = df::Overflow::Block;
    if (drop || (!combined && config.link_policy == OverflowPolicy::KeepLatest)) {
      overflow = df::Overflow::DropOldest;
    } else if (!combined && config.link_policy == OverflowPolicy::DropIncoming) {
      overflow = df::Overflow::DropIncoming;
    }
    return df::LinkPolicy{.depth = depth, .overflow = overflow, .stale_after = {}};
  };
  if (!matched.cameras.empty()) {
    run->clock = matched.files ? ClockId::SensorLocal : ClockId::Monotonic;
  }
  const auto depth = static_cast<std::uint32_t>(config.run.queue_depth);
  const auto output_name = [](std::size_t o) { return "output " + std::to_string(o); };
  df::Status status;
  for (const std::size_t i : matched.inputs) {
    const DataflowInputConfig& in = config.inputs[i];
    const std::string name = in.names.empty() ? std::to_string(i) : in.names.front();
    std::string why;
    // The build has checked that the declaration binds (DataflowGraphCompiler.cpp, derive_config).
    DataflowMatchRun::Fed& fed = run->feds[i];
    fed.port = ports[i].get();
    const DataflowInputPort::Bound* const pushed = ports[i]->bound(); // by its first item
    fed.binding =
        pushed ? pushed->binding
               : bind_dataflow_input(in.input, nullptr, &why, {where, error_codes::kInputShape})
                     .value();
    bool combined = false;
    std::uint32_t model_depth = depth;
    for (const DataflowMatchConfig& match : matched.matches) {
      combined = combined || (match.in_turn() && match.takes(i));
    }
    if (!matched.matches.empty()) { // of a Combine that waits, all are of the same branches
      const DataflowMatchConfig& match = matched.matches.front();
      if (match.waits() && combine_inputs(config, match).back() != i) {
        model_depth = held_of_pushed(config, match);
      }
    }
    if (!in.models.empty()) {
      fed.views.push_back({.binding = fed.binding, .fetches = {}, .head = {}});
      fed.views.front().binding.at_bound = true;
      // Checked with the declaration.
      (void)bind_dataflow_model_input(*in.model, in.input, fed.binding);
    }
    const df::OperatorRef<df::Feed> feed = net.add<df::Feed>(
        "input " + name, fed.binding.spec,
        df::Feed::Options{
            .stream = df::StreamId{ports[i]->stream()}, .loans = in.feed_loans, .max_links = 0});
    fed.feed = feed.index;
    for (const std::size_t o : in.outputs) {
      const DataflowOutputConfig& output = config.outputs[o];
      const df::OperatorRef<df::Fetch> fetch =
          net.add<df::Fetch>(output_name(o), fed.binding.spec, df::Fetch::Options{.retained = 1});
      check(net.connect(feed.out(), fetch.in(),
                        feed_link(output.depth(df::slot_bytes(fed.binding.spec)),
                                  output.terminal_drop, false)),
            where);
      (in.models.empty() ? fed.fetches : fed.views.front().fetches).push_back(fetch.index);
    }
    for (std::size_t m = 0; m < in.models.size(); ++m) {
      const DataflowInputConfig::Results& behind = in.models[m];
      std::vector<DataflowRouteOutput> outputs;
      for (const std::size_t o : behind.outputs) {
        outputs.push_back({output_name(o),
                           config.outputs[o].depth(behind.model->stages.back().output_bytes),
                           config.outputs[o].terminal_drop});
      }
      DataflowRoutePart part = add_dataflow_route(
          net, *behind.model, behind.nodes, load_dataflow_model_route(*behind.model, where),
          {feed.out(), fed.binding.spec,
           feed_link(model_depth + behind.model->stages.front().queue, false, combined)},
          outputs, where, pipeline_internal::DataflowErrorSite::Build, /*joined=*/false,
          /*media=*/false, {}, " (" + name + (m == 0U ? "" : " " + std::to_string(m)) + ")");
      run->timed.insert(run->timed.end(), part.timed.begin(), part.timed.end());
      DataflowInputBinding results = fed.binding;
      results.pulled = &behind.model->output;
      fed.views.push_back({std::move(results), std::move(part.fetches), std::move(part.results)});
    }
  }
  for (const DataflowMatchConfig& match : matched.matches) {
    std::vector<DataflowMatchSource> sources;
    const std::uint32_t held = held_of_pushed(config, match);
    // A match in turn: the links from the pushed Inputs are equally deep, whichever a Queue is in
    // front of: with room on one, a push finds room on all (DataflowCombine.h).
    std::uint32_t queued = 0;
    for (const DataflowMatchConfig::Branch& branch : match.branches) {
      if (match.in_turn() && branch.from == DataflowMatchConfig::From::Input) {
        const std::size_t bytes = df::slot_bytes(run->feds.at(branch.source).binding.spec);
        queued = std::max(queued, branch.queues.depth(bytes));
      }
    }
    auto names = std::make_shared<std::vector<std::string>>();
    for (const DataflowMatchConfig::Branch& branch : match.branches) {
      if (branch.of_camera()) {
        sources.push_back(camera(match, branch));
      } else if (const DataflowMatchRun::Fed& fed = run->feds.at(branch.source);
                 branch.from == DataflowMatchConfig::From::Input) {
        sources.push_back(
            {.from = df::OperatorRef<df::Feed>{fed.feed}.out(),
             .spec = &fed.binding.spec,
             .link = feed_link(match.in_turn()
                                   ? held + queued
                                   : depth + branch.queues.depth(df::slot_bytes(fed.binding.spec)),
                               false, match.in_turn()),
             .hold = branch.reuse ? kDataflowMatchHeld : held});
      } else {
        const DataflowHead& results = fed.views[branch.model + 1U].head;
        df::LinkPolicy link = results.link;
        link.depth = std::max(link.depth, branch.queues.depth(df::slot_bytes(results.spec)));
        sources.push_back(
            {.from = results.from,
             .spec = &results.spec,
             .link = link,
             .hold = branch.reuse ? kDataflowMatchHeld : held,
             .result = &config.inputs[branch.source].models[branch.model].model->output});
      }
      names->push_back(branch.name);
    }
    if (const auto once = [](const auto& branch) { return !branch.reuse; };
        match.model && sources.front().frame && std::ranges::count_if(match.branches, once) == 1) {
      sources.front().hold = kHeldAlone; // plan_matched_model puts that branch first
    }
    const std::size_t index = run->matches.size();
    std::shared_ptr<const DataflowModelRoute> model =
        index < run->nodes.size() ? run->nodes[index] : match.model;
    if (model && std::ranges::any_of(sources, &DataflowMatchSource::frame)) {
      std::vector<DataflowDecodedFrame> frames;
      for (const DataflowMatchSource& source : sources) {
        frames.push_back(source.frame ? *source.frame : DataflowDecodedFrame{});
      }
      pipeline_internal::DataflowNotCarried not_carried;
      model = plan_dataflow_match_model(match, frames, where, &not_carried);
      if (!model) {
        pipeline_internal::throw_dataflow_not_carried(where, not_carried);
      }
    } else if (!model && match.node) {
      model = plan_connected(config, match, sources);
    }
    const std::uint32_t op =
        add_match(net, config, match, model.get(), index, sources, *run, status);
    check(status, where);
    run->matches.push_back({.config = &match,
                            .op = op,
                            .names = std::move(names),
                            .bound = {},
                            .model = model,
                            .results = {}});
    if (model) {
      const DataflowMatchConfig::Branch& first = match.branches.front();
      DataflowInputBinding& results = run->matches.back().results;
      if (first.of_camera()) {
        results.spec = *sources.front().spec;
      } else {
        results = run->feds.at(first.source).binding;
      }
      results.pulled = &model->output;
    }
  }
}

void DataflowMatchRun::clear() {
  if (session == &own) {
    std::destroy_at(&own);
  }
  session = nullptr;
  feds.clear();
  matches.clear();
  outputs.clear();
  timed.clear();
}

void DataflowMatchRun::bind(df::Session& running) {
  session = &running;
  // Per Input: what it is bound to; with Models, the item as it was pushed, then their results.
  std::map<std::size_t, std::vector<const DataflowInputPort::Bound*>> bound;
  for (auto& [i, fed] : feds) {
    const DataflowInputPort::Bound* const pushed =
        &fed.port->bind_shared(*this, std::move(fed.binding), fed.feed, fed.fetches);
    if (fed.views.empty()) {
      bound[i] = {pushed};
    }
    const DataflowInputConfig& in = fed.port->config();
    for (std::size_t v = 0; v < fed.views.size(); ++v) {
      Fed::View& view = fed.views[v];
      DataflowInputPort::Bound& read =
          *views.emplace_back(std::make_unique<DataflowInputPort::Bound>(
              std::move(view.binding), session, fed.feed, view.fetches));
      // As it was pushed: where the Input's pool is. Behind a Model: device memory.
      read.device = read.binding.spec.memory != df::MemoryKind::Host || read.binding.pulled;
      bound[i].push_back(&read);
      const std::vector<std::size_t>& own = v == 0U ? in.outputs : in.models[v - 1U].outputs;
      for (std::size_t k = 0; k < own.size(); ++k) {
        outputs.push_back({.output = own[k],
                           .fetch = read.fetches[k],
                           .bound = &read,
                           .times = v == 0U ? nullptr : fed.port->publish_times(v - 1U)});
      }
    }
    for (Fetched& output : outputs) { // of what is behind a Combine of this Input alone
      if (output.match == kNoMatch || output.times || !matches[output.match].model) {
        continue;
      }
      const DataflowMatchConfig& match = *matches[output.match].config;
      if (match.in_turn() && match.branches.front().source == i) {
        output.times = fed.port->publish_times();
      }
    }
  }
  feds.clear();
  for (Match& match : matches) {
    for (const DataflowMatchConfig::Branch& branch : match.config->branches) {
      const bool results = branch.from == DataflowMatchConfig::From::InputModel;
      match.bound.push_back(
          branch.of_camera() ? nullptr : bound.at(branch.source)[results ? branch.model + 1U : 0U]);
    }
    if (!match.model) {
      continue;
    }
    DataflowInputPort::Bound* const results =
        views
            .emplace_back(std::make_unique<DataflowInputPort::Bound>(
                std::move(match.results), session,
                match.bound.front() ? match.bound.front()->feed.op : 0U,
                std::vector<std::uint32_t>{}))
            .get();
    results->device = true;
    for (Fetched& output : outputs) {
      if (output.match < matches.size() && &matches[output.match] == &match) {
        output.bound = results;
      }
    }
  }
}

void start_dataflow_match(DataflowMatchRun* run, const DataflowRunConfig& config,
                          const DataflowMatchedConfig& matched,
                          std::span<const std::unique_ptr<DataflowInputPort>> ports,
                          const char* where, pipeline_internal::DataflowErrorSite site) {
  df::Net net;
  add_dataflow_matches(run, net, config, matched, ports, {});
  df::PlanReport failure;
  df::CompileOptions options{
      .force_fine_clock = false, .retention_limit_bytes = 0, .failure_report = &failure};
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
  options.blocks = &df::runner::block_source(); // as an Input's own Session (DataflowInputPort.cpp)
#endif
  df::Result<df::Plan> plan = std::move(net).compile(options);
  if (const df::Error* error = df::failure(plan)) {
    pipeline_internal::throw_dataflow_error(*error, where, failure.mismatch, site);
  }
  run->plan = std::get<df::Plan>(plan).report();
  df::Result<df::Session> session =
      std::get<df::Plan>(std::move(plan)).instantiate(df::SessionOptions{});
  if (const df::Error* error = df::failure(session)) {
    pipeline_internal::throw_dataflow_error(
        *error, where, pipeline_internal::dataflow_queue_note(*error, config.queues), site);
  }
  run->bind(*std::construct_at(&run->own, std::get<df::Session>(std::move(session))));
  if (const df::Status status = run->own.start()) {
    pipeline_internal::throw_dataflow_error(*status, where, {}, site);
  }
}

namespace {

// A pushed item while it waits, and its slot.
struct WaitingItem final : DataflowCombine::Item {
  TensorList tensors;
  df::Stamp stamp;
  DataflowInputPort::Bound* bound = nullptr;
  bool wrappable = false;
  const DataflowModelRoute* planar = nullptr; ///< a Model's of NV12 frames: its port is their bytes
  bool tensor_sample = false;                 ///< pushed as a Sample of kind Tensor
  DataflowInputPort* port = nullptr;
  std::optional<DataflowAttributes::Item> facts; ///< what the message has no room for
  DataflowAttributes* table = nullptr;           ///< where they go when the frame does

  // As DataflowInputPort::publish: the storage the tensor came in when that is safe, else a copy.
  df::Result<DataflowCombine::Slot> slot(df::Session& session, df::FeedRef feed,
                                         df::Acquire acquire, df::Deadline room) const override {
    namespace codec = dataflow_codec;
    DataflowInputPort::Bound& b = *bound;
    const Tensor& first = tensors.front();
    df::Block wrap;
    const bool wrapped =
        wrappable &&
        (b.device ? dataflow_device::wrap_tensor(first, b.binding.spec, b.slot_bytes, b.wrap_mask,
                                                 wrap, b.any_device_memory, b.mapped_wraps.get())
                  : codec::wrap_block(first, b.slot_bytes, b.wrap_mask, codec::map_fn_type(first),
                                      wrap));
    df::Result<df::WriteLoan> loan = session.alloc(feed, acquire, room, wrapped ? &wrap : nullptr);
    if (const df::Error* error = df::failure(loan)) {
      return *error;
    }
    DataflowCombine::Slot out{std::get<df::WriteLoan>(std::move(loan)), stamp, {}, 0};
    if (b.binding.is_record()) {
      out.fields = tensors.size();
      codec::copy_record(b.binding, tensors, out.loan.bytes(), out.extents, "Run::push");
    } else if (planar) {
      if (!wrapped && !copy_dataflow_planar_frame(*planar, first, out.loan.bytes())) {
        codec::throw_input_shape("Run::push: the NV12 frame's planes could not be read");
      }
      out.extents[0].rank = 1;
      out.extents[0].dims[0] = static_cast<std::int64_t>(b.slot_bytes);
    } else if (wrapped) {
      out.extents[0] = codec::wrapped_extent(b.binding, first);
      b.has_wraps.store(true, std::memory_order_relaxed);
    } else {
      out.extents[0] = codec::copy_into(b.binding, first, out.loan.bytes(), "Run::push");
    }
    return out;
  }

  // Not at the push: the table forgets by the order of the pulls, which is that of whole frames.
  void leave(DataflowCombine::Slot& out) const override {
    port->tensor_samples.store(tensor_sample, std::memory_order_relaxed);
    if (facts) {
      out.stamp.frame_id = table->keep(port->index(), *facts);
    }
  }
  void stay(const DataflowCombine::Slot& out) const noexcept override {
    if (facts) {
      table->forget(out.stamp.frame_id);
    }
  }
};

// The number of a pushed item that a Combine goes by; without one it is refused.
std::int64_t combine_key(const DataflowPushItem& item, bool by_pts,
                         const std::vector<std::string>& input_names) {
  const TimePoint& time = item.proposal.source_time;
  const std::int64_t key = !by_pts ? item.proposal.frame_id : time.valid() ? time.ns : -1;
  if (key < 0) { // GStreamer's words
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        call_text(item.where, input_names) +
            (by_pts ? "JoinBundle: missing pts_ns for strict ByPts combine"
                    : "JoinBundle: missing frame_id for strict ByFrame combine"),
        {},
        by_pts ? "tensor.with_stamp(stamp) with source_time set, or Sample::pts_ns"
               : "tensor.with_stamp(stamp) with frame_id set, or Sample::frame_id");
  }
  return key;
}
} // namespace

namespace {
// The Nodes behind `match`, a Combine, for its first whole frame, `frame`, of the Inputs `inputs`.
std::shared_ptr<const DataflowModelRoute>
plan_first_frame(const DataflowMatchConfig& match, const std::vector<std::size_t>& inputs,
                 DataflowCombine::Items frame,
                 std::span<const std::unique_ptr<DataflowInputPort>> ports, const char* where) {
  std::vector<Tensor> tensors;
  for (const DataflowMatchConfig::Branch& branch : match.branches) {
    const auto k = std::ranges::find(inputs, branch.source) - inputs.begin();
    const Tensor& given =
        static_cast<const WaitingItem&>(*frame[static_cast<std::size_t>(k)]).tensors.front();
    tensors.push_back(given.is_contiguous() ? given : given.clone()); // as its slot holds it
  }
  pipeline_internal::DataflowNotCarried why;
  std::shared_ptr<const DataflowModelRoute> nodes = plan_dataflow_match_nodes(match, tensors, &why);
  for (std::size_t k = 0; nodes && k < match.branches.size(); ++k) {
    // A port of a size up to a bound (InputOptions::max_*) would bring items that the kernel reads
    // too much of.
    const DataflowInputBinding& binding = ports[match.branches[k].source]->bound()->binding;
    const auto* const spec = std::get_if<df::TensorSpec>(&binding.spec.payload);
    if (!spec || df::slot_bytes(binding.spec) != nodes->inputs[k].bytes ||
        !std::all_of(spec->shape.dims.begin(), spec->shape.dims.begin() + spec->shape.rank,
                     [](const df::Dim& dim) { return dim.fixed(); })) {
      why = {error_codes::kInputShape, "Input " + quoted(match.branches[k].name),
             "it gives " + binding.text + ", and " + first_node(match) +
                 " takes tensors of one size: declare that shape, without a larger bound"};
      nodes = nullptr;
    }
  }
  if (!nodes) {
    pipeline_internal::throw_dataflow_not_carried(where, why);
  }
  return nodes;
}
} // namespace

void make_dataflow_combine(DataflowMatchRun* run, const DataflowRunConfig& config,
                           const DataflowMatchedConfig& matched,
                           std::span<const std::unique_ptr<DataflowInputPort>> ports,
                           DataflowAttributes* attributes) {
  run->attributes = attributes;
  const DataflowMatchConfig& match = matched.matches.front(); // the others are of its branches
  const std::vector<std::size_t> inputs = combine_inputs(config, match);
  std::vector<std::string> names; // of an Input's own branch, else the Input's
  for (const std::size_t i : inputs) {
    const auto own = std::ranges::find_if(match.branches, [i](const auto& branch) {
      return branch.source == i && branch.from == DataflowMatchConfig::From::Input;
    });
    ports[i]->join(*run, names.size());
    names.push_back(own != match.branches.end()      ? own->name
                    : config.inputs[i].names.empty() ? "input " + std::to_string(i)
                                                     : config.inputs[i].names.front());
  }
  const bool any_behind = std::ranges::any_of(
      matched.matches, [](const DataflowMatchConfig& any) { return any.node || any.model; });
  if (any_behind) {
    run->times = std::make_unique<DataflowPublishTimes>();
  }
  const auto first_frame_plans = [](const DataflowMatchConfig& any) {
    return any.node && !any.model;
  };
  // A Model is loaded at the build.
  const bool at_build =
      match.of_models() || (any_behind && std::ranges::none_of(matched.matches, first_frame_plans));
  const auto make = [&config, &matched, ports, run, inputs, at_build,
                     first_frame_plans](const char* where, DataflowCombine::Items frame) {
    using Site = pipeline_internal::DataflowErrorSite;
    run->clear();
    if (run->nodes.empty()) {
      std::vector<std::shared_ptr<const DataflowModelRoute>> nodes;
      for (const DataflowMatchConfig& any : matched.matches) {
        nodes.push_back(first_frame_plans(any) ? plan_first_frame(any, inputs, frame, ports, where)
                                               : any.model);
      }
      run->nodes = std::move(nodes);
    }
    start_dataflow_match(run, config, matched, ports, where,
                         at_build ? Site::Build : Site::FirstPush);
    DataflowCombine::Feeds feeds{.session = run->session, .of = {}};
    for (const std::size_t i : inputs) {
      feeds.of.push_back(ports[i]->bound()->feed);
    }
    return feeds;
  };
  run->combine = std::make_unique<DataflowCombine>(
      std::move(names), match.policy == CombinePolicy::ByPts, make, DataflowCombine::Limits{});
  if (at_build) {
    (void)run->combine->start(config.where.c_str());
    return;
  }
  for (const std::size_t i : inputs) {
    ports[i]->bind_at_build({});
  }
}

DataflowPushOutcome DataflowInputPort::push_combined(const DataflowPushItem& item) {
  // As every device input's push (dataflow_device::push).
  const DataflowModelRoute* const route = config_.model.get();
  if (route && route->planar_input) { // comes back by device_push_planes
    return dataflow_device::push_frame(*this, *route, item);
  }
  Tensor view;
  DataflowPushItem pushed = item;
  if (route && item.tensors.size() == 1U) {
    pushed.tensors = {&dataflow_model_input_view(*route, item.tensors.front(), view), 1};
  }
  if (device() && item.may_wrap) {
    enforce_device_visible_tensors_or_throw(pushed.tensors, item.where);
  }
  return push(pushed, device(), 0U, /*combined=*/true);
}

DataflowPushOutcome DataflowInputPort::into_combine(Bound& b, const DataflowPushItem& pushed,
                                                    const df::Stamp& stamp, bool wrappable) {
  using Answer = DataflowCombine::Answer;
  DataflowCombine& combine = *match_run_->combine;
  // The program's own number: the stamp's frame_id may become a key of its facts.
  const std::int64_t key = combine_key(pushed, combine.by_pts, config_.names);
  auto item = std::make_shared<WaitingItem>();
  item->tensors.assign(pushed.tensors.begin(), pushed.tensors.end());
  item->stamp = stamp;
  item->bound = &b;
  item->port = this;
  item->planar = config_.model && config_.model->planar_input ? config_.model.get() : nullptr;
  item->bytes = df::slot_bytes(b.binding.spec);
  if (pushed.sample) {
    item->tensor_sample = pushed.sample->kind == SampleKind::Tensor;
  }
  const bool own =
      !config_.model && !config_.node && !dataflow_says_bound(b.binding, pushed.tensors);
  item->facts = DataflowAttributes::Item::of(pushed.tensors, pushed.sample, /*shared=*/true, own,
                                             numbers_apart(pushed));
  if (pushed.geometry) {
    DataflowAttributes::Item::hold(item->facts, pushed.geometry, pushed.pushed_seq);
  }
  if (item->facts) {
    item->facts->frame_id = stamp.frame_id;
  }
  item->table = match_run_->attributes;
  item->wrappable = wrappable;
  for (Tensor& tensor : item->tensors) {
    if (!pushed.may_wrap || run_.config.run.advanced.copy_input || !tensor.storage ||
        !tensor.storage->holder) {
      tensor = tensor.clone(); // the caller may change or free its bytes when the push returns
      item->wrappable =
          !b.binding.is_record() && dataflow_wrap_layout(b.binding, b.slot_bytes, tensor);
    }
  }
  DataflowPublishTimes* const times = match_run_->times.get();
  if (times) { // of the frame, if this item makes it whole
    times->claim(dataflow_now_ns());
  }
  DataflowCombine::Pushed answer =
      combine.push(branch_, key, item, pushed.block,
                   pushed.block ? push_deadline() : df::Deadline{}, pushed.where);
  if (const auto* const sent = std::get_if<df::PublishResult>(&answer.session);
      times && answer.answer == Answer::Sent && sent && sent->published()) {
    times->settle(dataflow_now_ns(), /*entered=*/true, /*evicted=*/false, 0U);
  }
  if (answer.answer == Answer::Full && pushed.block) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputCapacity, call_text(pushed.where, config_.names) + answer.why + ".", {},
        "push the inputs in turn: one item of each for a frame, then the next frame");
  }
  if (answer.answer == Answer::Full) {
    answer.session = df::make_error(df::ErrorCode::Backpressure, df::Phase::Unspecified, "");
  }
  using Stage = DataflowPushOutcome::Stage;
  const Stage stage = answer.answer == Answer::Closed  ? Stage::Unbound
                      : answer.answer == Answer::Waits ? Stage::Waits
                      : answer.answer == Answer::Sent  ? Stage::Publish
                                                       : Stage::Alloc;
  return {stage, std::move(answer.session), {}};
}

void DataflowMatchRun::check_item(const DataflowPushItem& pushed, DataflowInputPort& port) {
  const std::vector<std::string>& input_names = port.config().names;
  if (combine) { // of a check: the push itself asks when it has the Combine's item (into_combine)
    (void)combine_key(pushed, combine->by_pts, input_names);
    return;
  }
  bool by_time = false;
  for (const Match& match : matches) {
    if (!match.config->in_turn()) {
      by_time = true;
    } else if (match.config->takes(port.index())) {
      (void)combine_key(pushed, match.config->policy == CombinePolicy::ByPts, input_names);
      if (!pushed.check) {
        port.tensor_samples.store(pushed.sample && pushed.sample->kind == SampleKind::Tensor,
                                  std::memory_order_relaxed);
      }
    }
  }
  if (!by_time) {
    return;
  }
  const ClockId item = pushed.proposal.source_time.clock;
  ClockId expected = clock.load(std::memory_order_relaxed);
  if (item != ClockId::None &&
      (expected == item ||
       (expected == ClockId::None &&
        (pushed.check || clock.compare_exchange_strong(expected, item, std::memory_order_relaxed) ||
         expected == item)))) {
    return;
  }
  std::string output;
  for (const Match& match : matches) {
    for (const DataflowMatchConfig::Branch& branch : match.config->branches) {
      if (output.empty() && !branch.of_camera() && branch.source == port.index() &&
          !match.config->in_turn()) {
        output = MatchSubject{match.config->name, match.config->model != nullptr}.text();
      }
    }
  }
  const std::string call = call_text(pushed.where, input_names);
  if (item == ClockId::None) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        call + output + " matches this input by capture time, and this item has none.", {},
        "tensor.with_stamp(stamp) with source_time set");
  }
  pipeline_internal::error_util::throw_session_error(
      error_codes::kInputShape,
      call + "this item's time is on " + clock_name(item) + ", and " + output + " matches on " +
          clock_name(expected) + ".",
      {}, "convert it before the push (a Sample names no clock: push Tensors)");
}

void DataflowMatchRun::check_frame_size(const Tensor& frame, const DataflowInputConfig& input,
                                        const char* where) {
  if (!input.matched_images && !(input.model && input.model->frame_input)) {
    return;
  }
  // [height, width] of an NV12 frame's luma, [height, width, channels] of another, or that with a
  // batch axis in front; what is no frame at all the push refuses.
  const Plane* const luma = frame.try_plane(PlaneRole::Y);
  const std::vector<std::int64_t>& pushed = luma ? luma->shape : frame.shape;
  const std::size_t rank = pushed.size();
  const std::size_t lead = rank == 4U ? 1U : 0U;
  // The frame the route was built for ([1, height, width, channels]); an NV12 route's port is
  // bytes, and its Input declares the size (plan_input_models), as that of a matching Model does.
  static const std::vector<std::int64_t> kDeclared;
  const std::vector<std::int64_t>& built = input.model ? input.model->input_shape : kDeclared;
  const auto declared = [&](std::size_t axis) {
    return built.size() == 4U ? built[1U + axis]
                              : std::int64_t{axis == 0U ? input.input.height : input.input.width};
  };
  if (rank < 2U || rank > 4U || (pushed[lead] == declared(0) && pushed[lead + 1U] == declared(1))) {
    return;
  }
  const auto size = [](std::int64_t height, std::int64_t width) {
    return std::to_string(width) + "x" + std::to_string(height);
  };
  pipeline_internal::error_util::throw_session_error(
      error_codes::kInputShape,
      call_text(where, input.names) + "a frame of " + size(pushed[lead], pushed[lead + 1U]) +
          " where the Input declares " + size(declared(0), declared(1)) +
          (input.matched_images
               ? ", and the images of a Model that matches its inputs have one size"
               : ", and the frames that a Model and other branches share have one "
                 "size"),
      {}, "resize the frame before the push");
}

void DataflowMatchRun::check_one_tensor(std::span<const Tensor> tensors,
                                        const DataflowInputConfig& input, const char* where) {
  if (!input.matched_by_node || tensors.size() < 2U) {
    return;
  }
  pipeline_internal::throw_dataflow_not_carried(
      call_of(where, input.names),
      {error_codes::kInputShape,
       "branch " + (input.names.empty() ? std::string("of an Input") : quoted(input.names.front())),
       "it gives " + std::to_string(tensors.size()) +
           " tensors, and a Node behind a match takes one of each branch: give each tensor "
           "an Input of its own"});
}

void DataflowMatchRun::check_geometry(std::span<const Tensor> tensors,
                                      const DataflowInputConfig& input, const char* where) {
  if (input.fixed_decode.empty() || std::ranges::none_of(tensors, [](const Tensor& tensor) {
        return tensor.semantic.preprocess.has_value();
      })) {
    return;
  }
  pipeline_internal::error_util::throw_session_error(
      error_codes::kInputShape,
      call_text(where, input.names) +
          "the tensor says where its image lies (semantic.preprocess), and " + input.fixed_decode +
          ", whose inputs are matched, places all boxes in the one image size it was built with.",
      {},
      "decode the boxes from the Model's tensors yourself, or clear semantic.preprocess if every "
      "image has that size");
}

std::string DataflowMatchRun::timeout_reason(const Fetched& output, int waited_ms) const {
  const Match& match = matches[output.match];
  if (match.config->model) {
    // Matches that are in front of the Model, or in it.
    std::uint64_t given = 0;
    std::uint64_t results = 0;
    for (const df::LinkReport& link : session->report().links) {
      given = link.from_op == match.op && link.from_port == 0U ? link.stats.accepted : given;
      results = link.to_op == output.fetch.op ? link.stats.accepted : results;
    }
    if (given > results) {
      return "the Model has " + std::to_string(given - results) + " matched " +
             (given - results == 1U ? "item" : "items") + " and has not given a result yet";
    }
  }
  const std::vector<df::MatchInputReport> rows = rows_of(*session, match);
  const auto name = [&match](const df::MatchInputReport& row) {
    return quoted((*match.names)[row.input]);
  };
  const df::MatchInputReport* oldest = nullptr; // of the branches whose items are used once
  const df::MatchInputReport* newest = nullptr;
  for (const df::MatchInputReport& row : rows) {
    if (!row.last.valid()) {
      return name(row) + " has given no item yet";
    }
    if (!row.reused) {
      oldest = !oldest || row.last.ns < oldest->last.ns ? &row : oldest;
      newest = !newest || row.last.ns > newest->last.ns ? &row : newest;
    }
  }
  if (!oldest) {
    return {}; // the Session is gone
  }
  const bool monotonic = oldest->last.clock == df::ClockId::Monotonic;
  const auto last_item = [&](const df::MatchInputReport& row) {
    return name(row) + " gave its last item " +
           (monotonic ? duration_text(dataflow_now_ns() - row.last.ns) + " ago"
                      : duration_text(newest->last.ns - row.last.ns) + " before " + name(*newest));
  };
  for (const df::MatchInputReport& row : rows) {
    if (!row.reused || row.missed == 0U) {
      continue;
    }
    const std::string given_up = row.missed == 1U
                                     ? "1 result was given up"
                                     : std::to_string(row.missed) + " results were given up";
    const std::chrono::milliseconds may_be = *match.config->branches[row.input].reuse;
    const std::chrono::nanoseconds age = to_ns(may_be);
    if (row.last.ns > newest->last.ns) {
      return name(row) + " has no item captured " +
             (may_be == std::chrono::milliseconds::max()
                  ? std::string()
                  : "at most " + duration_text(age.count()) + " ") +
             "before the others': " + given_up;
    }
    if (newest->last.ns - row.last.ns > age.count()) {
      return last_item(row) + " and may be " + duration_text(age.count()) + " old: " + given_up;
    }
  }
  const std::int64_t apart = newest->last.ns - oldest->last.ns;
  const std::int64_t within = to_ns(match.config->within).count();
  if (monotonic ? dataflow_now_ns() - oldest->last.ns > std::int64_t{waited_ms} * 1'000'000
                : apart > within) {
    std::string text = last_item(*oldest);
    const df::MatchInputReport* alone = nullptr; // the other branch that lost the most items
    for (const df::MatchInputReport& row : rows) {
      const std::uint64_t lost = row.unmatched + row.full;
      if (&row != oldest && lost > (alone ? alone->unmatched + alone->full : 0U)) {
        alone = &row;
      }
    }
    if (alone) {
      const std::uint64_t lost = alone->unmatched + alone->full;
      text += "; " + std::to_string(lost) + (lost == 1U ? " item of " : " items of ") +
              name(*alone) + " found no partner since the build";
    }
    return text;
  }
  if (apart > within) {
    return "every branch gives items, but the last ones of " + name(*newest) + " and " +
           name(*oldest) + " are " + duration_text(apart) + " apart and " +
           (match.config->policy == CombinePolicy::None
                ? "match_within is " + std::to_string(match.config->within.count()) + " ms"
                : "not of one frame");
  }
  return "no branch has given a newer item";
}

const DataflowMatchConfig::Branch* DataflowMatchRun::ended_branch(const Match& match) const {
  for (const df::MatchInputReport& row : rows_of(*session, match)) {
    if (row.ended && !row.reused) {
      return &match.config->branches[row.input];
    }
  }
  return nullptr;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
