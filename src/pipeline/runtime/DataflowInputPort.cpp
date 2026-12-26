// One public Input of a Run on the Dataflow backend (DataflowInputPort.h): its Session, the
// bind-once state, and the one path every push of the input takes (publish).
//
// Copy or wrap. A push and a try_push of one tensor wrap its storage instead of copying it when
// that is safe (dataflow_wrap_layout, wrap_block): CPU storage (CpuOwned, CpuExternal) with an
// owning holder, laid out exactly as a slot of the input's port and exactly a slot long (every
// frame of a fixed-shape input, a frame at a bounded input's bound), aligned to the port's slot
// alignment (64 bytes or more), neither a lease pulled from a Dataflow Run nor a Run::alloc tensor
// (a wrap would pin a slot of a pool), with RunAdvancedOptions::copy_input off.
// Session::alloc then backs the slot with that storage (the runtime's Block), keeping the pushed
// Tensor's TensorBuffer alive (one count on its own control block: no allocation) until the last
// pulled tensor or queued message using it is gone; the pull returns that TensorBuffer. Anything
// else is copied into the slot on the pushing thread, inside push: then the caller's buffer is
// free when push returns. Either way the application must not change a pushed tensor's bytes
// while a Tensor shares its storage (GStreamer's push also retains the tensor and copies it later
// on Core's input thread); copy_input = true copies at the push.
//
// Device inputs: InputOptions::memory_policy Ev74 or Dms0 gives the input's port that memory kind,
// and its pool one DMA-BUF per slot from the runtime's Runner-backed source. A CPU tensor (and a
// cv::Mat, and anything a wrap is not safe for) is copied into the slot: Session::alloc opened the
// slot's write epoch, and the push ends it (the cache clean) before the message is visible. A
// TensorMemory::DSP or MLA tensor of the port's kind is wrapped instead
// (dataflow_device::wrap_tensor): its DMA-BUF backs the slot. Run::alloc lends the slot's own
// mapping, its epoch open until the push or the drop. A host input copies device tensors.
//
// An item is one tensor (a leaf: a TensorSpec port) or several (a record: a RecordSchema port with
// positional field names). The first item binds which, as it binds the shape.
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowInputPort.h"

#include "nodes/io/internal/InputMemoryTarget.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowTensorCodec.h"
#include "pipeline/runtime/RunAllocation.h"
#include "pipeline/runtime/RunCore.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>

namespace simaai::neat::runtime {

namespace {

namespace error_util = pipeline_internal::error_util;
using dataflow_codec::throw_input_shape;

// Where an input's Plan is compiled and its Session started, which decides what an error there
// tells the application to do (DataflowErrorSite): at Graph::build (a seed or a declared shape
// gives the spec), or at the input's first push, where the Run exists already.
struct BindSite {
  const char* where;
  pipeline_internal::DataflowErrorSite site;
};

// The Net of input `input` of `config` for `binding`, compiled: one Feed, and one link and one
// Fetch per Output the input feeds (a fan-out when there are several: one OutPort, one link per
// Output, each with that Output's depth and policy). On a model route (`loaded`: its model and
// kernels), the Feed's one link goes to the first stage's operator, each operator's output link
// to the next one, and the last one's to the one Fetch. The Feed's link and the Fetch's have the
// Output's depth (within the runtime's range: the build declines a deeper one), the first with
// the Run's try_push policy; the links between operators hold one message; every link behind the
// Feed's is Block (the Worker waits for room: nothing a stage produced is dropped). Throws
// NeatError on a compile error.
// A model of several inputs has a Feed per input instead (`joined`, dataflow_joined_inputs), each
// with a link of the Output's depth into its own input port of the first operator: the push
// publishes every frame once on every Feed, one frame at a time. Where the Run's policy evicts
// (KeepLatest, an Output that drops) each Feed's link is DropOldest (`pairs`), and a frame then
// reaches some of the first operator's ports and not others: each link evicts by itself, and
// each Feed's flow limit keeps a frame it has no credit for out of its port and replaces it with
// the next, by its own count (so the ports' seqs part). The operator pairs a frame's messages by
// their frame_id and drops what is left of a frame that did not reach every port
// (soc::KernelOp); the push gives every frame the input's own number there
// (DataflowInputPort::Bound::pairs), so that the pairing never depends on what the application
// proposes. Such a route keeps the one Feed where its frames change size (the stamp's user word
// is the frame's geometry there, and here it carries the proposed frame_id). Where the Run asks
// for a copy of what is pushed (RunOptions::advanced.copy_input) the input keeps the one Feed of
// the frame's tensors copied into one buffer: a copy per Feed would cost what the one copy costs.
// Under DropIncoming the Feeds' links block too: what that policy drops is a try_push's frame
// that finds no room, and the push asks every Feed for room before it publishes anything
// (device_push_joined), so the frame is refused whole there, where the one Feed's push is
// refused (Session::alloc's refusal, which push_verdict counts as the input's drop); a push
// waits for room, as it does on the one Feed.
struct DataflowNet {
  df::Plan plan;
  std::uint32_t feed = 0;             ///< the Feed's operator index (the first one's)
  std::vector<std::uint32_t> fetches; ///< the Fetches' operator indices, the input's output order
  std::vector<DataflowJoinedInput> joined; ///< a Feed per input: each one's port and item
  std::vector<std::uint32_t> feeds;        ///< and its operator index, in the same order
  bool pairs = false;                      ///< the Feeds' links drop (DataflowInputPort::Bound)
  std::vector<DataflowTimedOp> timed;      ///< the operators whose work is a node's
  DataflowDecodedFrame frame = {};         ///< in front of video senders: the encoder's layout
#if defined(SIMANEAT_DATAFLOW_CAMERA)
  std::vector<DataflowSenderOp> senders = {};
#endif
};

// `net` as a Plan. Throws NeatError on a compile error.
df::Plan compile_net(df::Net net, const BindSite& site) {
  df::PlanReport failure;
  df::CompileOptions options{
      .force_fine_clock = false, .retention_limit_bytes = 0, .failure_report = &failure};
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
  // Where a device port (InputOptions::memory_policy Ev74 or Dms0) takes its slots: the process's
  // Runner-backed source, which has no state and is never destroyed. A Plan of host ports never
  // reads it.
  options.blocks = &df::runner::block_source();
#endif
  df::Result<df::Plan> plan = std::move(net).compile(options);
  if (const df::Error* error = df::failure(plan)) {
    pipeline_internal::throw_dataflow_error(*error, site.where, failure.mismatch, site.site);
  }
  return std::get<df::Plan>(std::move(plan));
}

// The overflow of a link from a Feed; `drops`: what it leads to does; `refuses`: DropIncoming may.
df::Overflow link_overflow(const DataflowRunConfig& config, bool drops = false,
                           bool refuses = true) {
  return drops || config.link_policy == OverflowPolicy::KeepLatest ? df::Overflow::DropOldest
         : refuses && config.link_policy == OverflowPolicy::DropIncoming
             ? df::Overflow::DropIncoming
             : df::Overflow::Block;
}

#if defined(SIMANEAT_DATAFLOW_CAMERA)
// The colour that a ColorConvert gives its frames, in the stream's numbers (ISO/IEC 23091-2).
std::optional<df::media::VideoSender::Options::Colour>
colour_of(const std::optional<ImageColorOptions>& made) {
  if (made) {
    const bool full = made->range == ImageYuvRange::Full;
    switch (made->matrix) {
    case ImageColorMatrix::Bt601:
      return {{full, 6, 6, 6}};
    case ImageColorMatrix::Bt709:
      return {{full, 1, 1, 1}};
    }
  }
  return std::nullopt; // not signalled
}

// The Net of an Input that feeds video senders: one Feed of frames in the encoder's layout and
// a link to each sender with the Run's policy.
DataflowNet compile_sender_net(const DataflowRunConfig& config, const DataflowInputConfig& in,
                               const DataflowInputBinding& binding, std::uint32_t stream,
                               const std::shared_ptr<void>& loaded, const BindSite& site) {
  const df::Shape& pushed = std::get<df::TensorSpec>(binding.spec.payload).shape;
  const DataflowPulledTensor* const made = in.model ? &in.model->output : nullptr;
  const DataflowDecodedFrame frame = dataflow_encoder_frame(
      static_cast<std::uint32_t>(made ? made->shape[1] : pushed.dims[1].max),
      static_cast<std::uint32_t>(made ? made->shape[0] : pushed.dims[0].max));
  df::PortSpec spec =
      made ? binding.spec
           : df::PortSpec{
                 .payload = df::TensorSpec{df::DType::UInt8,
                                           df::Shape::of({static_cast<std::int64_t>(frame.bytes)}),
                                           df::Dense{}},
                 .memory = df::MemoryKind::Ev74,
                 .capacity_hint =
                     static_cast<std::uint32_t>(std::clamp(in.input.pool_max_buffers, 0, 4096)),
                 .geometry = 1};
  spec.media = true;
  df::Net net;
  const auto feed = net.add<df::Feed>("input", spec, df::Feed::Options{.stream = {stream}});
  DataflowHead frames{feed.out(),
                      spec,
                      {.depth = static_cast<std::uint32_t>(config.run.queue_depth) +
                                (made ? in.model->stages.front().queue : 0U),
                       .overflow = link_overflow(config),
                       .stale_after = {}}};
  std::vector<DataflowTimedOp> timed;
  if (made) {
    DataflowRoutePart part =
        add_dataflow_route(net, *in.model, in.nodes, loaded, frames, {}, site.where, site.site,
                           /*joined=*/false, /*media=*/true);
    frames = std::move(part.results);
    timed = std::move(part.timed);
  }
  std::vector<DataflowSenderOp> senders;
  for (const auto& sender : in.senders) {
    senders.push_back(add_dataflow_sender(
        net, *sender,
        {{}, frames.spec, frame.width, frame.height, frame.pitch, frame.y_offset, frame.uv_offset},
        colour_of(in.colour), site.where));
    timed.push_back({senders.back().op, sender->encoder_vertex, kDataflowSending});
    df::LinkPolicy link = frames.link;
    link.depth += sender->queues.depth(frame.bytes);
    if (const df::Status status =
            net.connect(frames.from, {.op = senders.back().op, .index = 0}, link)) {
      pipeline_internal::throw_dataflow_error(*status, site.where, {}, site.site);
    }
  }
  return {.plan = compile_net(std::move(net), site),
          .feed = feed.index,
          .timed = std::move(timed),
          .frame = frame,
          .senders = std::move(senders)};
}
#endif

DataflowNet compile_dataflow_net(const DataflowRunConfig& config, std::size_t input,
                                 const DataflowInputBinding& binding, std::uint32_t stream,
                                 const std::shared_ptr<void>& loaded, const BindSite& site) {
  const DataflowInputConfig& in = config.inputs[input];
#if defined(SIMANEAT_DATAFLOW_CAMERA)
  if (!in.senders.empty()) {
    return compile_sender_net(config, in, binding, stream, loaded, site);
  }
#endif
  df::Net net;
  std::vector<DataflowJoinedInput> joined;
  const bool evicts = in.outputs.size() == 1U && config.link_policy == OverflowPolicy::KeepLatest;
  if (in.model && in.outputs.size() == 1U && !config.run.advanced.copy_input &&
      !(evicts && (in.model->frames || in.geometries))) { // the word is the frame's geometry
    joined = dataflow_joined_inputs(*in.model, loaded, binding.spec.memory);
  }
  const df::Feed::Options feed_options{
      .stream = df::StreamId{stream}, .loans = in.feed_loans, .max_links = 0};
  const df::OperatorRef<df::Feed> feed =
      net.add<df::Feed>("input", joined.empty() ? binding.spec : joined.front().spec, feed_options);
  std::vector<std::uint32_t> feeds;
  for (std::size_t k = 0; k < joined.size(); ++k) {
    feeds.push_back(
        k == 0U
            ? feed.index
            : net.add<df::Feed>("input" + std::to_string(k), joined[k].spec, feed_options).index);
  }
  std::vector<std::uint32_t> fetches;
  std::vector<DataflowTimedOp> timed;
  for (std::size_t k = 0; k < in.outputs.size(); ++k) {
    const DataflowOutputConfig& output = config.outputs[in.outputs[k]];
    const df::Overflow overflow =
        link_overflow(config, output.terminal_drop && !in.model, joined.empty());
    if (in.model) {
      const std::vector<DataflowModelStage>& stages = in.model->stages;
      const DataflowRouteOutput result{"output", output.depth(stages.back().output_bytes),
                                       output.terminal_drop};
      const df::LinkPolicy link{.depth = config.feed_depth(output, stages.front().queue),
                                .overflow = overflow,
                                .stale_after = {}};
      DataflowRoutePart part =
          add_dataflow_route(net, *in.model, in.nodes, loaded, {feed.out(), binding.spec, link},
                             {&result, 1}, site.where, site.site, !joined.empty());
      for (std::size_t f = 1; f < feeds.size(); ++f) {
        if (const df::Status status = net.connect(
                df::OperatorRef<df::Feed>{feeds[f]}.out(),
                df::OperatorRef<df::Operator>{part.first}.in(static_cast<std::uint32_t>(f)),
                link)) {
          pipeline_internal::throw_dataflow_error(*status, site.where, {}, site.site);
        }
      }
      fetches.push_back(part.fetches.front());
      timed = std::move(part.timed);
      continue;
    }
    // Operator names are the Plan's own (Plan::fetch(name)); Core addresses its Fetches by index.
    const df::OperatorRef<df::Fetch> fetch =
        net.add<df::Fetch>(k == 0U ? std::string("output") : "output" + std::to_string(k),
                           binding.spec, df::Fetch::Options{.retained = 1});
    if (const df::Status status =
            net.connect(feed.out(), fetch.in(),
                        df::LinkPolicy{.depth = output.depth(df::slot_bytes(binding.spec)),
                                       .overflow = overflow,
                                       .stale_after = {}})) {
      pipeline_internal::throw_dataflow_error(*status, site.where, {}, site.site);
    }
    fetches.push_back(fetch.index);
  }
  const bool pairs = evicts && !joined.empty();
  return DataflowNet{compile_net(std::move(net), site),
                     feed.index,
                     std::move(fetches),
                     std::move(joined),
                     std::move(feeds),
                     pairs,
                     std::move(timed)};
}

} // namespace

namespace {
std::vector<df::FetchRef> fetch_refs(const std::vector<std::uint32_t>& fetch_ops) {
  std::vector<df::FetchRef> refs;
  refs.reserve(fetch_ops.size());
  for (const std::uint32_t op : fetch_ops) {
    refs.emplace_back(df::OperatorRef<df::Fetch>{op});
  }
  return refs;
}
} // namespace

DataflowInputPort::Bound::Bound(DataflowInputBinding b, df::Session s, std::uint32_t feed_op,
                                const std::vector<std::uint32_t>& fetch_ops)
    : binding(std::move(b)), own(std::move(s)), session(*own),
      feed(df::OperatorRef<df::Feed>{feed_op}), fetches(fetch_refs(fetch_ops)) {}

DataflowInputPort::Bound::Bound(DataflowInputBinding b, df::Session* borrowed,
                                std::uint32_t feed_op, const std::vector<std::uint32_t>& fetch_ops)
    : binding(std::move(b)), session(*borrowed), feed(df::OperatorRef<df::Feed>{feed_op}),
      fetches(fetch_refs(fetch_ops)) {}

DataflowInputPort::Bound::~Bound() = default;

DataflowInputPort::DataflowInputPort(const DataflowPortContext& run, std::size_t index)
    : run_(run), index_(index), config_(run.config.inputs[index]),
      stream_(run.streams.intern(config_.default_stream)) {
  for (const std::size_t o : config_.outputs) {
    lossy_block_ = lossy_block_ || (run_.config.outputs[o].terminal_drop && !config_.routed());
  }
  load_route();
}

void DataflowInputPort::load_route() {
  device_.store(pipeline_internal::is_device_input_memory(
                    pipeline_internal::legacy_input_memory_target(config_.input)) ||
                    (config_.model && !config_.model->inputs.empty()),
                std::memory_order_relaxed);
  if (!config_.models.empty()) { // loaded with their matches (add_dataflow_matches)
    routes_ = static_cast<std::uint32_t>(config_.models.size());
    first_route_link_ = static_cast<std::uint32_t>(config_.outputs.size());
    for (const DataflowInputConfig::Results& behind : config_.models) {
      feed_depths_.push_back(static_cast<std::uint32_t>(run_.config.run.queue_depth) +
                             behind.model->stages.front().queue);
    }
  } else if (config_.model) {
    // The route's model and kernels, loaded and checked at the build, where a file the MLA
    // refuses or a request the Kernels package refuses is the build's error.
    model_ = load_dataflow_model_route(*config_.model, run_.config.where.c_str());
    routes_ = 1;
    const std::uint32_t queue = config_.model->stages.front().queue;
    feed_depths_ = {
        config_.senders.empty()
            ? run_.config.feed_depth(run_.config.outputs[config_.outputs.front()], queue)
            : static_cast<std::uint32_t>(run_.config.run.queue_depth) + queue};
  }
  if (routes_ == 0U && config_.timed_match) { // by its first link into a match
    routes_ = 1;
    first_route_link_ = static_cast<std::uint32_t>(config_.outputs.size());
    feed_depths_ = {static_cast<std::uint32_t>(run_.config.run.queue_depth)};
  }
  if (routes_ != 0U) {
    publish_times_ = std::make_unique<DataflowPublishTimes[]>(routes_);
  }
}

// The Session is destroyed with the port, after RunCore::close ran stop (a Session's destructor
// after a stop that timed out only polls). Messages still held by pulled tensors, and slots still
// lent by alloc(), keep their pool alive on the runtime's retirement list.
DataflowInputPort::~DataflowInputPort() = default;

void DataflowInputPort::plan_first(DataflowInputConfig& config, std::span<const Tensor> item,
                                   const char* where) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (!unplanned()) {
    return; // another push's item was first
  }
  if (config.ordered) {
    pipeline_internal::validate_ordered_public_input(*config.ordered, item);
  }
  pipeline_internal::DataflowNotCarried why;
  if (!plan_dataflow_input_route(config, config.unplanned->route, config.unplanned->options, item,
                                 &why)) {
    pipeline_internal::throw_dataflow_not_carried(where, why);
  }
  load_route();
  bind_to(item, where, /*at_build=*/false);
  planned_.store(true, std::memory_order_release);
}

void DataflowInputPort::bind_to(std::span<const Tensor> seed, const char* where, bool at_build) {
  if (at_build && config_.unplanned) {
    return;
  }
  std::string why;
  if (config_.model && !config_.model->inputs.empty()) {
    // A model of several inputs: the port is the route's one buffer of the frame's tensors,
    // whatever the seed (the build's preflight pushes it, and its push says what is wrong with
    // it).
    seed = {};
  }
  std::optional<DataflowInputBinding> binding =
      config_.model && !config_.model->inputs.empty() ? std::nullopt
      : config_.copies_to_encoder()
          ? bind_dataflow_sender(config_.input, seed, &why, {where, error_codes::kInputShape})
          : bind_dataflow_seed(config_.model.get(), config_.input, seed, &why,
                               {where, error_codes::kInputShape});
  if (!binding && why.empty() && seed.empty() && config_.model) {
    // A model route binds at the build from what its first stage takes, so that the model, its
    // kernels and the pools are the build's (a refusal is the build's error, never a push's).
    binding = bind_dataflow_item(dataflow_model_input_contract(*config_.model, config_.input), {},
                                 &why, {where, error_codes::kInputShape});
  }
  if (!why.empty()) {
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kInputShape,
                "Input " + dataflow_names_text(config_.names) +
                    (seed.empty() ? " as declared"
                                  : (at_build ? " with this seed" : " with this first item")),
                why});
  }
  if (binding && config_.model && !seed.empty()) {
    // A seed the model's first stage does not take binds nothing here: the build's preflight
    // pushes it and its push says what is wrong with its tensor, as GStreamer's preflight does
    // (without the preflight the first push says it). A declaration the model does not take is
    // the build's error, below.
    DataflowInputBinding probe = *binding;
    if (!bind_dataflow_model_input(*config_.model, config_.input, probe).empty()) {
      return;
    }
  }
  if (binding) {
    std::lock_guard<std::mutex> lock(mu_);
    if (at_build || !(run_.stopped.load(std::memory_order_relaxed) || closed())) {
      bind_locked(std::move(*binding), where, at_build);
    }
  }
}

namespace {
// The binding of an item that is pushed into `input`.
std::optional<DataflowInputBinding> bind_pushed(const DataflowInputConfig& input,
                                                std::span<const Tensor> item, std::string* why,
                                                const char* where) {
  const DataflowBindSite site{where, error_codes::kInputCapacity};
  return input.copies_to_encoder() ? bind_dataflow_sender(input.input, item, why, site)
                                   : bind_dataflow_item(input.input, item, why, site);
}
} // namespace

// The first push into the input binds it: its tensors' spec, under the declaration.
// nullptr when the input closed or the Run stopped first.
DataflowInputPort::Bound* DataflowInputPort::bind_first(std::span<const Tensor> item,
                                                        const char* where) {
  std::lock_guard<std::mutex> lock(mu_);
  if (Bound* b = bound()) {
    return b;
  }
  if (run_.stopped.load(std::memory_order_relaxed) || closed_.load(std::memory_order_relaxed)) {
    return nullptr;
  }
  std::string why;
  std::optional<DataflowInputBinding> binding = bind_pushed(config_, item, &why, where);
  if (!binding) {
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kInputShape,
                "the first item pushed into Input " + dataflow_names_text(config_.names),
                why.empty() ? std::string("it binds no spec") : why});
  }
  return bind_locked(std::move(*binding), where, /*at_build=*/false);
}

void DataflowInputPort::refuse_other_spec(const char* where, const std::string& why) const {
  // GStreamer takes such a push and renegotiates its caps; this backend keeps the spec the input
  // was bound to.
  pipeline_internal::throw_dataflow_not_carried(
      where, {error_codes::kInputShape,
              "a push of another size or kind than Input " + dataflow_names_text(config_.names) +
                  " was bound to by its seed or first push",
              why});
}

namespace {
// The stream options a push of a bound leaf is checked against: the Run's, with each capacity
// the Run does not state (shape_limits max_width, max_height, max_depth) taken from the binding's
// bound (the seed's or the first push's size for an Input that declares none, InputOptions::max_*
// otherwise), read with GStreamer's axis rule (tensor_compat_dims_from_shape). A record keeps the
// Run's.
InputStreamOptions dataflow_bound_capacity(const InputStreamOptions& run,
                                           const DataflowInputBinding& binding) {
  InputStreamOptions out = run;
  const auto* spec = std::get_if<df::TensorSpec>(&binding.spec.payload);
  if (binding.is_record() || !spec) {
    return out;
  }
  TensorCompatDims dims;
  if (binding.planes != DataflowInputBinding::Planes::None) {
    dims.height = static_cast<int>(spec->shape.dims[0].max);
    dims.width = static_cast<int>(spec->shape.dims[1].max);
  } else {
    std::vector<std::int64_t> bound(spec->shape.rank);
    for (std::size_t i = 0; i < spec->shape.rank; ++i) {
      bound[i] = spec->shape.dims[i].max;
    }
    dims = tensor_compat_dims_from_shape(bound, binding.layout);
  }
  auto& limits = out.shape_limits;
  const auto fill = [](int& limit, int bound) {
    if (limit <= 0 && bound > 0) {
      limit = bound;
    }
  };
  fill(limits.max_width, dims.width);
  fill(limits.max_height, dims.height);
  fill(limits.max_depth, dims.depth);
  return out;
}
} // namespace

void DataflowInputPort::check_leaf(const DataflowInputBinding& binding,
                                   const InputStreamOptions& capacity, const Tensor& tensor,
                                   const char* where) const {
  const InputOptions& declared = config_.input;
  if (declared.shape.empty()) {
    // A frame wider, taller or deeper than the bound capacity: GStreamer's
    // misconfig.input_capacity and text (InputStreamUtil.cpp, validate_public_geometry).
    validate_public_input(tensor, declared, capacity, where);
  }
  if (const std::string why = dataflow_binding_mismatch(binding, tensor); !why.empty()) {
    if (declared.shape.empty() && !config_.seed_is_capacity) {
      refuse_other_spec(where, why);
    }
    throw_input_shape(std::string(where) + ": " + why);
  }
}

void DataflowInputPort::check_unbound(std::span<const Tensor> item,
                                      std::optional<DataflowInputBinding>& first,
                                      const char* where) const {
  if (!first) {
    // Where it binds nothing, its own push says so, before anything is queued.
    std::string why;
    first = bind_pushed(config_, item, &why, where);
  } else if (item.size() > 1U || first->is_record()) {
    if (const std::string why = dataflow_record_mismatch(*first, item); !why.empty()) {
      throw_input_shape(std::string(where) + ": " + why);
    }
  } else {
    check_leaf(*first,
               config_.seed_is_capacity ? dataflow_bound_capacity(run_.stream_options, *first)
                                        : run_.stream_options,
               item.front(), where);
  }
}

DataflowInputPort::Bound* DataflowInputPort::bind_locked(DataflowInputBinding binding,
                                                         const char* where, bool at_build) {
  const BindSite site{where, at_build ? pipeline_internal::DataflowErrorSite::Build
                                      : pipeline_internal::DataflowErrorSite::FirstPush};
  if (config_.model) {
    // The input is the first stage's input, whatever the declaration allows beyond it.
    if (const std::string why = bind_dataflow_model_input(*config_.model, config_.input, binding);
        !why.empty()) {
      throw_input_shape(std::string(where) + ": " + why + " (Dataflow backend)");
    }
  }
  if (match_run_) { // a Combine's: bound to the place of the Session its first whole frame makes
    auto waiting = std::make_unique<Bound>(std::move(binding), &match_run_->own, 0U,
                                           std::vector<std::uint32_t>{});
    set_push_rules(*waiting);
    return publish_bound(std::move(waiting));
  }
  DataflowNet net = compile_dataflow_net(run_.config, index_, binding, stream_, model_, site);
  df::PlanReport plan = net.plan.report();
  df::Result<df::Session> session = std::move(net.plan).instantiate(df::SessionOptions{});
  if (const df::Error* error = df::failure(session)) {
    pipeline_internal::throw_dataflow_error(
        *error, site.where, pipeline_internal::dataflow_queue_note(*error, run_.config.queues),
        site.site);
  }
  auto b = std::make_unique<Bound>(std::move(binding), std::get<df::Session>(std::move(session)),
                                   net.feed, net.fetches);
  b->plan = std::move(plan);
  b->timed = std::move(net.timed);
  set_push_rules(*b);
#if defined(SIMANEAT_DATAFLOW_CAMERA)
  b->senders = std::move(net.senders);
  if (config_.copies_to_encoder()) { // never wrapped: the slot is in the encoder's layout
    b->sender_frame = net.frame;
    b->frame = &b->sender_frame;
    b->wraps = false;
  }
#endif
  for (std::size_t k = 0; k < net.joined.size(); ++k) {
    const df::PortSpec& spec = net.joined[k].spec;
    b->joined.push_back({df::FeedRef{df::OperatorRef<df::Feed>{net.feeds[k]}},
                         spec,
                         net.joined[k].item,
                         df::slot_bytes(spec),
                         df::slot_alignment(spec) - 1U,
                         df::Extent::at_bound(std::get<df::TensorSpec>(spec.payload).shape),
                         {}});
  }
  b->frame_loans.resize(b->joined.size());
  b->pairs = net.pairs;
  b->binding.frame_id_in_user = net.pairs;
  frames_paired_.store(net.pairs, std::memory_order_relaxed);
  for (Bound::JoinedFeed& joined : b->joined) {
    if (b->mapped_wraps) {
      joined.mapped_wraps = dataflow_device::make_mapped_wraps();
    }
  }
  if (const df::Status status = b->session.start()) {
    pipeline_internal::throw_dataflow_error(*status, site.where, {}, site.site);
  }
  return publish_bound(std::move(b));
}

void DataflowInputPort::set_push_rules(Bound& b) const {
  // GStreamer's capacity is the bound size only where its ingress carries the seed's size
  // (DataflowInputConfig::seed_is_capacity); elsewhere only what the Input declares bounds a push.
  b.capacity = config_.seed_is_capacity ? dataflow_bound_capacity(run_.stream_options, b.binding)
                                        : run_.stream_options;
  if (!b.binding.is_record()) {
    b.slot_bytes = df::slot_bytes(b.binding.spec);
    b.wrap_mask = df::slot_alignment(b.binding.spec) - 1U;
    b.wraps = !run_.config.run.advanced.copy_input;
  }
  // What a stage publishes is device memory, also behind an input in system memory.
  b.device = b.binding.spec.memory != df::MemoryKind::Host || b.binding.pulled;
  // In front of a kernel on the EV74 a wrap is a tensor of the port's own kind (linux,cma)
  // by its descriptor alone; a tensor of the other device heap is copied into a slot.
  const bool ev74_first = (config_.model && config_.model->ev74_input) || config_.matched_on_ev74;
  b.any_device_memory = (config_.model || config_.matched_on_a65) && !ev74_first;
  // An A65 kernel reads a wrap through the CPU's address; in front of an image preproc whose
  // frames change size the port is bounded, and the runtime takes a wrap into a bounded port only
  // with that address. Every push of such a route takes wrap_frame, of the other wrap_tensor.
  if (config_.matched_on_a65 ||
      (config_.model && ((config_.model->kernel_input && !config_.model->ev74_input) ||
                         (config_.model->frames && !config_.model->planar_input)))) {
    b.mapped_wraps = dataflow_device::make_mapped_wraps();
  }
}

DataflowInputPort::Bound* DataflowInputPort::publish_bound(std::unique_ptr<Bound> bound) {
  bound_storage_ = std::move(bound);
  bound_.store(bound_storage_.get(), std::memory_order_release);
  cv_.notify_all();
  return bound_storage_.get();
}

const DataflowInputPort::Bound&
DataflowInputPort::bind_shared(DataflowMatchRun& run, DataflowInputBinding binding,
                               std::uint32_t feed_op, const std::vector<std::uint32_t>& fetch_ops) {
  if (Bound* const waiting = bound()) { // a Combine's
    waiting->feed = df::FeedRef{df::OperatorRef<df::Feed>{feed_op}};
    return *waiting;
  }
  auto b = std::make_unique<Bound>(std::move(binding), run.session, feed_op, fetch_ops);
  set_push_rules(*b);
  std::lock_guard<std::mutex> lock(mu_);
  borrowed_ = true;
  match_run_ = &run;
  return *publish_bound(std::move(b));
}

void DataflowInputPort::bind_borrowed(df::Session& session, std::uint32_t feed_op,
                                      const DataflowDecodedFrame& frame) {
  std::string why;
  std::optional<DataflowInputBinding> binding = bind_dataflow_input(
      config_.input, nullptr, &why, {run_.config.where.c_str(), error_codes::kInputShape});
  if (!binding) {
    // The build checked the declaration (DataflowGraphCompiler.cpp, plan_cameras).
    pipeline_internal::throw_dataflow_not_carried(
        run_.config.where,
        {error_codes::kInputShape, "Input " + dataflow_names_text(config_.names) + " as declared",
         why.empty() ? std::string("it binds no spec") : why});
  }
  auto b =
      std::make_unique<Bound>(std::move(*binding), &session, feed_op, std::vector<std::uint32_t>{});
  b->capacity = run_.stream_options;
  b->frame = &frame; // copied, never wrapped: the slot is in the decoders' layout
  std::lock_guard<std::mutex> lock(mu_);
  borrowed_ = true;
  merged_ = true;
  publish_bound(std::move(b));
}

void DataflowInputPort::write_media_time(const Bound& b, const Stamp& proposal,
                                         df::WriteLoan& loan) {
  constexpr std::int64_t kNs = 100'000; // nine ticks
  const std::int64_t ns = proposal.source_time.valid() && proposal.source_time.ns >= 0
                              ? proposal.source_time.ns
                              : dataflow_now_ns() - b.bound_ns;
  const std::int64_t tick = ns / kNs * 9 + ns % kNs * 9 / kNs;
  const std::lock_guard<std::mutex> lock(time_mu_);
  sent_tick_ = tick >= stated_tick_ && tick <= sent_tick_ ? sent_tick_ + 1 : tick;
  stated_tick_ = tick;
  loan.media()->pts = sent_tick_ / 9 * kNs + (sent_tick_ % 9 * kNs + 8) / 9;
}

df::Extent DataflowInputPort::copy_into_frame(const DataflowDecodedFrame& frame,
                                              const DataflowInputBinding& binding,
                                              const Tensor& tensor, df::WriteLoan& loan,
                                              const char* where) {
  std::uint8_t* const dst = reinterpret_cast<std::uint8_t*>(loan.bytes().data());
  const auto copy_rows = [&](std::size_t plane, const std::uint8_t* src, std::int64_t src_stride,
                             std::int64_t rows, std::int64_t row_bytes) {
    std::uint8_t* const out = dst + (plane == 0U ? frame.y_offset : frame.uv_offset);
    for (std::int64_t r = 0; r < rows; ++r) {
      std::memcpy(out + r * frame.pitch, src + r * src_stride, static_cast<std::size_t>(row_bytes));
    }
  };
  std::int64_t h = 0;
  std::int64_t w = 0;
  if (!dataflow_codec::copy_cpu_planes(binding, tensor, copy_rows, h, w)) {
    auto mapped = tensor.map_nv12_read();
    if (!mapped) {
      dataflow_codec::throw_input_shape(std::string(where) +
                                        ": the NV12 tensor could not be mapped");
    }
    const Nv12View& v = mapped->view;
    copy_rows(0, v.y, v.y_stride, v.height, v.width);
    copy_rows(1, v.uv, v.uv_stride, v.height / 2, v.width);
  }
  // What a decoder's frame carries: the identity geometry of the visible frame, and a media row
  // (nothing known of a pushed frame's stream time).
  const df::Geometry g =
      df::identity(static_cast<std::int32_t>(frame.width), static_cast<std::int32_t>(frame.height));
  loan.geometry().write({.rows = {&g, 1}});
  if (df::MediaRow* const row = loan.media()) {
    *row = df::MediaRow{};
  }
  df::Extent extent;
  extent.rank = 1;
  extent.dims[0] = static_cast<std::int64_t>(frame.bytes);
  return extent;
}

DataflowInputPort::Bound* DataflowInputPort::wait_bound_slow(df::Deadline deadline) {
  std::unique_lock<std::mutex> lock(mu_);
  const auto ready = [&] {
    return bound() != nullptr || run_.stopped.load(std::memory_order_relaxed) ||
           closed_.load(std::memory_order_relaxed);
  };
  if (deadline == df::kNoDeadline) {
    cv_.wait(lock, ready);
  } else {
    cv_.wait_until(lock, deadline, ready);
  }
  return bound();
}

bool DataflowInputPort::numbers_apart(const DataflowPushItem& item) const noexcept {
  return item.pushed_seq >= 0 && item.sample &&
         ((item.sample->input_seq >= 0 && item.sample->input_seq != item.pushed_seq) ||
          static_cast<std::uint64_t>(item.pushed_seq) >= kPushedNumber - 1U ||
          (config_.model && (config_.model->frames || config_.geometries ||
                             run_.config.link_policy == OverflowPolicy::KeepLatest)));
}

void DataflowInputPort::mark_closed() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    closed_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
}

void DataflowInputPort::close_feed() {
  if (match_run_ && match_run_->combine) {
    return; // DataflowCombine::close
  }
  if (Bound* b = bound()) {
    // Never waits behind a parked push: that push returns FR3 (Session::close_input). Queued
    // messages stay.
    if (b->joined.empty()) {
      (void)b->session.close_input(b->feed, df::kNoDeadline);
      return;
    }
    // Every Feed, without the frame mutex: a push parked on one of them holds it, and returns
    // FR3 from that Feed. What a frame cut short by the close left on the other Feeds has no
    // partner and is dropped when the first operator ends; the whole frames queued before it run.
    for (const Bound::JoinedFeed& joined : b->joined) {
      (void)b->session.close_input(joined.feed, df::kNoDeadline);
    }
  }
}

void DataflowInputPort::wake() {
  // The Run's flag is set outside mu_: taking it once orders this notify after any waiter that
  // read the flag unset.
  { std::lock_guard<std::mutex> lock(mu_); }
  cv_.notify_all();
}

df::Session* DataflowInputPort::own_session() const noexcept {
  Bound* b = bound();
  return b && !borrowed_ ? &b->session : nullptr;
}

std::optional<std::uint64_t>
DataflowInputPort::paired_frames_dropped(const df::SessionReport& report) const {
  const Bound* const b = bound();
  if (!b || !b->pairs || report.feeds.empty() || report.links.empty()) {
    return std::nullopt;
  }
  // The Feeds' links are those that leave a Feed; they all enter the first operator.
  const auto from_feed = [&report](const df::LinkReport& link) {
    for (const df::FeedReport& feed : report.feeds) {
      if (feed.op == link.from_op) {
        return true;
      }
    }
    return false;
  };
  std::uint64_t in_front = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t behind = 0;
  std::optional<std::uint32_t> first;
  for (const df::LinkReport& link : report.links) {
    if (from_feed(link)) {
      in_front = std::min(in_front, link.pending);
      first = link.to_op;
    } else {
      for (const std::uint64_t dropped : link.stats.dropped_by) {
        behind += dropped;
      }
    }
  }
  std::uint64_t made = 0;
  for (const df::OperatorReport& op : report.operators) {
    if (first && op.op == *first) {
      made = op.published;
    }
  }
  const std::uint64_t entered = b->frames_entered.load(std::memory_order_relaxed);
  const std::uint64_t kept = made + (first ? in_front : 0U);
  return (entered > kept ? entered - kept : 0U) + behind;
}

std::optional<df::SessionReport> DataflowInputPort::report() const {
  const Bound* const b = bound();
  if (!b || merged_ || (match_run_ && match_run_->combine && !match_run_->combine->started())) {
    return std::nullopt;
  }
  df::SessionReport report = b->session.report();
  if (match_run_) {
    // Its own share of the match's Session: its Feed, its pool, its links and what those dropped.
    const std::uint32_t feed = b->feed.op;
    std::erase_if(report.feeds, [feed](const df::FeedReport& row) { return row.op != feed; });
    std::erase_if(report.pools, [feed](const df::PoolReport& row) { return row.op != feed; });
    std::erase_if(report.links, [feed](const df::LinkReport& row) { return row.from_op != feed; });
    report.dropped_frames = 0;
    bool blocks = false;
    for (const df::LinkReport& link : report.links) {
      blocks = blocks || link.policy.overflow == df::Overflow::Block;
      report.dropped_frames += messages_dropped(link);
    }
    if (!blocks && !report.feeds.empty()) {
      report.dropped_frames += report.feeds.front().flow.refused;
    }
  } else if (config_.routed() && !config_.outputs.empty() &&
             run_.config.outputs[config_.outputs.front()].terminal_drop) {
    // What that Output drops of the results is its own (DataflowRun::outputs_dropped).
    const std::uint32_t fetch = b->fetches.front().op;
    std::erase_if(report.links, [&report, fetch](const df::LinkReport& row) {
      report.dropped_frames -= row.to_op == fetch ? messages_dropped(row) : 0U;
      return row.to_op == fetch;
    });
  }
  return report;
}

bool DataflowInputPort::drops_frames_at_slot() const noexcept {
  const Bound* const b = bound();
  return b && !b->joined.empty() && run_.config.link_policy == OverflowPolicy::DropIncoming;
}

std::string DataflowInputPort::report_text() const {
  std::string text;
  if (Bound* b = bound(); b && !borrowed_) {
    b->session.report().to_text(text, &b->plan);
  }
  return text;
}

void DataflowInputPort::enforce_transferable(const Sample& sample, const char* where) {
  if (pipeline_internal::env_bool("SIMA_ALLOW_CROSS_RUN_GSTSAMPLE_PUSH", false) ||
      !pipeline_internal::sample_has_device_gstsample_producer_lifetime(sample, false)) {
    return;
  }
  std::string reason;
  if (!pipeline_internal::sample_has_transferable_zero_copy_loan(sample, &reason)) {
    throw std::runtime_error(pipeline_internal::cross_run_zero_copy_sample_error(where) +
                             (reason.empty() ? std::string{} : " Reason: " + reason + "."));
  }
}

Tensor DataflowInputPort::alloc(const std::string& at) {
  if (match_run_ && match_run_->combine) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        at + ": the input is one of a Combine, where an item waits for the others in the memory it "
             "was pushed in, and it lends no slot",
        {}, "push a Tensor of your own: it is not copied");
  }
  const std::vector<std::int64_t> shape = declared_alloc_shape(config_.input, at);
  const auto closed_error = [&at] {
    return std::runtime_error(error_util::decorate_error(
        error_codes::kRuntimePull, at + ": the input is closed or the Run is stopped"));
  };
  Bound* b = bound();
  if (!b || run_.stopped.load(std::memory_order_acquire) || closed()) {
    // A declared shape binds at build, so no binding means a closed input or a stopped Run.
    throw closed_error();
  }
  if (b->frame) {
    // Of a camera merge or of video senders: the slot is in the decoder's or the encoder's layout.
    pipeline_internal::throw_dataflow_not_carried(
        at, {error_codes::kInputShape, "Input " + dataflow_names_text(config_.names),
             "it joins a merge of cameras or feeds a VideoSender, whose frames are written in the "
             "hardware's layout, and it lends no slot for a frame"});
  }
  if (!b->joined.empty()) {
    // A Feed per tensor of the frame: there is no one slot a frame is written into.
    throw std::runtime_error(error_util::decorate_error(
        error_codes::kInputShape,
        at + ": the input takes a frame of " + std::to_string(b->joined.size()) +
            " tensors, each pushed from its own memory; it lends no slot for a frame"));
  }
  df::Result<df::WriteLoan> allocated = b->session.alloc(b->feed, df::Acquire::Block);
  if (const df::Error* error = df::failure(allocated)) {
    if (error->code == df::ErrorCode::Closed) {
      throw closed_error();
    }
    pipeline_internal::throw_dataflow_error(*error, at);
  }
  auto loan = std::make_shared<SlotLoan>();
  loan->loan = std::get<df::WriteLoan>(std::move(allocated));
  const std::span<std::byte> bytes = loan->loan.bytes();
  auto allocation = std::make_shared<RunAllocation>();
  allocation->run = run_.core.weak_from_this();
  allocation->data = bytes.data();
  allocation->size = bytes.size();
  allocation->backing = std::move(loan);
  return make_allocated_tensor(allocation, b->binding.dtype, shape);
}

// A try_push that would wrap pays the wrap decision (the storage's type query, the holder's copy
// and release) before alloc can refuse it. So once FR14 has refused one (every link full:
// Bound::full_at), and while no pull has returned since, the links are still full, and the next
// try_push asks alloc first, without a wrap: its refusal (returned) costs what a copying
// try_push's refusal costs.
// If alloc finds room after all (a pull is between its take and its count), the slot goes back at
// once, before the push takes its own. Out of line: the blocking push never comes here.
[[gnu::noinline]] df::Status DataflowInputPort::still_full(Bound& b) {
  const df::Result<df::WriteLoan> room = b.session.alloc(b.feed, df::Acquire::Fail);
  if (const df::Error* error = df::failure(room)) {
    return *error;
  }
  b.full_at.store(Bound::kNoRefusal, std::memory_order_relaxed);
  return std::nullopt;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
