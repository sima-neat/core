#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// One public Input of a Run on the Dataflow backend: its Session, with one Feed and one
// link and one Fetch per Output the input feeds, bound once by the input's declaration, the seed
// or its first push, with its own mutex and condition variable (a bind, a close or a stop of one
// input wakes that input's waiting pulls only). Every push of the input goes through one funnel:
// take a slot, fill it (a copy, a wrap of the tensor's own storage, or the slot Run::alloc lent),
// publish it. The Run (DataflowRun.cpp) routes endpoint names to ports and maps what a port
// answers to Core's return value and counters.

#include "pipeline/Run.h"
#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SampleProjection.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowInputBinding.h"
#include "pipeline/runtime/DataflowRun.h"
#include "pipeline/runtime/DataflowSender.h"
#include "pipeline/runtime/DataflowTensorCodec.h"
#include "pipeline/runtime/RunAllocation.h"
#include "pipeline/runtime/RunCore.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

namespace df = pipeline_internal::df;

struct DataflowMatchRun; // DataflowMatchRun.h

// The times of a push that reached the publish, for the Run's input statistics
// (InputStreamStats): its slot (Session::alloc, waiting for a free one included), its bytes (the
// copy into the slot; nothing for a wrap), and the publish itself (Session::push or push_waiting,
// waiting for room on the links included). Nanoseconds.
struct DataflowPushTiming {
  std::int64_t alloc_ns = 0;
  std::int64_t copy_ns = 0;
  std::int64_t publish_ns = 0;
};

// What the Session answered a push: where it ended, and the runtime's own answer.
struct DataflowPushOutcome {
  enum class Stage : std::uint8_t {
    Unbound, ///< no binding, and the input is closed or the Run stopped: nothing was asked
    Alloc,   ///< Session::alloc refused the slot (`answer` holds the error)
    Publish, ///< Session::push or push_waiting answered (`answer`)
    Waits,   ///< taken: the item waits for the rest of its frame (a Combine's Input); or only
             ///< checked (DataflowPushItem::check)
  };
  Stage stage = Stage::Unbound;
  df::Result<df::PublishResult> answer;
  DataflowPushTiming timing; ///< Stage::Publish only
  /// A frame published on several Feeds (Bound::joined; `answer` is the first Feed's): some
  /// Feed answered DroppedOldest for it (its link evicted its oldest message, or its flow limit
  /// replaced the frame that waited), which drops that message's frame whole (the first operator
  /// drops what the other Feeds still hold of it). Counted as the one Feed's DroppedOldest is.
  bool evicted = false;
};

// A model route's publish instants, for the latency of its outputs (RunStats, MeasureReport): the
// steady_clock instant at which each item entering the route was published, kept by the item's
// ordinal among the items the route takes. That ordinal is the seq the route's last operator
// stamps on the item's output: each operator publishes one output per item, in order, and every
// link behind the Feed's waits for room instead of dropping. An item the Feed's link refuses
// (DropIncoming, or a try_push refused before its slot) takes no ordinal; one it evicts
// (DropOldest, KeepLatest's try_push) gives its ordinal back to the items behind it. An input
// with a Feed per tensor behind links that drop keeps the instants by its own frame counter
// instead (`keep`; DataflowInputPort::publish_key): there a frame is dropped where the push does
// not see it (the first operator drops what is left of a frame one Feed dropped), so no ordinal
// of the push's can follow the outputs. A frame whose output is pulled more than kSize pushed
// frames later has lost its instant, and its latency is not recorded.
// The pushing thread writes an item's instant before the publish (`claim`), so that the pull of
// its output always finds one, and the instant the publish returned after it (`settle`), which is
// the one the pull reads unless the route outran the pushing thread. With several threads pushing
// into one input at once an output may read its neighbour's instant, or none.
class DataflowPublishTimes {
public:
  // More items than a route holds between their publish and the pull of their outputs.
  static constexpr std::uint64_t kSize = 1024;

  // Before the publish: `ns` kept for the next ordinal.
  void claim(std::int64_t ns) noexcept {
    put(entered_.load(std::memory_order_relaxed) + 1U, ns);
  }
  // After the publish of the item `claim` was asked for, at `ns`: whether the item entered the
  // route, and whether its link evicted the oldest of the `depth` items it held.
  void settle(std::int64_t ns, bool entered, bool evicted, std::uint32_t depth) noexcept {
    if (!entered) {
      return; // the next claim takes the ordinal again
    }
    const std::uint64_t taken = entered_.fetch_add(1, std::memory_order_relaxed) + 1U;
    put(taken, ns);
    if (evicted && taken > depth) {
      // The evicted item never reaches the route: each item queued behind it takes the ordinal
      // before its own.
      for (std::uint64_t k = taken - depth; k < taken; ++k) {
        put(k, at_slot(k + 1U).ns.load(std::memory_order_relaxed));
      }
      entered_.fetch_sub(1, std::memory_order_relaxed);
    }
  }
  // An input that numbers its frames itself (Bound::pairs): `ns` kept for the frame `key`, in the
  // place of claim and settle, whose ordinals count what the one Feed's link took and evicted.
  void keep(std::uint64_t key, std::int64_t ns) noexcept {
    put(key, ns);
  }
  // The publish instant of the item whose output the route's last operator stamped `seq`, or of
  // the frame `seq` that `keep` was given.
  std::optional<std::int64_t> at(std::uint64_t seq) const noexcept {
    const Entry& entry = at_slot(seq);
    if (seq == 0U || entry.ordinal.load(std::memory_order_relaxed) != seq) {
      return std::nullopt;
    }
    return entry.ns.load(std::memory_order_relaxed);
  }

private:
  struct Entry {
    std::atomic<std::uint64_t> ordinal{0};
    std::atomic<std::int64_t> ns{0};
  };
  Entry& at_slot(std::uint64_t ordinal) noexcept {
    return ring_[ordinal & (kSize - 1U)];
  }
  const Entry& at_slot(std::uint64_t ordinal) const noexcept {
    return ring_[ordinal & (kSize - 1U)];
  }
  void put(std::uint64_t ordinal, std::int64_t ns) noexcept {
    Entry& entry = at_slot(ordinal);
    entry.ns.store(ns, std::memory_order_relaxed);
    entry.ordinal.store(ordinal, std::memory_order_relaxed);
  }
  std::array<Entry, kSize> ring_{};
  std::atomic<std::uint64_t> entered_{0};
};

// steady_clock's instant, as the nanoseconds DataflowPublishTimes keeps.
inline std::int64_t dataflow_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// One item of a public push, as the Run hands it to its input: what DataflowInputPort::push,
// dataflow_device::push and dataflow_device::push_frame take.
struct DataflowPushItem {
  std::span<const Tensor> tensors; ///< one tensor (a leaf) or several (a record's fields)
  /// The first tensor's stamp, or a Sample's: proposes the message's stream, frame_id,
  /// source_time and flags.
  const Stamp& proposal;
  const char* where; ///< the call, for messages
  bool block;        ///< push: waits for room and never drops; false: try_push
  /// The blocking TensorList push: a Tensor from this Run's alloc() alone in the item is
  /// published as its slot. Every other verb copies it like any CPU tensor, as GStreamer does.
  bool commit_allocation = false;
  /// False: copied even when it could be wrapped (a cv::Mat over memory it does not own; on a
  /// device input a cv::Mat, which GStreamer's ingress copies unasked).
  bool may_wrap = true;
  /// The item's own number (a Sample's orig_input_seq, else its input_seq), -1 for none. The
  /// message carries it, or else in a Run of several inputs the Run's push count, in its stamp's
  /// user word.
  std::int64_t pushed_seq = -1;
  /// Of an item with more to say than a message has room for: the key of that
  /// (DataflowAttributes::keep); 0 for none.
  std::int64_t key = 0;
  /// Of a frame in front of a decode that takes the frames' own image geometry: that one, whose
  /// word the message carries in the place of the number (DataflowDecodeGeometry.h).
  std::shared_ptr<const DataflowDecodeGeometry> geometry = nullptr;
  /// A Sample push's: a Combine reads its kind and its facts, which wait with it.
  const Sample* sample = nullptr;
  /// The Run holds the tensors' storages until the item's output was pulled (one_call), so a
  /// wrap of Core's own device memory need not.
  bool lent = false;
  /// Set: the push only checks the item. What the input does not take throws as ever; for the rest
  /// the push ends as Stage::Waits, and nothing is queued, counted, numbered or bound. The items of
  /// one call are checked first, all of them. Of an input that no item has bound yet this holds the
  /// first one's binding, which the others are checked against. (An input whose Nodes are planned
  /// by its first item is planned by it here.)
  std::optional<DataflowInputBinding>* check = nullptr;
};

// The messages a link dropped, as SessionReport::dropped_frames sums them over the links.
inline std::uint64_t messages_dropped(const df::LinkReport& link) noexcept {
  return link.stats.dropped_oldest() + link.stats.dropped_incoming() + link.stats.dropped_stale() +
         link.stats.failed();
}

// What the ports of one Run share; it outlives them and does not change while they run.
struct DataflowPortContext {
  RunCore& core;
  const DataflowRunConfig& config;
  const InputStreamOptions& stream_options;
  pipeline_internal::StreamNames& streams;
  const std::atomic<bool>& stopped;    ///< Run::stop began
  std::atomic<std::uint64_t>* run_seq; ///< a Run of several inputs: its push counter; else null
};

class DataflowInputPort {
public:
  struct Bound;
  DataflowInputPort(const DataflowPortContext& run, std::size_t index);
  ~DataflowInputPort();
  DataflowInputPort(const DataflowInputPort&) = delete;
  DataflowInputPort& operator=(const DataflowInputPort&) = delete;

  const DataflowInputConfig& config() const noexcept {
    return config_;
  }
  /// A blocking push publishes with the policy push, which waits only on Block links, instead of
  /// the waiting push: some Output it feeds has OutputOptions::drop (DataflowGraphCompiler.cpp,
  /// derive_config, rules out the mixes the runtime cannot serve).
  bool lossy_block() const noexcept {
    return lossy_block_;
  }
  bool fan_out() const noexcept {
    return config_.outputs.size() + config_.match_links +
               (config_.copies_to_encoder() ? config_.senders.size() : 0U) >
           1U;
  }
  /// The input's dropped frames are read from the Session's report and not counted from its
  /// pushes' answers: an input under KeepLatest. Its Feeds drop frames that no push's answer
  /// names: at the flow limit's admission the frame whose slot an alloc takes and the one a
  /// waiting frame evicts when a pull publishes it, and with a Feed per tensor what the first
  /// operator's pairing drops (paired_frames_dropped). Not where an Output drops.
  bool counts_frames_dropped() const noexcept {
    // A merge's drops are its component's (DataflowRun::input_stats reads them there).
    return merged_ || (!lossy_block_ && (frames_paired_.load(std::memory_order_relaxed) ||
                                         run_.config.link_policy == OverflowPolicy::KeepLatest));
  }
  /// A device input: InputOptions::memory_policy resolved to Ev74 or Dms0, so its port's
  /// slots are DMA-BUFs. Its pushes and pulls run in DataflowDeviceMemory.cpp, as do those of an
  /// input whose several tensors lie in one slot, in any memory.
  bool device() const noexcept {
    return device_.load(std::memory_order_relaxed);
  }
  /// The Run the input belongs to.
  const RunCore& core() const noexcept {
    return run_.core;
  }
  /// A model route's publish instants (of the `model`-th Model behind an Input that has several
  /// branches); null for an Input that feeds its Outputs directly, whose pulled message carries its
  /// own (the Feed's publish_time, which a Fetch reading it makes a steady_clock instant).
  const DataflowPublishTimes* publish_times(std::size_t model = 0) const noexcept {
    return publish_times_ ? &publish_times_[model] : nullptr;
  }
  // What DataflowPublishTimes::at takes for a pulled message of this input: the seq the route's
  // last operator stamped, or the input's own frame counter where its frames carry it (the
  // message's frame_id, Bound::pairs).
  std::uint64_t publish_key(const df::Stamp& stamp) const noexcept {
    return frames_paired_.load(std::memory_order_relaxed)
               ? static_cast<std::uint64_t>(stamp.frame_id)
               : stamp.seq;
  }

  // A pushed Input of a camera merge: binds, at the build, to the camera component's
  // running Session `session` and its Feed `feed_op` (DataflowCameraRun::pushed_feeds), whose port
  // is the merge's frame spec, `frame` its layout; the binding is the Input's declaration (NV12 of
  // the frame's size). The port then has no Session and no Fetch of its own: its pushes go
  // through the funnel into that Feed, close_feed closes that Feed alone (which ends that input of
  // the merge only), and stop and report are the component's (stop and report answer nothing
  // here). `session` and `frame` must outlive the port: the Run destroys its ports before its
  // cameras (DataflowRun.cpp). A push after Run::stop reaches the stopped Session, which answers
  // as a stopped Run's own Session does. Throws NeatError when the declaration binds nothing.
  void bind_borrowed(pipeline_internal::df::Session& session, std::uint32_t feed_op,
                     const DataflowDecodedFrame& frame);
  // An Input of a match (DataflowMatchRun.h): binds, at the build, to the match's Session, its Feed
  // `feed_op` there and the Fetches of the Outputs it feeds itself. Everything else is an Input's
  // of its own Session; `run` stops it, and must outlive the port. The bound input, for the pulls.
  const Bound& bind_shared(DataflowMatchRun& run, DataflowInputBinding binding,
                           std::uint32_t feed_op, const std::vector<std::uint32_t>& fetch_ops);
  // An Input of a Combine (DataflowMatchRun::combine), its branch `branch` there: its pushes go
  // through push_combined, and its first item, or its declaration, binds it before there is a
  // Session (bind_shared then adds its Feed).
  void join(DataflowMatchRun& run, std::size_t branch) noexcept {
    borrowed_ = true;
    match_run_ = &run;
    branch_ = branch;
  }
  // The checks and the binding of push, then the Combine. Stage::Waits: it keeps the item.
  DataflowPushOutcome push_combined(const DataflowPushItem& item);
  /// Null until it is bound.
  Bound* bound() const noexcept {
    return bound_.load(std::memory_order_acquire);
  }
  /// A Combine's Input whose items are pushed as Samples of kind Tensor: its field of a Bundle is
  /// one too, as on GStreamer. Its last item says it: a program uses one form for an Input.
  std::atomic<bool> tensor_samples{false};
  /// The match's Session it pushes into; null for every other Input.
  DataflowMatchRun* match_run() const noexcept {
    return match_run_;
  }
  bool borrowed() const noexcept {
    return borrowed_;
  }
  /// Its default stream's id (Feed::Options::stream).
  std::uint32_t stream() const noexcept {
    return stream_;
  }
  std::size_t index() const noexcept {
    return index_;
  }

  // Binds now when `seed` (one tensor: a leaf; several: a record), the declaration or, in front of
  // a model route, what the route's first stage takes gives the spec; otherwise the first push
  // binds. Throws NeatError when this backend cannot carry it.
  void bind_at_build(std::span<const Tensor> seed) {
    bind_to(seed, run_.config.where.c_str(), /*at_build=*/true);
  }

  // Whether what the input feeds waits for the first item to be planned
  // (DataflowInputConfig::unplanned); then plan_first, before anything else is done with an item.
  bool unplanned() const noexcept {
    return config_.unplanned && !planned_.load(std::memory_order_acquire);
  }
  // The Input's options, whose memory the planning may still set.
  InputOptions input_options() {
    std::unique_lock<std::mutex> lock(plan_mu_, std::defer_lock);
    if (unplanned()) {
      lock.lock();
    }
    return config_.input;
  }
  // Plans it for `item`, as a build plans it for its seed, into `config` (the port's own), loads
  // it and binds the input. Throws what a build with this seed throws; the next push plans again.
  void plan_first(DataflowInputConfig& config, std::span<const Tensor> item, const char* where);

  // One item into the input: Core's checks, the binding (the input's first item binds it), then
  // the slot. A leaf is wrapped instead of copied when that is safe (DataflowInputPort.cpp,
  // "Copy or wrap") and `item.may_wrap`. Throws NeatError for an item the input does not take.
  // `device_port`: a constant at each call, true only in a device input's push
  // (dataflow_device::push, another translation unit); a wrap is then device memory of the port's
  // kind (dataflow_device::wrap_tensor) instead of CPU storage, and the Run's own push, a host
  // input's, is compiled without it.
  // `frame_word` (a device input's push only): not 0 on a model route whose frames change size,
  // where it is the message's stamp's user word (dataflow_frame_word). A constant 0 at every
  // other call, which is then compiled without it.
  // `combined`: true in push_combined only, whose item goes to the Combine instead of a slot.
  // Inline (as publish, its funnel): the Run's push compiles the checks, the slot and the outcome
  // as one function.
  [[gnu::always_inline]] DataflowPushOutcome push(const DataflowPushItem& item,
                                                  bool device_port = false,
                                                  std::uint64_t frame_word = 0,
                                                  bool combined = false);

  // After a device input's push answered `outcome` (dataflow_device::push; defined in
  // DataflowDeviceMemory.cpp): the first device tensor (device storage) that passed the push's
  // checks has its geometry kept, and a push that repeats it skips those checks (device_known).
  void device_remember(std::span<const Tensor> item, const DataflowPushOutcome& outcome);
  // Before a device input's try_push (dataflow_device::push): the refusal Session::alloc gives a
  // device tensor of the validated geometry while the links are known to be full (Bound::full_at),
  // before any other work on the item; none otherwise. `pushed_seq` as push()'s.
  df::Status device_still_full(std::span<const Tensor> item, std::int64_t pushed_seq) noexcept;
  // A model route whose frames change size (DataflowFrameInput.cpp). After such a push
  // answered `outcome`: a device tensor that passed the checks and whose geometry is not kept
  // yet has it kept, beside the first one's (frames of a few sizes in turn each skip the checks
  // once their geometry was seen; device_known finds them).
  void device_remember_frame(std::span<const Tensor> item, const DataflowPushOutcome& outcome);
  // device_known for such a route's push: the validated geometry that `item` repeats, the first
  // one's or a further one's; nullptr otherwise. Asks Core's cross-Run rule as device_known does.
  const DataflowLeafGeometry* device_known_frame(std::span<const Tensor> item,
                                                 const char* where) const;
  // The push of one NV12 frame (`item`'s one tensor) into such a route's byte port, whose
  // message's stamp's user word is `frame_word`: Core's checks, the binding, then the slot backed
  // by the frame's own DMA-BUF when the frame is the port's bytes as it is
  // (dataflow_planar_frame_wraps), or its planes copied to the port's offsets. The funnel below
  // is not used: it carries a frame as the input's own spec states it, and this port's spec is
  // bytes.
  DataflowPushOutcome device_push_planes(const DataflowPushItem& item, std::uint64_t frame_word);
  // The push of one frame of a model of several inputs (DataflowModelRoute::inputs;
  // DataflowPackedInput.cpp): `item`'s tensors, one per input in the model's order, copied into
  // one slot of the input's byte port, each at its input's offset, and published as one message.
  // Core's checks over the whole item first (the item is the model's inputs; the cross-Run rule;
  // GStreamer's guard of a device-visible route), then the slot, the copies on the calling
  // thread, the publish. Nothing of the pushed tensors is kept: they are free when the push
  // returns. A try_push asks for room before it reads a tensor. The funnel below is not used: it
  // carries one tensor, or a record into a host port. An input with a Feed per tensor
  // (Bound::joined) passes the same checks here and then takes device_push_joined.
  DataflowPushOutcome device_push_packed(const DataflowPushItem& item);
  // Run::alloc: a writable Tensor over a slot of the input's pool. `at` names the call.
  Tensor alloc(const std::string& at);

  // Core's cross-Run rule for frames still owned by another graph's producer
  // (allow_public_cross_run_gstsample_push).
  static void enforce_transferable(const Sample& sample, const char* where);

  // The same frame on a route whose first operator has a Feed per input (Bound::joined), after
  // device_push_packed's checks: each tensor into its Feed, backed by its own storage when it is
  // device memory the port takes (nothing is copied), else copied into a slot; every slot is
  // taken before anything is published, so a try_push without room on one Feed publishes
  // nothing; then one publish per Feed, the first Feed's last (the frame runs from then on, and
  // its publish instant and the push's statistics are that publish's).
  DataflowPushOutcome device_push_joined(Bound& b, const DataflowPushItem& item,
                                         const df::Stamp& stamp);
  // The bound input, once it is bound; waits for that until `deadline`, a close or a stop (then
  // nullptr). One load of the binding per pull: what follows reads the Bound.
  Bound* wait_bound(df::Deadline deadline) {
    Bound* b = bound();
    return b ? b : wait_bound_slow(deadline);
  }
  // The next message of the input's link `link` (DataflowInputConfig::outputs order).
  static df::Result<df::Message> pull(Bound& b, std::size_t link, df::Deadline deadline) noexcept {
    return b.session.pull(b.fetches[link], deadline);
  }
  // Sample::orig_input_seq of `message`: its stamp's user word, which the push set to the value
  // plus one; -1 where there is none, or where the word says something else (bit 63).
  static std::int64_t orig_input_seq(const df::Message& message) noexcept {
    return static_cast<std::int64_t>(message.stamp().user & ~kPushedNumber) - 1;
  }
  // Whether that is the input_seq the program pushed, too. An orig_input_seq pushed alone is not:
  // the item keeps its count as the input_seq.
  static bool is_input_seq(const df::Message& message) noexcept {
    return message.stamp().user >> 62U == 1U;
  }
  static constexpr std::uint64_t kPushedNumber = std::uint64_t{1} << 62;
  // The word of an item that was pushed with a number; 0 for one it has no room for.
  static std::uint64_t number_word(const DataflowPushItem& item) noexcept {
    const auto number = static_cast<std::uint64_t>(item.pushed_seq);
    if (number >= kPushedNumber - 1U) {
      return 0U; // numbers_apart
    }
    const bool input_seq = item.sample && item.sample->input_seq == item.pushed_seq;
    return (input_seq ? kPushedNumber : 0U) | (1U + number);
  }
  // Whether a pushed Sample's numbers go beside the message (DataflowAttributes::Item): two unlike
  // ones, one that the word has no room for, or a word that a Model needs for something else: for
  // the size of a frame, its image geometry, or, of several Feeds behind links that drop, the
  // frame_id.
  bool numbers_apart(const DataflowPushItem& item) const noexcept;

  bool closed() const noexcept {
    return closed_.load(std::memory_order_acquire);
  }
  // Run::close_input, in two steps over the Run's inputs: every input refuses pushes and wakes
  // its waiting pulls (mark_closed), then each Session closes its Feed (close_feed): a parked
  // push is cancelled, what is queued stays pullable.
  void mark_closed();
  void close_feed();
  // Run::stop set the Run's flag: wakes the pulls that wait for this input's binding.
  void wake();
  // The Session to stop: its own; null when it never bound, or the Session is another's.
  df::Session* own_session() const noexcept;
  // The Session's counters, of a match's Session those of this input's Feed and its links; nullopt
  // when the input never bound, or its component reports it (a merge).
  std::optional<df::SessionReport> report() const;
  // A model of several inputs under DropIncoming: a Feed per input behind links that block, a
  // try_push's frame without room refused whole at a Feed's slot (device_push_joined). The
  // runtime counts that refusal as the Feed's backpressure (a Feed with a Block link), where the
  // one Feed's DropIncoming link counts a dropped frame: it is the policy's drop, once a frame
  // (the first Feed without room ends the push), and the Run's statistics count it as that.
  bool drops_frames_at_slot() const noexcept;
  // An input with a Feed per tensor behind links that drop (Bound::pairs): the frames dropped,
  // for the Run's input statistics in the place of `report`'s dropped messages (which are one
  // per Feed, and miss what the first operator drops of a frame one Feed dropped). The frames
  // the push published (Bound::frames_entered), less those the first operator made an output of
  // and those still whole in front of it (the fewest messages any Feed's link holds), and the
  // drops of the links behind the first operator. Exact when the Run is at rest; while it runs,
  // high by the frames in the operator's jobs and at the Feeds' admissions. nullopt for every
  // other input.
  std::optional<std::uint64_t> paired_frames_dropped(const df::SessionReport& report) const;
  // The Session's report as text (SessionReport::to_text, its operators named as the Plan names
  // them); empty when the input never bound.
  std::string report_text() const;

  // The running Session of the input and what was bound with it: one Feed, one Fetch per Output
  // the input feeds (link order: DataflowInputConfig::outputs). The Run reads `binding` and
  // `has_wraps` of it to build a pulled message's tensors.
  struct Bound {
    Bound(DataflowInputBinding b, df::Session s, std::uint32_t feed_op,
          const std::vector<std::uint32_t>& fetch_ops);
    // Another's Session: a camera component's (bind_borrowed), or a match's (bind_shared).
    Bound(DataflowInputBinding b, df::Session* borrowed, std::uint32_t feed_op,
          const std::vector<std::uint32_t>& fetch_ops);
    ~Bound();
    DataflowInputBinding binding;
    // The Run's stream options with the capacity the binding gives a leaf whose Input declares no
    // shape (its seed's or first push's size, or InputOptions::max_*): what a push is checked
    // against before anything is queued, as GStreamer's push checks a frame against its
    // seed-completed ingress after #1677 (RunPush.cpp, validate_public_input). The bound size
    // counts only where DataflowInputConfig::seed_is_capacity says GStreamer's does; elsewhere
    // the Run's options (InputOptions::max_* alone bound the push). Fixed at bind.
    InputStreamOptions capacity;
    std::optional<df::Session> own; ///< the input's own Session; empty when it is borrowed
    /// The Session pushes go to: `own`, or a camera component's (bind_borrowed) or a match's
    /// (bind_shared), which the Run keeps alive and stops itself after its ports (DataflowRun.cpp:
    /// they outlive its ports, and Run::stop stops them after the ports).
    df::Session& session;
    df::FeedRef feed;
    std::vector<df::FetchRef> fetches;
    // A model of several inputs whose pushed tensors each go to their kernel in a buffer of
    // their own (dataflow_joined_inputs): a Feed per input port of the route's first operator,
    // in the ports' order (`feed` is the first one's), with what a wrap into it must be and which
    // tensor of a pushed item it takes. A frame is one message on each; `frame_mu` makes the
    // frames' publishes follow one another whole. Empty for every other input. Fixed at bind.
    struct JoinedFeed {
      df::FeedRef feed;
      df::PortSpec spec;
      std::size_t item = 0;
      std::size_t slot_bytes = 0;
      std::uintptr_t wrap_mask = 0;
      df::Extent extent{};
      /// Where a wrap carries its CPU address (Bound::mapped_wraps is set): this Feed's own
      /// mappings, so that each input keeps as many pushed buffers mapped as an input of one
      /// tensor does, whatever the others push.
      std::shared_ptr<dataflow_device::MappedWraps> mapped_wraps;
    };
    std::vector<JoinedFeed> joined;
    /// The Feeds' links drop on their own (DropOldest: KeepLatest, an Output that drops), and
    /// with them each Feed's flow limit keeps frames out of its port by its own count: the first
    /// operator pairs a frame's messages by their frame_id (soc::KernelOp), which the push sets
    /// to `frame_ordinal`, this input's own count of frames, the same on every Feed of a frame
    /// and greater than the frame before's whatever the application proposes; the proposed id
    /// travels in the stamp's user word (DataflowInputBinding::frame_id_in_user). Fixed at bind.
    bool pairs = false;
    std::uint64_t frame_ordinal = 0; ///< under frame_mu
    /// The frames whose messages the push published on every Feed (`pairs`): what
    /// paired_frames_dropped counts the dropped frames from.
    std::atomic<std::uint64_t> frames_entered{0};
    std::mutex frame_mu;
    std::vector<df::WriteLoan> frame_loans; ///< a frame's slots, one per Feed; under frame_mu
    // A push may wrap (`wraps`): a tensor port, copy_input off. What a wrap must be:
    // `slot_bytes` long, aligned to `wrap_mask` + 1 (the Feed's port, port_spec.h slot_bytes and
    // slot_alignment), and, into a device port, device memory of the port's kind. Fixed at bind.
    bool wraps = false;
    /// The port's memory is a device's: a pulled message's tensors are built from its
    /// DMA-BUF (dataflow_device::pulled_sample, pulled_tensors). Fixed at bind.
    bool device = false;
    /// A model route whose first stage is the MLA, which reads a DMA-BUF of either device
    /// heap, or an A65 kernel, which reads either through the CPU's address: a wrap takes an EV74
    /// or an MLA tensor whatever the port's own kind (as GStreamer's input of the route does).
    /// False in front of a kernel on the EV74, which reaches linux,cma only: there a wrap is a
    /// tensor of the port's kind, and any other is copied. Fixed at bind.
    bool any_device_memory = false;
    std::size_t slot_bytes = 0;
    std::uintptr_t wrap_mask = 0;
    /// A push has wrapped: a pulled message may carry the pushed storage. Set, before its
    /// publish, by the first push that wraps; a pull's take orders that publish, and so this
    /// store, before it.
    std::atomic<bool> has_wraps{false};
    /// RunCore::outputs_pulled when alloc last refused a wrapping try_push because every link was
    /// full (FR14); kNoRefusal otherwise (still_full; a device input: device_full).
    static constexpr std::uint64_t kNoRefusal = ~std::uint64_t{0};
    std::atomic<std::uint64_t> full_at{kNoRefusal};
    /// A model route whose first stage is an A65 kernel, or whose frames change size: a wrap
    /// carries the CPU's address of the tensor's bytes, from this cache of the tensors pushed so
    /// far (DataflowDeviceMemory.h). Null on every other route. Fixed at bind.
    std::shared_ptr<dataflow_device::MappedWraps> mapped_wraps;
    /// A pushed Input of a camera merge: each frame is copied in the decoders' layout of the
    /// merge's frame spec, with its geometry and media rows (copy_into_frame). In front of video
    /// senders: in the encoder's layout, `sender_frame`. Null otherwise. Fixed at bind.
    const DataflowDecodedFrame* frame = nullptr;
    DataflowDecodedFrame sender_frame;
#if defined(SIMANEAT_DATAFLOW_CAMERA)
    std::vector<DataflowSenderOp> senders;
#endif
    std::int64_t bound_ns = dataflow_now_ns();
    /// What Plan::compile decided: the operators' names in the Session's report. Cold, last.
    df::PlanReport plan;
    std::vector<DataflowTimedOp> timed; ///< the operators whose work is a node's
  };

private:
  struct SlotLoan;
  class LentSlot;

  // Until when a blocking push of this Run waits for a slot and for room: now plus the Run's push
  // timeout (a graph Run), or without a deadline (a plain linear Run, which reads no clock).
  df::Deadline push_deadline() const {
    const int timeout_ms = run_.config.push_timeout_ms;
    return timeout_ms < 0
               ? df::kNoDeadline
               : std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  }
  Bound* wait_bound_slow(df::Deadline deadline);
  // A pushed Input of a camera merge: `tensor` (NV12 of the frame's size, checked) into `loan` at
  // the decoders' layout `frame`, with the geometry row a decoder writes (the identity of the
  // visible frame) and an empty media row; the extent of the merge's frame. Out of line.
  [[gnu::noinline]] static df::Extent copy_into_frame(const DataflowDecodedFrame& frame,
                                                      const DataflowInputBinding& binding,
                                                      const Tensor& tensor, df::WriteLoan& loan,
                                                      const char* where);
  // The time of a frame for video senders, in its media row: the source_time that `proposal`
  // states, or how long the input is bound (stated for some frames only, the two mix). One that
  // goes back is sent so; one in the 90 kHz tick of the last gets the next: a picture of its own.
  void write_media_time(const Bound& bound, const Stamp& proposal, df::WriteLoan& loan);
  // Loads what the input feeds: the route's model and kernels, once it is planned.
  void load_route();
  // The binding of a build, or of the first item (`where`, not `at_build`) of an unplanned route.
  void bind_to(std::span<const Tensor> seed, const char* where, bool at_build);
  Bound* bind_first(std::span<const Tensor> item, const char* where);
  // `where` names the call (Graph::build, `at_build`, or the first push) in the errors of the
  // input's Plan and Session, and of a binding the route's model does not take.
  Bound* bind_locked(DataflowInputBinding binding, const char* where, bool at_build);
  // What a push into `bound` is checked against and may wrap, from its binding.
  void set_push_rules(Bound& bound) const;
  // `bound` is complete: pushes and waiting pulls see it. Under mu_.
  Bound* publish_bound(std::unique_ptr<Bound> bound);
  // A push of another spec than the one an Input without a declared shape is bound to, where
  // GStreamer has no seed capacity and renegotiates (DataflowInputConfig::seed_is_capacity off):
  // misconfig.input_shape in the not-carried form, which names the GStreamer backend.
  [[noreturn]] void refuse_other_spec(const char* where, const std::string& why) const;
  // A leaf that is not known yet against the input's binding and capacity (Bound). Throws.
  void check_leaf(const DataflowInputBinding& binding, const InputStreamOptions& capacity,
                  const Tensor& tensor, const char* where) const;
  // DataflowPushItem::check of an input that no item has bound yet: binds nothing.
  void check_unbound(std::span<const Tensor> item, std::optional<DataflowInputBinding>& first,
                     const char* where) const;
  df::Status still_full(Bound& bound);
  // A device input's validated geometry that `item` repeats, of a device tensor or of a CPU
  // tensor (DataflowDeviceMemory.cpp); nullptr otherwise. For a device tensor it asks Core's
  // cross-Run rule first (dataflow_device::enforce_transferable), which throws as the checks do.
  const DataflowLeafGeometry* device_known(std::span<const Tensor> item, const char* where) const;
  // A device input's try_push, before it prepares a slot (DataflowDeviceMemory.cpp): the refusal
  // Session::alloc gives now (FR14: every link full, kept in Bound::full_at), or none when it
  // would take a slot.
  df::Status device_full(Bound& bound) noexcept;
  // `tensors`: `item`'s, or the stage's view of them. `map_fn`: map_fn_type of the first tensor
  // when push asked it already, else null.
  [[gnu::always_inline]] DataflowPushOutcome publish(Bound& bound, const DataflowPushItem& item,
                                                     const df::Stamp& stamp,
                                                     RunAllocation* allocation, bool wrappable,
                                                     bool device_port, bool frame_port,
                                                     const std::type_info* map_fn);
  // The checked item into the Combine. Throws what the Combine refuses.
  DataflowPushOutcome into_combine(Bound& bound, const DataflowPushItem& item,
                                   const df::Stamp& stamp, bool wrappable);
  // The publish itself (`send` calls Session::push or push_waiting), timed: a push whose slot was
  // asked for at `alloc_start` and obtained at `alloc_end` (both 0 for a Run::alloc slot), its
  // bytes then written. A model route's publish instant is kept around it (publish_times_).
  // `evicted`: the frame's publishes on its other Feeds dropped already (DataflowPushOutcome).
  // `key`: not 0, the frame's own number, by which its instant is kept (Bound::pairs).
  template <class Send>
  [[gnu::always_inline]] DataflowPushOutcome
  publish_timed(Send&& send, std::int64_t alloc_start, std::int64_t alloc_end, bool evicted = false,
                std::uint64_t key = 0);

  const DataflowPortContext run_;
  const std::size_t index_;
  const DataflowInputConfig& config_;
  const std::uint32_t stream_; ///< its default stream's id (StreamNames)
  bool lossy_block_ = false;
  /// The bound input numbers its frames itself (Bound::pairs); set at bind, read by pulls.
  std::atomic<bool> frames_paired_{false};
  /// InputOptions::memory_policy resolved to Ev74 or Dms0, or several tensors in one slot.
  std::atomic<bool> device_{false};
  std::atomic<bool> planned_{false}; ///< plan_first did, once (under plan_mu_)
  std::mutex plan_mu_;
  /// Bound to another's Session (bind_borrowed, bind_shared), at the build, before any push or
  /// read: a camera merge's (`merged_`), or a match's (`match_run_`).
  bool borrowed_ = false;
  bool merged_ = false;
  DataflowMatchRun* match_run_ = nullptr;
  std::size_t branch_ = 0; ///< in a Combine (join): its place among the Inputs
  /// Per Model behind the input: the publish instants of the items its route takes. The Feed's
  /// links into the routes come behind those of the input's own Outputs, and have one depth.
  std::unique_ptr<DataflowPublishTimes[]> publish_times_;
  std::uint32_t routes_ = 0;
  std::uint32_t first_route_link_ = 0;
  std::vector<std::uint32_t> feed_depths_; ///< per route: of the link to its first stage
  std::mutex time_mu_; ///< write_media_time: the last frame's tick as stated, and as sent
  std::int64_t stated_tick_ = -1;
  std::int64_t sent_tick_ = -1;

  // The binding is written once under mu_ and read lock-free; cv_ wakes a pull that waits for it.
  std::mutex mu_;
  std::condition_variable cv_;
  std::unique_ptr<Bound> bound_storage_;
  std::atomic<Bound*> bound_{nullptr};
  std::atomic<bool> closed_{false};
  DataflowValidatedLeaf validated_;
  DataflowValidatedLeaf validated_device_; ///< a device input: of a device tensor
  /// A model route: the loaded model and the checked kernels of the input's stages
  /// (DataflowModelRoute.h), for this Run's operators. Null otherwise.
  std::shared_ptr<void> model_;
  /// A model route whose frames change size: the validated geometries of further device
  /// tensors, beside `validated_device_`'s first (device_remember_frame), as many in all as the
  /// route's frames table keeps geometries (DataflowFrames::kKept), so that frames of that many
  /// sizes in turn each pass the checks once. Each is written once, under mu_, and read
  /// lock-free.
  static constexpr std::size_t kValidatedFrames = 16;
  std::array<DataflowValidatedLeaf, kValidatedFrames - 1> validated_frames_;
};

// The backing of a Run::alloc Tensor on this backend: the loan of one slot of the input's pool.
struct DataflowInputPort::SlotLoan {
  df::WriteLoan loan;
};

// A Tensor from this Run's alloc() in a push: the loan of its slot leaves the allocation for the
// publish, and goes back when the push ends with the loan intact (an error, or SR1, FR2, FR3,
// FR5: stopped, no room, input closed), so the application may push it again or drop it.
class DataflowInputPort::LentSlot {
public:
  LentSlot(RunAllocation* allocation, df::WriteLoan& loan, const char* where)
      : allocation_(allocation), loan_(loan) {
    if (allocation_) {
      begin_allocated_push(*allocation_, where);
      loan_ = std::move(box().loan);
    }
  }
  ~LentSlot() {
    if (allocation_) {
      if (loan_) {
        box().loan = std::move(loan_);
      }
      end_allocated_push(*allocation_, !box().loan);
    }
  }
  LentSlot(const LentSlot&) = delete;
  LentSlot& operator=(const LentSlot&) = delete;

private:
  SlotLoan& box() const {
    return *static_cast<SlotLoan*>(allocation_->backing.get());
  }
  RunAllocation* allocation_;
  df::WriteLoan& loan_;
};

template <class Send>
inline DataflowPushOutcome DataflowInputPort::publish_timed(Send&& send, std::int64_t alloc_start,
                                                            std::int64_t alloc_end, bool evicted,
                                                            std::uint64_t key) {
  const std::int64_t start = dataflow_now_ns();
  if (publish_times_) {
    if (key != 0U) {
      publish_times_[0].keep(key, start);
    } else {
      for (std::uint32_t m = 0; m < routes_; ++m) {
        publish_times_[m].claim(start);
      }
    }
  }
  DataflowPushOutcome outcome{DataflowPushOutcome::Stage::Publish, send(), {}};
  const std::int64_t end = dataflow_now_ns();
  outcome.evicted = evicted;
  if (publish_times_ && key != 0U) {
    if (const auto* result = std::get_if<df::PublishResult>(&outcome.answer);
        result && result->published()) {
      publish_times_[0].keep(key, end);
    }
  } else if (publish_times_) {
    if (const auto* result = std::get_if<df::PublishResult>(&outcome.answer);
        result && result->published() && result->size() >= first_route_link_ + routes_) {
      for (std::uint32_t m = 0; m < routes_; ++m) {
        const df::Link::Offer offer = result->outcome(first_route_link_ + m);
        const bool taken = offer == df::Link::Offer::Accepted;
        const bool evicts = (evicted && taken) || offer == df::Link::Offer::DroppedOldest;
        publish_times_[m].settle(end, taken || evicts, evicts, feed_depths_[m]);
      }
    }
  }
  outcome.timing.alloc_ns = alloc_end - alloc_start;
  outcome.timing.copy_ns = alloc_end == 0 ? 0 : start - alloc_end;
  outcome.timing.publish_ns = end - start;
  return outcome;
}

// The one path of every push: the slot, its bytes, the publish.
//   the slot   the loan of the allocation (a Tensor from Run::alloc), or one from the pool:
//              Acquire::Block for push, Acquire::Fail for try_push, backed by the tensor's own
//              storage when it wraps;
//   its bytes  nothing for a wrap or an allocation (they are the tensor's own); the tensor
//              copied at the binding's layout; a record's fields copied at their offsets;
//   publish    try_push: the policy push at a passed deadline. push: the waiting push, which
//              waits for room on every link and never drops; or, when an Output of the input has
//              OutputOptions::drop, the policy push, which waits on the Block links only and
//              evicts on the DropOldest ones (appsink drop=true).
// How long a push waits: for the slot and for room it has one deadline, the Run's push timeout
// (DataflowRunConfig::push_timeout_ms: a graph Run's, after which the push returns false with
// nothing published, as GStreamer's graph ingress does), or none (a plain linear Run: until there
// is room, a close_input or a stop).
inline DataflowPushOutcome DataflowInputPort::publish(Bound& b, const DataflowPushItem& item,
                                                      const df::Stamp& stamp,
                                                      RunAllocation* allocation, bool wrappable,
                                                      bool device_port, bool frame_port,
                                                      const std::type_info* map_fn) {
  const bool block = item.block;
  const char* const where = item.where;
  // One clock read, by a blocking push of a graph Run only.
  const df::Deadline room = block ? push_deadline() : df::kNoDeadline;
  df::WriteLoan loan;
  const LentSlot lent(allocation, loan, where);
  const Tensor& first = item.tensors.front();
  bool wrapped = false;
  std::int64_t alloc_start = 0;
  std::int64_t alloc_end = 0;
  if (allocation) {
    if (!loan || !first.is_dense() || first.byte_offset != 0 || !first.is_contiguous()) {
      dataflow_codec::throw_input_shape(
          std::string(where) + ": a Tensor from Run::alloc must stay dense, contiguous and at byte "
                               "offset 0 to be pushed");
    }
  } else {
    // A device port's try_push asks alloc first, every time (device_full): its wrap costs the
    // checks of the tensor's memory, which a refusal must not pay. With room, full_at is clear and
    // the question below is not asked.
    if (device_port && !block) {
      if (const df::Status refusal = device_full(b)) {
        return {DataflowPushOutcome::Stage::Alloc, *refusal};
      }
    }
    if (!block && b.full_at.load(std::memory_order_relaxed) ==
                      run_.core.outputs_pulled.load(std::memory_order_relaxed)) {
      if (const df::Status refusal = still_full(b)) {
        return {DataflowPushOutcome::Stage::Alloc, *refusal};
      }
    }
    // Wrap when safe. The runtime takes a wrap only with the slot (Session::alloc), so the wrap is
    // decided before alloc; a refusal of alloc (FR14, FR19, FR7, SR1, FR3) takes no slot and keeps
    // nothing: `wrap`, the only reference this call took, is released on return.
    // A device port takes device memory only: the tensor's own DMA-BUF; the bounded port of a
    // model route whose frames change size (`frame_port`, a constant at each call as
    // `device_port` is) a frame of any size up to its bound.
    df::Block wrap;
    wrapped =
        wrappable &&
        (device_port
             ? (frame_port ? dataflow_device::wrap_frame(first, b.slot_bytes, b.wrap_mask, wrap,
                                                         b.mapped_wraps.get())
                           : dataflow_device::wrap_tensor(first, b.binding.spec, b.slot_bytes,
                                                          b.wrap_mask, wrap, b.any_device_memory,
                                                          b.mapped_wraps.get(), item.lent))
             : dataflow_codec::wrap_block(first, b.slot_bytes, b.wrap_mask,
                                          map_fn ? *map_fn : dataflow_codec::map_fn_type(first),
                                          wrap));
    const df::Acquire mode = block ? df::Acquire::Block : df::Acquire::Fail;
    alloc_start = dataflow_now_ns();
    df::Result<df::WriteLoan> allocated =
        b.session.alloc(b.feed, mode, room, wrapped ? &wrap : nullptr);
    if (const df::Error* error = df::failure(allocated)) {
      if (!wrapped || error->code != df::ErrorCode::InvalidArgument) {
        if (!block && wrapped && error->code == df::ErrorCode::Backpressure) {
          b.full_at.store(run_.core.outputs_pulled.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
        }
        return {DataflowPushOutcome::Stage::Alloc, *error};
      }
      // FR15: the runtime refused the wrap itself (dataflow_wrap_layout and wrap_block state its
      // rule, so this is not expected), with the slot returned and nothing kept. The copy.
      wrapped = false;
      allocated = b.session.alloc(b.feed, mode, room);
      if (const df::Error* again = df::failure(allocated)) {
        return {DataflowPushOutcome::Stage::Alloc, *again};
      }
    }
    alloc_end = dataflow_now_ns();
    loan = std::get<df::WriteLoan>(std::move(allocated));
  }
  const auto send = [&](const auto& extent) {
    if (!config_.senders.empty()) [[unlikely]] {
      write_media_time(b, item.proposal, loan);
    }
    return publish_timed(
        [&] {
          if (!block) {
            return b.session.push(b.feed, std::move(loan), stamp, extent, df::Deadline{});
          }
          // A pushed Input of a camera merge (merged_): the merge keeps one waiting frame per
          // stream, and a newer frame replaces it, as GStreamer's merge does. So the push applies
          // the Feed's DropOldest link and never waits for the merge's turn.
          if (lossy_block_ || merged_) {
            return b.session.push(b.feed, std::move(loan), stamp, extent, room);
          }
          return b.session.push_waiting(b.feed, std::move(loan), stamp, extent, room);
        },
        alloc_start, alloc_end);
  };
  if (b.binding.is_record()) {
    std::array<df::Extent, df::kMaxFields> extents{};
    dataflow_codec::copy_record(b.binding, item.tensors, loan.bytes(), extents, where);
    return send(std::span<const df::Extent>(extents.data(), item.tensors.size()));
  }
  df::Extent extent;
  if (wrapped) {
    // The loan's bytes are the tensor's own: nothing to copy.
    extent = dataflow_codec::wrapped_extent(b.binding, first);
    if (!b.has_wraps.load(std::memory_order_relaxed)) {
      b.has_wraps.store(true, std::memory_order_relaxed);
    }
  } else if (allocation) {
    extent = dataflow_codec::extent_of(first.shape); // the slot is published as it is
  } else if (b.frame) [[unlikely]] {
    extent = copy_into_frame(*b.frame, b.binding, first, loan, where);
  } else {
    extent = dataflow_codec::copy_into(b.binding, first, loan.bytes(), where);
  }
  return send(extent);
}

inline DataflowPushOutcome DataflowInputPort::push(const DataflowPushItem& pushed, bool device_port,
                                                   std::uint64_t frame_word, bool combined) {
  const std::span<const Tensor> item = pushed.tensors;
  const char* const where = pushed.where;
  const InputOptions& declared = config_.input;
  // Core's own push-time checks and texts first (push_tensor_items, validate_declared_shape):
  // the declaration describes the item's representative (first) tensor, as on GStreamer.
  if (item.size() > 1U && !declared.shape.empty()) {
    dataflow_codec::throw_input_shape(std::string(where) + ": an item of " +
                                      std::to_string(item.size()) +
                                      " tensors where one tensor of a declared shape is expected");
  }
  // A Tensor from this Run's alloc() that was pushed already has an empty storage: say so first.
  // Its storage's map_fn type tells it; publish reads the same type for the wrap.
  const std::type_info* map_fn = nullptr;
  std::shared_ptr<RunAllocation> allocation;
  if (pushed.commit_allocation && item.size() == 1U) {
    map_fn = &dataflow_codec::map_fn_type(item.front());
    if (*map_fn == typeid(RunAllocationMapper)) {
      allocation = allocation_of(item.front(), run_.core);
    }
  }
  if (allocation) {
    require_pushable(*allocation, where);
  }
  // A leaf with the geometry of the first leaf that passed every check below passes them again
  // (DataflowValidatedLeaf): they are skipped for it. A device input also keeps a device tensor's
  // geometry, and asks the cross-Run rule, which is not geometry, of every push (device_known).
  const DataflowLeafGeometry* const known =
      device_port ? (frame_word != 0U ? device_known_frame(item, where) : device_known(item, where))
                  : validated_.find(item);
  if (!known) {
    validate_public_input(item.front(), declared, run_.stream_options, where);
    for (const Tensor& tensor : item) {
      if (tensor.storage && tensor.storage->kind == StorageKind::GstSample) {
        enforce_transferable(sample_from_tensors(TensorList{tensor}), where);
      }
    }
  }
  Bound* b = bound();
  if (!b) {
    if (run_.stopped.load(std::memory_order_acquire) || closed()) {
      return {};
    }
    if (pushed.check) [[unlikely]] {
      check_unbound(item, *pushed.check, where);
      return {.stage = DataflowPushOutcome::Stage::Waits};
    }
    b = bind_first(item, where);
    if (!b) {
      return {};
    }
  }
  bool wrappable = false;
  if (item.size() > 1U || b->binding.is_record()) {
    if (const std::string why = dataflow_record_mismatch(b->binding, item); !why.empty()) {
      dataflow_codec::throw_input_shape(std::string(where) + ": " + why);
    }
  } else {
    const Tensor& tensor = item.front();
    if (!known) {
      check_leaf(b->binding, b->capacity, tensor, where);
      if (validated_.empty() && DataflowLeafGeometry::keepable(tensor)) {
        std::lock_guard<std::mutex> lock(mu_);
        validated_.remember(tensor,
                            b->wraps && dataflow_wrap_layout(b->binding, b->slot_bytes, tensor));
      }
    }
    // Wrap when safe (the layout here, the storage in publish).
    wrappable =
        !allocation && pushed.may_wrap && b->wraps &&
        (known ? known->wrappable : dataflow_wrap_layout(b->binding, b->slot_bytes, tensor));
  }
  if (pushed.check) [[unlikely]] {
    return {.stage = DataflowPushOutcome::Stage::Waits};
  }
  // From here on the item is taken: a frame without a number takes the next one of the process.
  df::Stamp stamp = dataflow_codec::runtime_stamp(pushed.proposal, run_.streams, stream_,
                                                  config_.model != nullptr, pushed.key);
  if (pushed.pushed_seq >= 0) { // as GStreamer's graph ingress (stamp_public_graph_ingress_sample)
    stamp.user = number_word(pushed);
  } else if (run_.run_seq) {
    // A Run of several inputs: the next of the Run's push counter, which its inputs share (one
    // relaxed increment; a refused push consumes a number, as there).
    stamp.user = 1U + run_.run_seq->fetch_add(1, std::memory_order_relaxed);
  }
  if (device_port && frame_word != 0U) {
    // A model route (a Run of one input, so the word is not the Run's counter) whose frames
    // change size states the frame's geometry here, for its stages and its pull.
    stamp.user = frame_word;
  }
  if (pushed.geometry) [[unlikely]] {
    stamp.user = pushed.geometry->word;
  }
  if (combined) {
    return into_combine(*b, pushed, stamp, wrappable);
  }
  return publish(*b, pushed, stamp, allocation.get(), wrappable, device_port,
                 device_port && frame_word != 0U, map_fn);
}

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
