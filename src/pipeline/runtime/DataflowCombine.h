#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A Combine on the Dataflow backend (CombinePolicy::ByFrame, ByPts): the items of a frame, one of
// each input, wait here until the last one is pushed. Then they go on together:
//
//   push("left", 7)  ─┐    ┌ frames that wait, by key ┐          ┌ Feed "left"   ┐
//   push("right", 7) ─┴ mu_│ 7: left, right           │─ whole ─>┤ a slot of all,├─> TimeMatch,
//                          │ 8: left, -               │          │ then publish  │   in turn
//                          └ 4096, or 1 GiB, at most  ┘          └ Feed "right" ─┘
//
// A waiting item is what was pushed, kept by reference: it takes no slot of a pool. The key is its
// frame_id, or its pts_ns; frames go on in the order in which they become whole. No push waits for
// a partner: one that leaves its frame incomplete returns, and the one that completes it waits, as
// any push, while the Output is full.
//
// All Feeds or none. A slot is taken on every Feed first. The last input's Feed is then filled
// first, the only one that may wait or refuse: the match takes the inputs' items in order, and the
// links of the others are at least as deep (DataflowMatchRun.h), so with room there, there is room
// on them. A refused push has changed nothing and can be repeated.
//
// One lock, mu_, for all that is below; it is never held across a call of the Session, which may
// wait. Instead `publishing_` names the one frame on its way into the Feeds: the push that set it
// alone calls them, and the other whole frames wait on cv_ for their turn.
//
// Only the runtime is used here, so that a test drives it with Feeds of its own.

#include "pipeline/internal/DataflowRuntime.h"

#include <condition_variable>
#include <functional>
#include <list>
#include <mutex>
#include <span>
#include <unordered_map>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

namespace df = simaai::dataflow;

class DataflowCombine {
public:
  struct Limits {
    std::size_t frames = 4096;
    std::size_t bytes = std::size_t{1} << 30;
  };
  // An item in a slot of its Feed. `stamp`: all that a field of the bundle keeps of its own item.
  struct Slot {
    df::WriteLoan loan;
    df::Stamp stamp;
    std::array<df::Extent, df::kMaxFields> extents{};
    std::size_t fields = 0; ///< of a record; 0: one tensor
  };
  struct Item {
    virtual ~Item() = default;
    virtual df::Result<Slot> slot(df::Session& session, df::FeedRef feed, df::Acquire acquire,
                                  df::Deadline room) const = 0;
    // Its frame has all its slots and goes out now, in the order in which pulls give the frames:
    // what is kept beside it until its pull may be kept here. `stay`: the frame was refused.
    virtual void leave(Slot&) const {}
    virtual void stay(const Slot&) const noexcept {}
    std::size_t bytes = 0;
  };
  using Items = std::span<const std::shared_ptr<const Item>>; ///< of a frame, per input
  struct Feeds {
    df::Session* session = nullptr;
    std::vector<df::FeedRef> of; ///< per input
  };
  enum class Answer : std::uint8_t {
    Closed, ///< close or stop came first
    Waits,  ///< the item waits for the rest of its frame
    Full,   ///< as many wait as may (`why`)
    NoSlot, ///< no turn, or no slot of a Feed (`session`)
    Sent,   ///< the Session answered (`session`)
  };
  struct Pushed {
    Answer answer = Answer::Closed;
    df::Result<df::PublishResult> session;
    std::string why;
  };

  // `inputs`: their names. `make` makes the Session, at the latest when the first frame is whole:
  // every input has then given an item, which says what it carries: it is given that frame's (none
  // by `start`). It may throw, and is then asked again. Of the inputs' Feeds the last one's links
  // must be the first to be full.
  DataflowCombine(std::vector<std::string> inputs, bool pts,
                  std::function<Feeds(const char* where, Items frame)> make, const Limits& limits)
      : by_pts(pts), names_(std::move(inputs)), make_(std::move(make)), limits_(limits),
        last_(names_.size()) {}

  // An item of input `k`. `room`: until when a blocking push waits; `where` names the call.
  Pushed push(std::size_t k, std::int64_t key, const std::shared_ptr<const Item>& item, bool block,
              df::Deadline room, const char* where);
  // Makes the Session: at the build, or in the push that makes the first frame whole. False when a
  // close or a stop came first.
  bool start(const char* where, Items frame = {});
  // Whether there is a Session, waited for until `deadline`, a close or a stop.
  bool wait_started(df::Deadline deadline);
  bool started() const noexcept {
    return started_.load(std::memory_order_acquire);
  }
  // No more items: what waits has no partner any more, what is whole stays to be pulled.
  void close();
  // Ends what waits here. The Session to stop; null when there is none and none can come.
  df::Session* stop(df::Deadline deadline);
  // Items replaced, given up at the limit, or left without a partner by close().
  std::uint64_t dropped() const;
  // What waits, for a pull that found nothing in time; what was left over, for one that `ended`.
  std::string text(bool ended);

  const bool by_pts;

private:
  struct Frame {
    std::int64_t key = 0;
    std::vector<std::shared_ptr<const Item>> items; ///< per input; null: not given. Never all.
  };
  using Frames = std::list<Frame>;

  Pushed publish(const std::vector<std::shared_ptr<const Item>>& items, bool block,
                 df::Deadline room, const char* where);
  void close_feeds() const;
  // Under mu_:
  template <class Condition>
  bool wait(std::unique_lock<std::mutex>& lock, df::Deadline deadline, Condition condition);
  bool completes(std::size_t k, std::int64_t key) const;
  Pushed store(std::size_t k, std::int64_t key, const std::shared_ptr<const Item>& item);
  bool lost(const Frame& frame) const;
  std::size_t remove(Frames::iterator frame);
  std::size_t missing(const Frame& frame) const;

  const std::vector<std::string> names_;
  const std::function<Feeds(const char*, Items)> make_;
  const Limits limits_;

  mutable std::mutex mu_;
  std::condition_variable cv_; ///< started_, closed_, stopped_ or publishing_ changed
  Frames waiting_;             ///< in the order in which their first items came
  std::unordered_map<std::int64_t, Frames::iterator> by_key_;
  std::vector<std::optional<std::int64_t>> last_; ///< per input: the highest key it gave
  std::optional<std::int64_t> publishing_;        ///< the frame on its way into the Feeds
  std::size_t items_ = 0, bytes_ = 0;             ///< of all that waits
  std::uint64_t dropped_ = 0;
  bool closed_ = false, stopped_ = false;
  std::atomic<bool> started_{false}; ///< feeds_ is set, and does not change again
  Feeds feeds_;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
