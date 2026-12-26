// The frames of a Combine until they are whole, and their way into the Feeds (DataflowCombine.h).
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowCombine.h"

#include <algorithm>

namespace simaai::neat::runtime {

namespace {

std::string quoted(const std::string& name) {
  return "\"" + name + "\"";
}

std::string frames_text(std::size_t n) {
  return std::to_string(n) + (n == 1U ? " frame" : " frames");
}

bool published(const df::Result<df::PublishResult>& answer) {
  const auto* const result = std::get_if<df::PublishResult>(&answer);
  return result && result->published();
}

} // namespace

template <class Condition>
bool DataflowCombine::wait(std::unique_lock<std::mutex>& lock, df::Deadline deadline,
                           Condition condition) {
  if (deadline == df::kNoDeadline) {
    cv_.wait(lock, condition);
    return true;
  }
  return cv_.wait_until(lock, deadline, condition);
}

DataflowCombine::Pushed DataflowCombine::push(std::size_t k, std::int64_t key,
                                              const std::shared_ptr<const Item>& item, bool block,
                                              df::Deadline room, const char* where) {
  std::unique_lock<std::mutex> lock(mu_);
  // Its turn, unless another push takes the frame first: this item then begins it anew.
  const bool turn = wait(lock, block ? room : df::Deadline{},
                         [&] { return closed_ || stopped_ || !completes(k, key) || !publishing_; });
  if (closed_ || stopped_) {
    return {};
  }
  if (!turn) {
    return {Answer::NoSlot,
            df::make_error(df::ErrorCode::Backpressure, df::Phase::Unspecified,
                           "another frame waits for room"),
            {}};
  }
  if (!completes(k, key)) {
    return store(k, key, item);
  }
  // The items that waited stay where they are until all are out: a refusal has nothing to put back.
  std::vector<std::shared_ptr<const Item>> items = by_key_.at(key)->items;
  items[k] = item;
  publishing_ = key;
  lock.unlock();
  const auto end = [&](bool sent) {
    lock.lock();
    if (sent) { // an item that replaced one of these meanwhile goes with them, counted already
      (void)remove(by_key_.at(key));
      last_[k] = std::max(last_[k].value_or(key), key);
    }
    publishing_.reset();
    cv_.notify_all();
  };
  try {
    Pushed pushed = publish(items, block, room, where);
    end(pushed.answer == Answer::Sent && published(pushed.session));
    return pushed;
  } catch (...) {
    end(false);
    throw;
  }
}

bool DataflowCombine::completes(std::size_t k, std::int64_t key) const {
  const auto found = by_key_.find(key);
  if (found == by_key_.end()) {
    return false;
  }
  const auto& items = found->second->items;
  return std::count(items.begin(), items.end(), nullptr) == 1 && !items[k];
}

std::size_t DataflowCombine::missing(const Frame& frame) const {
  return static_cast<std::size_t>(std::find(frame.items.begin(), frame.items.end(), nullptr) -
                                  frame.items.begin());
}

// `frame` misses an item of an input that has given a higher key already.
bool DataflowCombine::lost(const Frame& frame) const {
  for (std::size_t j = 0; j < names_.size(); ++j) {
    if (!frame.items[j] && last_[j] && *last_[j] > frame.key && publishing_ != frame.key) {
      return true;
    }
  }
  return false;
}

// `frame` and its items, whose number it gives.
std::size_t DataflowCombine::remove(Frames::iterator frame) {
  std::size_t items = 0;
  for (const auto& item : frame->items) {
    items += item ? 1U : 0U;
    bytes_ -= item ? item->bytes : 0U;
  }
  items_ -= items;
  by_key_.erase(frame->key);
  waiting_.erase(frame);
  return items;
}

// `item` waits. At a limit the oldest frames that lost an item make room. Without one the inputs
// are only apart: the item is refused, and nothing is dropped.
DataflowCombine::Pushed DataflowCombine::store(std::size_t k, std::int64_t key,
                                               const std::shared_ptr<const Item>& item) {
  while (!waiting_.empty() && (bytes_ + item->bytes > limits_.bytes ||
                               (waiting_.size() >= limits_.frames && !by_key_.contains(key)))) {
    const auto gone = std::find_if(waiting_.begin(), waiting_.end(), [&](const Frame& frame) {
      return frame.key != key && lost(frame);
    });
    if (gone == waiting_.end()) {
      const std::size_t m = missing(waiting_.front());
      return {Answer::Full,
              {},
              frames_text(waiting_.size()) + " wait for " + quoted(names_[m]) +
                  (last_[m] ? "" : ", which has given no item yet") +
                  ", and a Combine keeps at most " + frames_text(limits_.frames) + " and " +
                  std::to_string(limits_.bytes >> 30) + " GiB"};
    }
    dropped_ += remove(gone);
  }
  auto found = by_key_.find(key);
  if (found == by_key_.end()) {
    waiting_.push_back({key, std::vector<std::shared_ptr<const Item>>(names_.size())});
    found = by_key_.emplace(key, std::prev(waiting_.end())).first;
  }
  std::shared_ptr<const Item>& place = found->second->items[k];
  if (place) { // the later item of a key replaces the earlier one
    ++dropped_;
    --items_;
    bytes_ -= place->bytes;
  }
  place = item;
  ++items_;
  bytes_ += item->bytes;
  last_[k] = std::max(last_[k].value_or(key), key);
  return {Answer::Waits, {}, {}};
}

bool DataflowCombine::start(const char* where, Items frame) {
  Feeds feeds = make_(where, frame);
  std::unique_lock<std::mutex> lock(mu_);
  feeds_ = std::move(feeds);
  started_.store(true, std::memory_order_release);
  cv_.notify_all();
  if (closed_ || stopped_) { // close() saw no Feeds to close
    lock.unlock();
    close_feeds();
    return false;
  }
  return true;
}

// A whole frame into the Feeds.
DataflowCombine::Pushed
DataflowCombine::publish(const std::vector<std::shared_ptr<const Item>>& items, bool block,
                         df::Deadline room, const char* where) {
  if (!started() && !start(where, items)) {
    return {};
  }
  std::vector<Slot> slots;
  for (std::size_t j = 0; j < items.size(); ++j) {
    df::Result<Slot> slot = items[j]->slot(*feeds_.session, feeds_.of[j],
                                           block ? df::Acquire::Block : df::Acquire::Fail, room);
    if (const df::Error* error = df::failure(slot)) {
      return {Answer::NoSlot, *error, {}};
    }
    slots.push_back(std::get<Slot>(std::move(slot)));
  }
  for (std::size_t j = 0; j < items.size(); ++j) {
    items[j]->leave(slots[j]);
  }
  const auto send = [&](std::size_t j, df::Deadline until) {
    Slot& slot = slots[j];
    const std::span<const df::Extent> record(slot.extents.data(), slot.fields);
    return record.empty() ? feeds_.session->push_waiting(feeds_.of[j], std::move(slot.loan),
                                                         slot.stamp, slot.extents[0], until)
                          : feeds_.session->push_waiting(feeds_.of[j], std::move(slot.loan),
                                                         slot.stamp, record, until);
  };
  // Where a Feed refuses after the last one took its item, the Run was closed or stopped: what is
  // out gives no bundle, and what waited stays here, to be counted.
  df::Result<df::PublishResult> answer = send(items.size() - 1U, block ? room : df::Deadline{});
  for (std::size_t j = 0; j + 1U < items.size() && published(answer); ++j) {
    answer = send(j, df::kNoDeadline);
  }
  for (std::size_t j = 0; j < items.size() && !published(answer); ++j) {
    items[j]->stay(slots[j]);
  }
  return {Answer::Sent, std::move(answer), {}};
}

bool DataflowCombine::wait_started(df::Deadline deadline) {
  if (!started()) {
    std::unique_lock<std::mutex> lock(mu_);
    (void)wait(lock, deadline, [this] { return started() || closed_ || stopped_; });
  }
  return started();
}

void DataflowCombine::close_feeds() const {
  for (const df::FeedRef& feed : feeds_.of) {
    (void)feeds_.session->close_input(feed, df::kNoDeadline);
  }
}

void DataflowCombine::close() {
  std::unique_lock<std::mutex> lock(mu_);
  closed_ = true;
  cv_.notify_all();
  if (started()) { // else the push that makes the Feeds closes them
    lock.unlock();
    close_feeds();
  }
}

df::Session* DataflowCombine::stop(df::Deadline deadline) {
  std::unique_lock<std::mutex> lock(mu_);
  stopped_ = true;
  cv_.notify_all();
  (void)wait(lock, deadline, [this] { return started() || !publishing_; }); // a push may make it
  return started() ? feeds_.session : nullptr;
}

std::uint64_t DataflowCombine::dropped() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dropped_ + (closed_ ? items_ : 0U);
}

std::string DataflowCombine::text(bool ended) {
  std::unique_lock<std::mutex> lock(mu_);
  if (ended) { // a frame on its way out is not left over, and its push ends soon: Feeds are closed
    cv_.wait_for(lock, std::chrono::seconds(1), [this] { return !publishing_; });
  }
  if (waiting_.empty()) {
    return {};
  }
  std::string frames;
  for (std::size_t j = 0; j < names_.size(); ++j) {
    const auto n = std::count_if(waiting_.begin(), waiting_.end(),
                                 [j](const Frame& frame) { return frame.items[j] != nullptr; });
    if (n != 0) {
      frames += (frames.empty() ? "" : " and ") + frames_text(static_cast<std::size_t>(n)) +
                " of " + quoted(names_[j]);
    }
  }
  if (ended) {
    return frames + " found no partner";
  }
  const Frame& oldest = waiting_.front();
  const std::size_t m = missing(oldest);
  return quoted(names_[m]) +
         (last_[m] ? (by_pts ? " has not given pts_ns " : " has not given frame ") +
                         std::to_string(oldest.key)
                   : " has given no item yet") +
         "; " + frames + (items_ == 1U ? " waits" : " wait");
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
