/**
 * @file
 * @ingroup graph_runtime
 * @brief Simple bounded blocking queue for graph runtime.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace simaai::neat::graph::runtime {

enum class QueueOffer { Enqueued, ReplacedOldest, Full, Closed };

struct QueueTimingEpoch {
  // Published once before active becomes true, then read only by queue workers.
  std::chrono::steady_clock::time_point start{};
  std::atomic<bool> active{false};
};

struct QueueResidenceWindow {
  static constexpr std::size_t kSampleCapacity = 4096;

  QueueResidenceWindow() {
    samples_ns.reserve(kSampleCapacity);
  }

  void observe(std::uint64_t ns) {
    min_ns = count == 0 ? ns : std::min(min_ns, ns);
    max_ns = std::max(max_ns, ns);
    ++count;
    total_ns += ns;
    if (samples_ns.size() < kSampleCapacity) {
      samples_ns.push_back(ns);
    }
  }

  std::uint64_t count = 0;
  std::uint64_t total_ns = 0;
  std::uint64_t min_ns = 0;
  std::uint64_t max_ns = 0;
  std::vector<std::uint64_t> samples_ns;
};

/**
 * @brief Thread-safe bounded blocking queue used by the runtime mailboxes.
 *
 * Supports blocking and non-blocking enqueue/dequeue with optional millisecond timeouts,
 * and a `close()` operation that wakes blocked waiters and refuses further pushes. A
 * capacity of `0` means unbounded.
 *
 * @tparam T Element type stored in the queue.
 *
 * @see StageMailbox
 * @ingroup graph
 */
template <class T> class BlockingQueue {
public:
  /**
   * @brief Lock-free snapshot of queue activity.
   *
   * `push_wait_ns` / `pop_wait_ns` include mutex acquisition plus condition-variable wait
   * time. For an uncontended queue this is close to enqueue/dequeue call overhead; when a
   * queue is full/empty it captures real backpressure/idle wait.
   */
  struct Stats {
    std::uint64_t push_count = 0;
    std::uint64_t pop_count = 0;
    std::uint64_t push_timeout_count = 0;
    std::uint64_t pop_timeout_count = 0;
    std::uint64_t push_closed_count = 0;
    std::uint64_t pop_closed_empty_count = 0;
    std::uint64_t push_wait_ns = 0;
    std::uint64_t pop_wait_ns = 0;
    std::uint64_t max_push_wait_ns = 0;
    std::uint64_t max_pop_wait_ns = 0;
    std::uint64_t residence_count = 0;
    std::uint64_t residence_ns = 0;
    std::uint64_t max_residence_ns = 0;
    std::size_t high_watermark = 0;
    std::size_t current_size = 0;
    std::size_t capacity = 0;
    bool closed = false;
    bool timing_enabled = false;
  };

  /// Construct a queue with the given capacity (0 = unbounded).
  explicit BlockingQueue(std::size_t capacity = 0) : capacity_(capacity) {}

  bool timing_enabled() const noexcept {
    return timing_attached_.load(std::memory_order_acquire);
  }

  void attach_timing(const std::shared_ptr<const QueueTimingEpoch>& epoch, bool collect_residence) {
    auto window = collect_residence ? std::make_unique<QueueResidenceWindow>() : nullptr;
    std::lock_guard<std::mutex> lock(mu_);
    timing_epoch_ = epoch;
    residence_window_.swap(window);
    timing_attached_.store(true, std::memory_order_release);
  }

  std::unique_ptr<QueueResidenceWindow> detach_timing(const QueueTimingEpoch& epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    if (timing_epoch_.get() != &epoch) {
      return {};
    }
    timing_epoch_.reset();
    timing_attached_.store(false, std::memory_order_release);
    return std::move(residence_window_);
  }

  std::uint64_t push_count() const noexcept {
    return push_count_.load(std::memory_order_relaxed);
  }

  std::uint64_t latest_drop_count() const noexcept {
    return latest_drop_count_.load(std::memory_order_relaxed);
  }

  /// Push `item` (copy). Blocks up to `timeout_ms` (or forever if -1). Returns false on
  /// close/timeout.
  bool push(const T& item, int timeout_ms = -1) {
    const bool timing = timing_enabled();
    const auto t0 =
        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::unique_lock<std::mutex> lock(mu_);
    if (closed_) {
      push_closed_count_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (capacity_ > 0) {
      if (timeout_ms < 0) {
        cv_not_full_.wait(lock, [&] { return closed_ || has_capacity_locked(); });
      } else if (!cv_not_full_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                        [&] { return closed_ || has_capacity_locked(); })) {
        record_push_wait(t0, timing);
        push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (closed_) {
        record_push_wait(t0, timing);
        push_closed_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (!has_capacity_locked()) {
        record_push_wait(t0, timing);
        push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    }
    record_push_wait(t0, timing);
    queue_.push_back(QueueEntry{item, enqueue_stamp_locked()});
    push_count_.fetch_add(1, std::memory_order_relaxed);
    update_high_watermark_locked();
    cv_not_empty_.notify_one();
    return true;
  }

  /// Push `item` (move). Blocks up to `timeout_ms` (or forever if -1). Returns false on
  /// close/timeout.
  bool push(T&& item, int timeout_ms = -1) {
    const bool timing = timing_enabled();
    const auto t0 =
        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::unique_lock<std::mutex> lock(mu_);
    if (closed_) {
      push_closed_count_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (capacity_ > 0) {
      if (timeout_ms < 0) {
        cv_not_full_.wait(lock, [&] { return closed_ || has_capacity_locked(); });
      } else if (!cv_not_full_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                        [&] { return closed_ || has_capacity_locked(); })) {
        record_push_wait(t0, timing);
        push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (closed_) {
        record_push_wait(t0, timing);
        push_closed_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (!has_capacity_locked()) {
        record_push_wait(t0, timing);
        push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    }
    record_push_wait(t0, timing);
    queue_.emplace_back(std::move(item), enqueue_stamp_locked());
    push_count_.fetch_add(1, std::memory_order_relaxed);
    update_high_watermark_locked();
    cv_not_empty_.notify_one();
    return true;
  }

  /// Push `item` (move) while periodically checking `cancel_requested`. The overall timeout
  /// retains the same meaning as `push()`; polling does not create multiple logical timeouts.
  template <class CancelPredicate>
  bool push_interruptible(T&& item, int timeout_ms, CancelPredicate&& cancel_requested,
                          int cancellation_poll_ms = 50) {
    const bool timing = timing_enabled();
    const auto t0 =
        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::unique_lock<std::mutex> lock(mu_);
    const auto poll =
        std::chrono::milliseconds(cancellation_poll_ms > 0 ? cancellation_poll_ms : 1);
    const auto deadline =
        timeout_ms < 0 ? std::chrono::steady_clock::time_point::max()
                       : std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const auto cancellation_requested_without_queue_lock = [&]() {
      lock.unlock();
      bool requested = false;
      try {
        requested = static_cast<bool>(cancel_requested());
      } catch (...) {
        lock.lock();
        throw;
      }
      lock.lock();
      return requested;
    };

    for (;;) {
      if (closed_) {
        record_push_wait(t0, timing);
        push_closed_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (cancellation_requested_without_queue_lock()) {
        record_push_wait(t0, timing);
        return false;
      }
      // The predicate may inspect or mutate this queue while the mutex is released.
      // Recheck all queue state after reacquiring it rather than assuming the prior
      // capacity/closed observations still hold.
      if (closed_) {
        record_push_wait(t0, timing);
        push_closed_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      if (has_capacity_locked()) {
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        record_push_wait(t0, timing);
        push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      auto wake_at = now + poll;
      if (wake_at > deadline) {
        wake_at = deadline;
      }
      cv_not_full_.wait_until(lock, wake_at, [&] { return closed_ || has_capacity_locked(); });
    }
    record_push_wait(t0, timing);
    queue_.emplace_back(std::move(item), enqueue_stamp_locked());
    push_count_.fetch_add(1, std::memory_order_relaxed);
    update_high_watermark_locked();
    cv_not_empty_.notify_one();
    return true;
  }

  /// Non-blocking copy push; returns false if closed or full.
  bool try_push(const T& item) {
    return offer_impl(item, nullptr) == QueueOffer::Enqueued;
  }

  /// Non-blocking move push; returns false if closed or full.
  bool try_push(T&& item) {
    return offer(std::move(item), nullptr) == QueueOffer::Enqueued;
  }

  /// Offer without waiting. If full, move the oldest queued item into `evicted` when supplied.
  QueueOffer offer(T&& item, std::optional<T>* evicted) {
    return offer_impl(std::move(item), evicted);
  }

  /// Keep the slot and its original timestamp until the consumer commits or restores the item.
  bool pop_with_restore_reservation(T& out, std::chrono::steady_clock::time_point& enqueue_time,
                                    int timeout_ms = -1) {
    return pop_impl(out, timeout_ms, &enqueue_time);
  }

  /// Closing prevents new pushes, not the return of an already admitted item.
  bool restore_reserved_front(T&& item, std::chrono::steady_clock::time_point enqueue_time) {
    std::lock_guard<std::mutex> lock(mu_);
    if (restore_reservations_ == 0)
      return false;
    // Emplacing allocates before the item is moved: if storing it throws, the consumer still holds
    // it.
    queue_.emplace_front(std::move(item), enqueue_time);
    update_high_watermark_locked();
    --restore_reservations_;
    // On a closed queue the item is the last one any waiter can get: wake them all, so the
    // waiters that do not get it see the end.
    if (closed_ && restore_reservations_ == 0) {
      cv_not_empty_.notify_all();
    } else {
      cv_not_empty_.notify_one();
    }
    return true;
  }

  /// Only a committed handoff ends the residence, even after multiple loan retries.
  bool release_restore_reservation(std::chrono::steady_clock::time_point enqueue_time) {
    std::lock_guard<std::mutex> lock(mu_);
    if (restore_reservations_ == 0)
      return false;
    --restore_reservations_;
    record_residence_locked(enqueue_time);
    cv_not_full_.notify_one();
    if (closed_ && restore_reservations_ == 0) {
      cv_not_empty_.notify_all();
    }
    return true;
  }

  /// Pop the next item into `out`. Blocks up to `timeout_ms` (or forever if -1). Returns false on
  /// timeout, or once the queue is closed, empty and has no reserved item that could come back.
  bool pop(T& out, int timeout_ms = -1) {
    return pop_impl(out, timeout_ms, nullptr);
  }

  /// Close the queue: wakes blocked threads and refuses further pushes.
  void close() {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
  }

  /// Returns true iff the queue has been closed.
  bool closed() const {
    std::lock_guard<std::mutex> lock(mu_);
    return closed_;
  }

  /// A reserved item may still be restored for the next consumer.
  bool drained() const {
    std::lock_guard<std::mutex> lock(mu_);
    return closed_ && effective_size_locked() == 0;
  }

  /// Current queue size.
  std::size_t size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_.size();
  }

  /// Return current queue telemetry.
  Stats stats() const {
    Stats s;
    s.push_count = push_count();
    s.pop_count = pop_count_.load(std::memory_order_relaxed);
    s.push_timeout_count = push_timeout_count_.load(std::memory_order_relaxed);
    s.pop_timeout_count = pop_timeout_count_.load(std::memory_order_relaxed);
    s.push_closed_count = push_closed_count_.load(std::memory_order_relaxed);
    s.pop_closed_empty_count = pop_closed_empty_count_.load(std::memory_order_relaxed);
    s.push_wait_ns = push_wait_ns_.load(std::memory_order_relaxed);
    s.pop_wait_ns = pop_wait_ns_.load(std::memory_order_relaxed);
    s.max_push_wait_ns = max_push_wait_ns_.load(std::memory_order_relaxed);
    s.max_pop_wait_ns = max_pop_wait_ns_.load(std::memory_order_relaxed);
    s.residence_count = residence_count_.load(std::memory_order_relaxed);
    s.residence_ns = residence_ns_.load(std::memory_order_relaxed);
    s.max_residence_ns = max_residence_ns_.load(std::memory_order_relaxed);
    s.high_watermark = high_watermark_.load(std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(mu_);
      s.current_size = effective_size_locked();
      s.capacity = capacity_;
      s.closed = closed_;
    }
    s.timing_enabled = timing_enabled();
    return s;
  }

protected:
  // A caller holding an interpreter lock must never wait for the queue mutex.
  template <typename Ready> bool try_pop_if(T& out, Ready ready) {
    std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
    if (!lock || queue_.empty() || !ready(queue_.front().value))
      return false;
    return pop_front_locked(out, nullptr);
  }

private:
  static std::uint64_t duration_ns_since(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - start)
                                          .count());
  }

  static void atomic_max(std::atomic<std::uint64_t>& dst, std::uint64_t value) {
    std::uint64_t cur = dst.load(std::memory_order_relaxed);
    while (cur < value && !dst.compare_exchange_weak(cur, value, std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
    }
  }

  static void atomic_max_size(std::atomic<std::size_t>& dst, std::size_t value) {
    std::size_t cur = dst.load(std::memory_order_relaxed);
    while (cur < value && !dst.compare_exchange_weak(cur, value, std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
    }
  }

  bool has_capacity_locked() const {
    return capacity_ == 0 || effective_size_locked() < capacity_;
  }

  std::size_t effective_size_locked() const {
    return queue_.size() + restore_reservations_;
  }

  template <class U> QueueOffer offer_impl(U&& item, std::optional<T>* evicted) {
    std::lock_guard<std::mutex> lock(mu_);
    if (closed_) {
      push_closed_count_.fetch_add(1, std::memory_order_relaxed);
      return QueueOffer::Closed;
    }
    if (has_capacity_locked()) {
      evicted = nullptr;
    } else if (!evicted || queue_.empty()) {
      if (evicted) // All slots are reserved, so Latest drops the incoming item.
        latest_drop_count_.fetch_add(1, std::memory_order_relaxed);
      push_timeout_count_.fetch_add(1, std::memory_order_relaxed);
      return QueueOffer::Full;
    }
    queue_.emplace_back(std::forward<U>(item), enqueue_stamp_locked());
    if (evicted) {
      // Only the move overload requests eviction. The copy overload also supports copy-only T.
      evicted->emplace(std::forward<U>(queue_.front().value));
      queue_.pop_front();
      latest_drop_count_.fetch_add(1, std::memory_order_relaxed);
    }
    push_count_.fetch_add(1, std::memory_order_relaxed);
    update_high_watermark_locked();
    cv_not_empty_.notify_one();
    return evicted ? QueueOffer::ReplacedOldest : QueueOffer::Enqueued;
  }

  bool pop_impl(T& out, int timeout_ms, std::chrono::steady_clock::time_point* reserved_stamp) {
    const bool timing = timing_enabled();
    const auto t0 =
        timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::unique_lock<std::mutex> lock(mu_);
    // A closed queue still waits for a reserved item, which its consumer may put back.
    const auto ready = [&] { return !queue_.empty() || (closed_ && restore_reservations_ == 0); };
    if (timeout_ms < 0) {
      cv_not_empty_.wait(lock, ready);
    } else if (timeout_ms > 0 && !ready()) {
      cv_not_empty_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready);
    }
    record_pop_wait(t0, timing);
    if (queue_.empty()) {
      if (closed_) {
        pop_closed_empty_count_.fetch_add(1, std::memory_order_relaxed);
      } else {
        pop_timeout_count_.fetch_add(1, std::memory_order_relaxed);
      }
      return false;
    }
    return pop_front_locked(out, reserved_stamp);
  }

  bool pop_front_locked(T& out, std::chrono::steady_clock::time_point* reserved_stamp) {
    QueueEntry entry = std::move(queue_.front());
    queue_.pop_front();
    if (reserved_stamp) {
      ++restore_reservations_;
      *reserved_stamp = entry.enqueue_time;
    } else {
      record_residence_locked(entry.enqueue_time);
      cv_not_full_.notify_one();
    }
    out = std::move(entry.value);
    pop_count_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  void record_push_wait(std::chrono::steady_clock::time_point start, bool enabled) const {
    if (!enabled) {
      return;
    }
    const std::uint64_t ns = duration_ns_since(start);
    push_wait_ns_.fetch_add(ns, std::memory_order_relaxed);
    atomic_max(max_push_wait_ns_, ns);
  }

  void record_pop_wait(std::chrono::steady_clock::time_point start, bool enabled) const {
    if (!enabled) {
      return;
    }
    const std::uint64_t ns = duration_ns_since(start);
    pop_wait_ns_.fetch_add(ns, std::memory_order_relaxed);
    atomic_max(max_pop_wait_ns_, ns);
  }

  bool epoch_active_locked() const noexcept {
    return timing_epoch_ && timing_epoch_->active.load(std::memory_order_acquire);
  }

  std::chrono::steady_clock::time_point enqueue_stamp_locked() const {
    return epoch_active_locked() ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
  }

  void record_residence_locked(std::chrono::steady_clock::time_point enqueue_time) {
    if (enqueue_time == std::chrono::steady_clock::time_point{} || !epoch_active_locked()) {
      return;
    }
    const std::uint64_t ns = duration_ns_since(enqueue_time);
    residence_count_.fetch_add(1, std::memory_order_relaxed);
    residence_ns_.fetch_add(ns, std::memory_order_relaxed);
    atomic_max(max_residence_ns_, ns);
    // Closing the epoch does not take this mutex and may race the clock read.
    if (residence_window_ && enqueue_time >= timing_epoch_->start && epoch_active_locked()) {
      residence_window_->observe(ns);
    }
  }

  void update_high_watermark_locked() const {
    atomic_max_size(high_watermark_, queue_.size());
  }

  mutable std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  struct QueueEntry {
    T value;
    std::chrono::steady_clock::time_point enqueue_time;
  };

  std::deque<QueueEntry> queue_;
  std::size_t capacity_ = 0;
  std::size_t restore_reservations_ = 0;
  bool closed_ = false;
  mutable std::atomic<std::uint64_t> push_count_{0};
  std::atomic<std::uint64_t> latest_drop_count_{0};
  mutable std::atomic<std::uint64_t> pop_count_{0};
  mutable std::atomic<std::uint64_t> push_timeout_count_{0};
  mutable std::atomic<std::uint64_t> pop_timeout_count_{0};
  mutable std::atomic<std::uint64_t> push_closed_count_{0};
  mutable std::atomic<std::uint64_t> pop_closed_empty_count_{0};
  mutable std::atomic<std::uint64_t> push_wait_ns_{0};
  mutable std::atomic<std::uint64_t> pop_wait_ns_{0};
  mutable std::atomic<std::uint64_t> max_push_wait_ns_{0};
  mutable std::atomic<std::uint64_t> max_pop_wait_ns_{0};
  mutable std::atomic<std::uint64_t> residence_count_{0};
  mutable std::atomic<std::uint64_t> residence_ns_{0};
  mutable std::atomic<std::uint64_t> max_residence_ns_{0};
  mutable std::atomic<std::size_t> high_watermark_{0};
  std::atomic<bool> timing_attached_{false};
  std::shared_ptr<const QueueTimingEpoch> timing_epoch_;
  std::unique_ptr<QueueResidenceWindow> residence_window_;
};

} // namespace simaai::neat::graph::runtime
