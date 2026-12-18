#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include <atomic>
#include <cstdint>
#include <memory>

namespace simaai::neat::pipeline_internal {

class HolderLoanGate {
public:
  explicit HolderLoanGate(int credit_limit = 0) : credit_limit_(credit_limit) {}

  void configure(int credit_limit) noexcept {
    credit_limit_.store(credit_limit, std::memory_order_relaxed);
  }

  // Raises the limit to `credit_limit` and never lowers it, so pulls that grow the limit from
  // several threads at once all end at the largest value any of them needed.
  void raise_credit_limit(int credit_limit) noexcept {
    int cur = credit_limit_.load(std::memory_order_relaxed);
    while (cur < credit_limit &&
           !credit_limit_.compare_exchange_weak(cur, credit_limit, std::memory_order_relaxed)) {
    }
  }

  bool enabled() const noexcept {
    return credit_limit_.load(std::memory_order_relaxed) > 0;
  }

  // Takes `count` credits together or none, so one admission never holds part of its credits.
  bool try_acquire(int count = 1) noexcept {
    const int limit = credit_limit_.load(std::memory_order_relaxed);
    if (limit <= 0) {
      return true;
    }
    int cur = inflight_.load(std::memory_order_relaxed);
    while (count <= limit - cur) {
      if (inflight_.compare_exchange_weak(cur, cur + count, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        return true;
      }
    }
    skipped_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  void release() noexcept {
    int cur = inflight_.load(std::memory_order_relaxed);
    while (cur > 0) {
      if (inflight_.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        released_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    overrelease_.fetch_add(1, std::memory_order_relaxed);
  }

  int credit_limit() const noexcept {
    return credit_limit_.load(std::memory_order_relaxed);
  }
  int inflight() const noexcept {
    return inflight_.load(std::memory_order_relaxed);
  }
  std::uint64_t skipped() const noexcept {
    return skipped_.load(std::memory_order_relaxed);
  }
  std::uint64_t released() const noexcept {
    return released_.load(std::memory_order_relaxed);
  }
  std::uint64_t overrelease() const noexcept {
    return overrelease_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<int> credit_limit_{0};
  std::atomic<int> inflight_{0};
  std::atomic<std::uint64_t> skipped_{0};
  std::atomic<std::uint64_t> released_{0};
  std::atomic<std::uint64_t> overrelease_{0};
};

using HolderLoanGatePtr = std::shared_ptr<HolderLoanGate>;

} // namespace simaai::neat::pipeline_internal
