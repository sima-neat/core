#pragma once

#include "RunCore.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorUtil.h"

#include <functional>

namespace simaai::neat {

namespace run_internal {

inline constexpr char kInputClosedMessage[] = "Run::push: input is closed";

void validate_image_inputs(const std::vector<cv::Mat>& inputs, const char* where);
void validate_original_images(const Run& run, const std::vector<cv::Mat>& inputs,
                              const char* where);

// Lets a binding end a blocking pull or push on this thread: `check` runs between wait slices and
// throws to end the wait. It must not throw a std::exception, which Graph::run() retries.
using TryFinishPull = std::function<bool()>;
class WaitInterruptScope {
public:
  explicit WaitInterruptScope(void (*check)());
  WaitInterruptScope(void* context, void (*check)(void*, const TryFinishPull&));
  ~WaitInterruptScope();
  WaitInterruptScope(const WaitInterruptScope&) = delete;
  WaitInterruptScope& operator=(const WaitInterruptScope&) = delete;

private:
  friend void check_pull_interrupt(const TryFinishPull&);
  WaitInterruptScope* previous_;
  void (*check_)() = nullptr;
  void* context_ = nullptr;
  void (*check_pull_)(void*, const TryFinishPull&) = nullptr;
};

inline constexpr std::chrono::milliseconds kWaitInterruptSlice{200};
// True while this thread has an interrupt check. Only then is a blocking wait split into
// kWaitInterruptSlice waits; otherwise it waits once for the caller's timeout.
bool wait_interrupt_active();
// A binding can keep its interpreter lock if a single result is ready without waiting.
void check_pull_interrupt(const TryFinishPull& try_finish);
void check_wait_interrupt();
void check_wait_interrupt(std::unique_lock<std::mutex>& lock);

RunStats stats(const Run& run);
InputStreamStats input_stats(const Run& run);
RunDiagSnapshot diag_snapshot(const Run& run);
PowerSummary power_summary(const Run& run);

template <typename T> inline bool queue_full(const std::deque<T>& q, int max) {
  return max > 0 && static_cast<int>(q.size()) >= max;
}

inline int parse_num_buffers_for(const std::string& pipeline, const std::string& plugin) {
  const std::string key = "num-buffers=";
  size_t pos = 0;
  while ((pos = pipeline.find(plugin, pos)) != std::string::npos) {
    size_t nb = pipeline.find(key, pos);
    if (nb == std::string::npos) {
      pos += plugin.size();
      continue;
    }
    nb += key.size();
    size_t end = nb;
    while (end < pipeline.size() && std::isdigit(static_cast<unsigned char>(pipeline[end]))) {
      ++end;
    }
    if (end > nb) {
      return std::atoi(pipeline.substr(nb, end - nb).c_str());
    }
    pos = end;
  }
  return 0;
}

inline int parse_queue2_depth(const std::string& pipeline) {
  const std::string key = "queue2";
  const std::string depth_key = "max-size-buffers=";
  size_t pos = 0;
  while ((pos = pipeline.find(key, pos)) != std::string::npos) {
    size_t depth_pos = pipeline.find(depth_key, pos);
    if (depth_pos == std::string::npos) {
      pos += key.size();
      continue;
    }
    depth_pos += depth_key.size();
    size_t end = depth_pos;
    while (end < pipeline.size() && std::isdigit(static_cast<unsigned char>(pipeline[end]))) {
      ++end;
    }
    if (end > depth_pos) {
      return std::atoi(pipeline.substr(depth_pos, end - depth_pos).c_str());
    }
    pos = end;
  }
  return 0;
}

inline bool tensor_is_zero_copy(const simaai::neat::Tensor& t) {
  return t.storage && t.storage->kind == simaai::neat::StorageKind::GstSample;
}

inline int zero_copy_backpressure_cap() {
  const char* env = std::getenv("SIMA_GRAPH_ZERO_COPY_BACKPRESSURE_CAP");
  if (env && *env)
    return std::max(0, std::atoi(env));
  env = std::getenv("SIMA_GRAPH_ZERO_COPY_MAX_INFLIGHT");
  if (env && *env)
    return std::max(0, std::atoi(env));
  // Tensor creators can now place input directly in device-visible GstSample
  // storage.  Do not silently clone those tensors back to CPU under queue
  // pressure; lifetime must be owned by the caller/ring instead.
  return 0;
}

inline void force_copy_tensor_if_zero_copy(simaai::neat::Tensor& t) {
  if (!tensor_is_zero_copy(t))
    return;
  t = t.clone();
  t.read_only = false;
}

inline void force_copy_sample_if_zero_copy(Sample& sample) {
  if (sample.kind == SampleKind::TensorSet) {
    for (auto& tensor : sample.tensors) {
      force_copy_tensor_if_zero_copy(tensor);
    }
    sample.owned = true;
    return;
  }
  if (!sample_is_multi_output(sample))
    return;
  for (auto& field : sample.fields) {
    force_copy_sample_if_zero_copy(field);
  }
  sample.owned = true;
}

inline bool sample_has_zero_copy_tensor(const Sample& sample) {
  if (sample.kind == SampleKind::TensorSet) {
    for (const auto& tensor : sample.tensors) {
      if (tensor_is_zero_copy(tensor))
        return true;
    }
    return false;
  }
  if (!sample_is_multi_output(sample))
    return false;
  for (const auto& field : sample.fields) {
    if (sample_has_zero_copy_tensor(field))
      return true;
  }
  return false;
}

// Sample::owned only says no Run lends the buffer; an app-wrapped pool buffer or a device tensor
// carries it too. Owned output promises an independent system-memory copy, so check every
// GStreamer-backed leaf for a copy that Owned output already made.
inline bool sample_needs_owned_copy(const Sample& sample) {
  const auto needs_copy = [](const simaai::neat::Tensor& tensor) {
    return tensor_is_zero_copy(tensor) && !pipeline_internal::tensor_is_owned_copy(tensor);
  };
  if (sample.tensor && needs_copy(*sample.tensor))
    return true;
  return std::any_of(sample.tensors.begin(), sample.tensors.end(), needs_copy) ||
         std::any_of(sample.fields.begin(), sample.fields.end(), sample_needs_owned_copy);
}

inline void maybe_force_copy_for_backpressure(Sample& sample, std::size_t qsize, const char* where,
                                              bool debug_enabled) {
  if (!sample_has_zero_copy_tensor(sample) || pipeline_internal::sample_has_dmabuf_memory(sample))
    return;
  const int cap = zero_copy_backpressure_cap();
  if (cap <= 0 || qsize < static_cast<std::size_t>(cap))
    return;
  force_copy_sample_if_zero_copy(sample);
  if (debug_enabled) {
    std::fprintf(stderr,
                 "[PIPELINE] zero_copy_backpressure where=%s qsize=%zu cap=%d stream_id=%s\n",
                 where ? where : "queue", qsize, cap, sample.stream_id.c_str());
  }
}

inline void maybe_force_copy_for_backpressure(simaai::neat::Tensor& tensor, std::size_t qsize,
                                              const char* where, bool debug_enabled) {
  if (!tensor_is_zero_copy(tensor) || pipeline_internal::tensor_has_dmabuf_memory(tensor))
    return;
  const int cap = zero_copy_backpressure_cap();
  if (cap <= 0 || qsize < static_cast<std::size_t>(cap))
    return;
  force_copy_tensor_if_zero_copy(tensor);
  if (debug_enabled) {
    std::fprintf(stderr, "[PIPELINE] zero_copy_backpressure where=%s qsize=%zu cap=%d\n",
                 where ? where : "queue", qsize, cap);
  }
}

} // namespace run_internal

} // namespace simaai::neat
