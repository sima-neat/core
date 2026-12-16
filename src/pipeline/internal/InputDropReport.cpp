#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "pipeline/internal/InputDropReport.h"

#include "pipeline/internal/InputStreamUtil.h"

#include <cstdio>
#include <exception>

namespace simaai::neat::pipeline_internal {

void InputDropRecords::reserve_one() {
  if (records_.size() == records_.capacity())
    records_.reserve(records_.empty() ? 4 : 2 * records_.size());
}

InputDropInfo* InputDropRecords::add(SampleKind kind, const char* reason,
                                     std::string_view default_name) noexcept {
  if (records_.size() == records_.capacity())
    return nullptr;
  InputDropInfo& info = records_.emplace_back();
  info.kind = kind;
  try {
    info.reason = reason;
    info.stream_id = default_name;
    info.port_name = default_name;
  } catch (...) {
    // Out of memory: the record keeps the fields assigned so far.
  }
  return &info;
}

void InputDropRecords::add(const Sample& dropped, const char* reason,
                           std::string_view default_name) noexcept {
  InputDropInfo* info = add(dropped.kind, reason, default_name);
  if (!info)
    return;
  info->frame_id = dropped.frame_id;
  try {
    if (!dropped.stream_id.empty())
      info->stream_id = dropped.stream_id;
    if (!dropped.port_name.empty())
      info->port_name = dropped.port_name;
  } catch (...) {
  }
  describe_dropped_sample(*info, dropped);
}

void InputDropRecords::report(const InputDropCallback& callback) noexcept {
  for (const auto& info : records_)
    report_input_drop(callback, info);
  records_.clear();
}

void describe_dropped_sample(InputDropInfo& info, const Sample& sample) noexcept {
  try {
    auto spec = derive_sample_spec_or_error(sample);
    if (!spec)
      return;
    info.width = spec.value().width;
    info.height = spec.value().height;
    info.depth = spec.value().depth;
    info.media_type = std::move(spec.value().media_type);
    info.format = std::move(spec.value().format);
  } catch (...) {
    // The payload description is best effort; the drop itself is still reported.
  }
}

void report_input_drop(const InputDropCallback& callback, const InputDropInfo& info) noexcept {
  if (!callback)
    return;
  try {
    callback(info);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[PIPELINE] on_input_drop callback threw (reason=%s): %s\n",
                 info.reason.c_str(), e.what());
  } catch (...) {
    std::fprintf(stderr, "[PIPELINE] on_input_drop callback threw (reason=%s)\n",
                 info.reason.c_str());
  }
}

} // namespace simaai::neat::pipeline_internal
