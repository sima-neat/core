#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "pipeline/internal/InputDropReport.h"

#include "pipeline/internal/InputStreamUtil.h"

#include <cstdio>
#include <exception>
#include <utility>

namespace simaai::neat::pipeline_internal {

InputDropInfo describe_dropped_input(SampleKind kind, const char* reason,
                                     std::string_view default_name) noexcept {
  InputDropInfo info;
  info.kind = kind;
  try {
    info.reason = reason;
    info.stream_id = default_name;
    info.port_name = default_name;
  } catch (...) {
    // Out of memory: the record keeps the fields assigned so far.
  }
  return info;
}

InputDropInfo describe_dropped_input(const Sample& dropped, const char* reason,
                                     std::string_view default_name) noexcept {
  InputDropInfo info = describe_dropped_input(dropped.kind, reason, default_name);
  info.frame_id = dropped.frame_id;
  try {
    if (!dropped.stream_id.empty())
      info.stream_id = dropped.stream_id;
    if (!dropped.port_name.empty())
      info.port_name = dropped.port_name;
    // The media description comes from metadata only; the payload is never mapped or copied.
    auto spec = derive_sample_spec_or_error(dropped);
    if (spec) {
      info.width = spec.value().width;
      info.height = spec.value().height;
      info.depth = spec.value().depth;
      info.media_type = std::move(spec.value().media_type);
      info.format = std::move(spec.value().format);
    }
  } catch (...) {
    // The description is best effort; the drop itself is still reported.
  }
  return info;
}

void InputDropRecords::reserve_one() {
  if (first_ && more_.size() == more_.capacity())
    more_.reserve(more_.empty() ? 4 : 2 * more_.size());
}

void InputDropRecords::add(InputDropInfo&& info) noexcept {
  if (!first_)
    first_.emplace(std::move(info));
  else if (more_.size() < more_.capacity())
    more_.push_back(std::move(info));
}

void InputDropRecords::report(const InputDropCallback& callback) noexcept {
  if (!first_)
    return;
  report_input_drop(callback, *first_);
  for (const auto& info : more_)
    report_input_drop(callback, info);
  first_.reset();
  more_.clear();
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
