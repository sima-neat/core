#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "pipeline/internal/InputDropReport.h"

#include "pipeline/internal/InputStreamUtil.h"

#include <cstdio>
#include <exception>
#include <string>
#include <utility>

namespace simaai::neat::pipeline_internal {

namespace {

// Assigns one field. Out of memory, the field stays unknown and the others are still filled.
void fill(std::string& field, std::string_view value) noexcept {
  try {
    field = value;
  } catch (...) {
  }
}

} // namespace

void copy_dropped_identity(InputDropInfo& info, const Sample& dropped,
                           std::string_view default_name) noexcept {
  info.kind = dropped.kind;
  info.frame_id = dropped.frame_id;
  // Each identity field is either the Sample's own or the default, never a mix after a failure.
  fill(info.stream_id, dropped.stream_id.empty() ? default_name : dropped.stream_id);
  fill(info.port_name, dropped.port_name.empty() ? default_name : dropped.port_name);
}

InputDropInfo describe_dropped_input(SampleKind kind, const char* reason,
                                     std::string_view default_name) noexcept {
  InputDropInfo info;
  info.kind = kind;
  fill(info.reason, reason);
  fill(info.stream_id, default_name);
  fill(info.port_name, default_name);
  return info;
}

InputDropInfo describe_dropped_input(const Sample& dropped, const char* reason,
                                     std::string_view default_name,
                                     std::string_view port) noexcept {
  InputDropInfo info;
  copy_dropped_identity(info, dropped, default_name);
  if (!port.empty()) {
    info.port_name.clear(); // Unknown, not the rebuilt Sample's port, if the copy fails.
    fill(info.port_name, port);
  }
  fill(info.reason, reason);
  try {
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
