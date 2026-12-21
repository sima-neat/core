#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/Run.h"

#include <functional>
#include <optional>
#include <string_view>
#include <vector>

namespace simaai::neat::pipeline_internal {

using InputDropCallback = std::function<void(const InputDropInfo&)>;

// Describes a dropped Sample with its own kind and identity. `default_name` fills an empty
// stream_id or port_name, and a nonempty `port` replaces the port_name of a Sample an input route
// rebuilt. Never throws: a field that cannot be filled (out of memory, or a payload whose spec
// cannot be derived) stays unknown.
InputDropInfo describe_dropped_input(const Sample& dropped, const char* reason,
                                     std::string_view default_name,
                                     std::string_view port = {}) noexcept;
// Copies the dropped Sample's kind, frame_id, stream_id and port_name into `info`; an empty
// stream_id or port_name becomes `default_name`. Never throws: a field that cannot be copied
// stays empty, and the other fields are still filled.
void copy_dropped_identity(InputDropInfo& info, const Sample& dropped,
                           std::string_view default_name) noexcept;
// Describes a dropped input that is not a Sample; the caller fills its media description.
InputDropInfo describe_dropped_input(SampleKind kind, const char* reason,
                                     std::string_view default_name) noexcept;

// The `on_input_drop` records of one push call. Admission adds a record for each input it
// drops; the caller reports them after the call's last admission attempt, so application
// code never runs under a runtime lock or between two admissions of the same call.
class InputDropRecords {
public:
  // Makes room for one more record. Call it before an admission that may drop an input, so
  // that recording the drop afterwards cannot fail. Allocates only once a record is held: the
  // first admission of a call never allocates here, and a later one may, even if it drops
  // nothing.
  void reserve_one();
  // Keeps `info` if there is room for it, and otherwise skips it. Never throws.
  void add(InputDropInfo&& info) noexcept;
  bool empty() const noexcept {
    return !first_.has_value();
  }
  // Calls `callback` once per record, in admission order, and clears the records.
  void report(const InputDropCallback& callback) noexcept;

private:
  // The first record is stored inline, so a call that drops nothing, or a call with one input,
  // allocates no record storage. The record's own strings can still allocate.
  std::optional<InputDropInfo> first_;
  std::vector<InputDropInfo> more_;
};

// Calls the application callback. An exception it throws is reported on stderr and does not
// change the admission that dropped the input.
void report_input_drop(const InputDropCallback& callback, const InputDropInfo& info) noexcept;

} // namespace simaai::neat::pipeline_internal
