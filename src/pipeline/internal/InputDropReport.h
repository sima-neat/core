#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/Run.h"

#include <functional>
#include <string_view>
#include <vector>

namespace simaai::neat::pipeline_internal {

using InputDropCallback = std::function<void(const InputDropInfo&)>;

// The `on_input_drop` records of one push call. Admission adds a record for each input it
// drops; the caller reports them after the whole call has finished admitting, so application
// code never runs under a runtime lock or between two admissions of the same call.
class InputDropRecords {
public:
  // Makes room for one more record. Call it before an admission that may drop an input, so
  // that recording the drop afterwards cannot fail.
  void reserve_one();
  // Records a dropped Sample with its own kind and identity. `default_name` fills an empty
  // stream_id or port_name. Never throws: a field that cannot be filled stays unknown.
  void add(const Sample& dropped, const char* reason, std::string_view default_name) noexcept;
  // Records a dropped input that is not a Sample. Returns the record so the caller can describe
  // the payload, or null when no room was reserved.
  InputDropInfo* add(SampleKind kind, const char* reason, std::string_view default_name) noexcept;
  bool empty() const noexcept {
    return records_.empty();
  }
  // Calls `callback` once per record, in admission order, and clears the records.
  void report(const InputDropCallback& callback) noexcept;

private:
  std::vector<InputDropInfo> records_;
};

// Fills the media description of `info` from the metadata of `sample`, without mapping or
// copying its payload. Leaves fields it cannot derive unknown.
void describe_dropped_sample(InputDropInfo& info, const Sample& sample) noexcept;

// Calls the application callback. An exception it throws is reported on stderr and does not
// change the admission that dropped the input.
void report_input_drop(const InputDropCallback& callback, const InputDropInfo& info) noexcept;

} // namespace simaai::neat::pipeline_internal
