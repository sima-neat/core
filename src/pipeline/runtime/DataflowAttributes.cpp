// The attributes of the items on their way through a Run of the Dataflow backend
// (DataflowAttributes.h).
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowAttributes.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace simaai::neat::runtime {

namespace {

// A key: the lowest number, plus the Input's index above the item's ordinal in that Input.
constexpr std::int64_t kFirst = std::numeric_limits<std::int64_t>::min();
constexpr int kOrdinalBits = 44;

std::int64_t ordinal_of(std::int64_t key) noexcept {
  return (key - kFirst) & ((std::int64_t{1} << kOrdinalBits) - 1);
}

} // namespace

DataflowAttributes::Facts DataflowAttributes::Facts::of(const Sample& pushed,
                                                        const SampleAttributes& attributes,
                                                        bool shared) {
  Facts facts{.attributes = attributes,
              .dts_ns = pushed.dts_ns,
              .duration_ns = pushed.duration_ns,
              .shared = shared};
  if (shared) {
    facts.caps_string = pushed.caps_string;
    facts.output_index = pushed.output_index;
    facts.logical_output_index = pushed.logical_output_index;
  }
  return facts;
}

bool DataflowAttributes::Facts::empty() const noexcept {
  return attributes.empty() && dts_ns < 0 && duration_ns < 0 && caps_string.empty() &&
         output_index < 0 && logical_output_index < 0;
}

void DataflowAttributes::Facts::give(Sample& pulled) const {
  pulled.attributes = attributes;
  pulled.dts_ns = dts_ns;
  pulled.duration_ns = duration_ns;
  if (shared) {
    pulled.caps_string = caps_string;
    pulled.output_index = output_index;
    pulled.logical_output_index = logical_output_index;
  }
}

DataflowAttributes::Input& DataflowAttributes::input_of(std::int64_t key) noexcept {
  return inputs_[static_cast<std::size_t>((key - kFirst) >> kOrdinalBits)];
}

void DataflowAttributes::add_reader(std::size_t input, Reader reader) {
  inputs_[input].readers.emplace_back(reader, 0);
}

std::int64_t DataflowAttributes::keep(std::size_t input, Facts facts, std::int64_t frame_id) {
  Input& in = inputs_[input];
  std::lock_guard<std::mutex> lock(in.mu);
  if (in.entries.size() >= kMost) {
    in.entries.erase(std::next(in.entries.begin(), kMost / 4),
                     std::next(in.entries.begin(), kMost / 4 * 3));
  }
  in.entries.emplace_hint(in.entries.end(), in.ordinal + 1, Entry{std::move(facts), frame_id});
  ++in.ordinal;
  return kFirst + (static_cast<std::int64_t>(input) << kOrdinalBits) + in.ordinal;
}

void DataflowAttributes::forget(std::int64_t key) noexcept {
  Input& in = input_of(key);
  std::lock_guard<std::mutex> lock(in.mu);
  in.entries.erase(ordinal_of(key));
}

bool DataflowAttributes::find(std::int64_t key, Reader reader, std::int64_t& frame_id,
                              Sample* pulled) {
  Input& in = input_of(key);
  const std::int64_t ordinal = ordinal_of(key);
  std::lock_guard<std::mutex> lock(in.mu);
  const auto entry = in.entries.find(ordinal);
  const bool found = entry != in.entries.end();
  if (found) {
    frame_id = entry->second.frame_id;
    if (pulled) {
      entry->second.facts.give(*pulled);
    }
  }
  std::int64_t all_gave = ordinal;
  for (auto& [known, last] : in.readers) {
    if (known == reader) {
      last = std::max(last, ordinal);
    }
    all_gave = std::min(all_gave, last);
  }
  in.entries.erase(in.entries.begin(), in.entries.lower_bound(all_gave - kLate));
  return found;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
