#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// Sample::attributes, and the other facts of a pushed Sample that a pull gives back (Facts), on the
// Dataflow backend. The runtime's messages carry words of a fixed size, not strings, so a Run keeps
// a pushed item's facts here, and the item carries their key:
//
//   push(Sample) ─ keep() ─> entry {facts, frame_id}  <─ find() ─ pull(int, Sample&)
//                    └ key ─> Stamp::frame_id ─> every operator ─> the pulled message ┘
//
// The key takes the place of the item's frame_id, which the pull puts back. It is below -1, which
// no push proposes (a negative frame_id says "none"), and is used once: an item finds its own entry
// or none, never another item's.
//
// An item can be dropped where the push does not see it, and an old one can outlive many newer
// ones. But an Output gives an Input's items in the order of their pushes: an entry goes once every
// Output that the Input feeds (every reader) has given an item pushed kLate items later. Where a
// reader gives nothing while the policy drops, an Input keeps kMost entries: then the middle half
// goes, since what still waits is the oldest (it filled the queues first) or the newest.

#include "pipeline/GraphOptions.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

class DataflowAttributes {
public:
  static constexpr std::size_t kMost = 16384;
  /// Threads that pull one Output at once may ask for their items out of order.
  static constexpr std::int64_t kLate = 64;

  /// What gives an Input's items: an Output, and of a match one of its branches.
  struct Reader {
    std::size_t output = 0;
    std::size_t branch = 0;
    bool operator==(const Reader&) const = default;
  };

  /// What an item brought besides its identity and its tensors: what a GStreamer buffer carries,
  /// and where GStreamer hands on the pushed Sample itself (`shared`: its Input feeds more than one
  /// Output, or a match), what that Sample says of an output.
  struct Facts {
    SampleAttributes attributes;
    std::int64_t dts_ns = -1;
    std::int64_t duration_ns = -1;
    bool shared = false;
    std::string caps_string;
    int output_index = -1;
    int logical_output_index = -1;

    static Facts of(const Sample& pushed, const SampleAttributes& attributes, bool shared);
    bool empty() const noexcept;
    void give(Sample& pulled) const;
  };

  explicit DataflowAttributes(std::size_t inputs) : inputs_(inputs) {}

  static bool is_key(std::int64_t frame_id) noexcept {
    return frame_id < -1;
  }

  /// `reader` gives items of `input`. Before the first push.
  void add_reader(std::size_t input, Reader reader);

  /// Before the publish: the key for the item's frame_id. `frame_id`: what a pull gives.
  std::int64_t keep(std::size_t input, Facts facts, std::int64_t frame_id);
  /// The push of `key` was refused.
  void forget(std::int64_t key) noexcept;

  /// `reader` has pulled the item `key`: its frame_id, and its facts into `pulled` unless that is
  /// null. False: the entry is gone.
  bool find(std::int64_t key, Reader reader, std::int64_t& frame_id, Sample* pulled);

private:
  struct Entry {
    Facts facts;
    std::int64_t frame_id = -1;
  };
  struct Input {
    std::mutex mu;
    std::int64_t ordinal = 0;                             ///< of the last item kept
    std::map<std::int64_t, Entry> entries;                ///< by ordinal
    std::vector<std::pair<Reader, std::int64_t>> readers; ///< and the newest ordinal each gave
  };
  Input& input_of(std::int64_t key) noexcept;

  std::vector<Input> inputs_;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
