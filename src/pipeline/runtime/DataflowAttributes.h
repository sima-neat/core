#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// What a pushed item says beside its bytes and that the runtime's messages have no room for, on the
// Dataflow backend: Sample::attributes, the other facts of a Sample that a pull gives back, a
// tensor's Semantic::preprocess, and its other facts where they are not those its Input is bound
// to. A message carries words of a fixed size, neither strings nor
// structures, so a Run keeps an Item here, and the message carries its key:
//
//   push ─ Item::of(), keep() ─> Item {frame_id, attributes, ..}  <─ find(), give() ─ pull
//                    └ key ─> Stamp::frame_id ─> every operator ─> the pulled message ┘
//
// The key takes the place of the item's frame_id, which the pull puts back. It is below -1, which
// no push proposes (a negative frame_id says "none"), and is used once: an item finds its own entry
// or none, never another item's.
//
// An item can be dropped where the push does not see it, and an old one can outlive many newer
// ones. But an Output gives an Input's items in the order of their pushes: an entry goes once every
// Output that the Input feeds (every reader) has given an item pushed kLate items later. Where a
// reader gives nothing while the policy drops, an Input keeps kMost entries, and as many more as
// the graph's Queue nodes hold: then the middle half goes, since what still waits is the oldest (it
// filled the queues first) or the newest.

#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowDecodeGeometry; // DataflowDecodeGeometry.h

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

  /// What an item brought besides its identity and its bytes: what a GStreamer buffer carries, and
  /// where GStreamer hands on the pushed Sample itself (`shared`: its Input feeds more than one
  /// Output, or a match), what that Sample says of an output.
  struct Item {
    std::int64_t frame_id = -1; ///< what a pull gives
    SampleAttributes attributes;
    std::int64_t dts_ns = -1;
    std::int64_t duration_ns = -1;
    /// Its numbers, where the message does not carry them (DataflowInputPort::numbers_apart); -1:
    /// not pushed, the message's count holds.
    std::int64_t input_seq = -1;
    std::int64_t orig_input_seq = -1;
    bool shared = false;
    std::string caps_string;
    int output_index = -1;
    int logical_output_index = -1;
    /// Pushed as a Sample of kind Tensor into an Input that feeds several Outputs: a pulled Sample
    /// is one too, on GStreamer because it is the pushed one.
    bool in_tensor = false;
    /// For the results of a route that has no image stage: those facts are the stage's own. Of the
    /// first tensor that has some, for all, as on GStreamer. Null: none has.
    std::shared_ptr<const PreprocessRuntimeMeta> preprocess;
    /// The geometry that the message's word names, which its decode asks for.
    std::shared_ptr<const DataflowDecodeGeometry> geometry;

    /// What each tensor says of itself, for a pull of the tensors themselves; not of what a stage
    /// made of them. Null: what their Input is bound to.
    struct Own {
      TensorLayout layout = TensorLayout::Unknown;
      std::vector<TensorAxisSemantic> axis_semantics;
      Semantic semantic; ///< without its preprocess, above
    };
    std::shared_ptr<const std::vector<Own>> own;

    /// Of `tensors`, pushed as `pushed` or (null) as a TensorList; `own`: with what they say of
    /// themselves; `numbers`: with the Sample's. Empty: nothing to keep. The caller gives it the
    /// frame_id: to ask for the next one of the process takes it, so only for an item that is kept.
    static std::optional<Item> of(std::span<const Tensor> tensors, const Sample* pushed,
                                  bool shared, bool own, bool numbers);
    /// With `geometry`, whose word the message carries in the place of `number` (-1: none).
    static void hold(std::optional<Item>& item,
                     std::shared_ptr<const DataflowDecodeGeometry> geometry, std::int64_t number);
    /// Into what was pulled: `tensors` (`passed`: those that were pushed, not a stage's), and
    /// `sample` unless that is null.
    void give(TensorList& tensors, bool passed, Sample* sample) &&;
  };

  /// `queued`: what the graph's Queue nodes hold, beside the kMost.
  DataflowAttributes(std::size_t inputs, std::size_t queued)
      : most_(kMost + queued), inputs_(inputs) {}

  static bool is_key(std::int64_t frame_id) noexcept {
    return frame_id < -1;
  }

  /// `reader` gives items of `input`. Before the first push.
  void add_reader(std::size_t input, Reader reader);

  /// Before the publish: the key for the item's frame_id.
  std::int64_t keep(std::size_t input, Item item);
  /// The push of `key` was refused.
  void forget(std::int64_t key) noexcept;

  /// `reader` has pulled the item `key`. Empty: the entry is gone.
  std::optional<Item> find(std::int64_t key, Reader reader);

private:
  struct Input {
    std::mutex mu;
    std::int64_t ordinal = 0;                             ///< of the last item kept
    std::map<std::int64_t, Item> entries;                 ///< by ordinal
    std::vector<std::pair<Reader, std::int64_t>> readers; ///< and the newest ordinal each gave
  };
  Input& input_of(std::int64_t key) noexcept;

  const std::size_t most_;
  std::vector<Input> inputs_;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
