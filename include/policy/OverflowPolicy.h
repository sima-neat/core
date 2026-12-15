/**
 * @file
 * @ingroup pipeline
 * @brief Overflow behavior shared by bounded Neat queues.
 */
#pragma once

namespace simaai::neat {

/**
 * @brief What a bounded queue does when it is full.
 *
 * The right choice depends on the input source. File batches normally block,
 * while live sources may prefer freshness over completeness.
 */
enum class OverflowPolicy {
  /// Wait for space on blocking pushes. On a full input queue, `Run::try_push()` returns `false`
  /// without waiting for space or counting a drop. Retry the refused item to preserve it.
  Block = 0,
  KeepLatest,   ///< Drop the oldest queued item to make room.
  DropIncoming, ///< Drop the new item and preserve what is already queued.
  Auto,         ///< Use the Run preset for input admission. Standalone queues block.
};

} // namespace simaai::neat
