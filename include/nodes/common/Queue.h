/**
 * @file
 * @ingroup nodes_common
 * @brief `Queue` Node — wraps GStreamer `queue` for buffer decoupling between stages.
 *
 * Inserts a `queue` element that decouples upstream and downstream threads. Useful
 * anywhere the natural producer rate doesn't match the consumer rate, or when crossing
 * a thread boundary that GStreamer's caps negotiation needs explicit help with.
 */
#pragma once

#include "builder/Node.h"
#include "policy/OverflowPolicy.h"

#include <memory>
#include <optional>
#include <vector>

namespace simaai::neat {

/**
 * @brief Optional limits and overflow behavior for a Queue node.
 *
 * Leaving `max_buffers` unset preserves GStreamer's default queue limits.
 * When set, the buffer count is the only active capacity limit.
 *
 * Behind a camera's decoder (`RTSPInput` ... `SimaDecode`, or `RtspDecodedInput`) a Queue decides
 * what happens to the decoded frames the stages after it cannot take yet:
 *  - `OverflowPolicy::KeepLatest`: the oldest waiting frame is dropped and the newest kept (the
 *    lowest frame age; frames are skipped while the model is slower than the camera). Use
 *    `max_buffers = 1`.
 *  - `OverflowPolicy::Block` (and `Auto`): every decoded frame is kept, in order; the decoder
 *    waits, and when the camera's own queue overflows, whole groups of pictures are dropped before
 *    the decoder (`RTSPInput::drop_on_latency`), so frames age by up to that queue's length.
 *  - `OverflowPolicy::DropIncoming`: the frames already waiting are kept and new ones dropped.
 * Without such a Queue the Dataflow backend keeps the newest frame (as `KeepLatest`) and the
 * GStreamer backend blocks (as `Block`).
 */
struct QueueOptions {
  std::optional<int> max_buffers;
  OverflowPolicy overflow_policy = OverflowPolicy::Block;
};

/**
 * @brief Wraps GStreamer's `queue` element — inserts a thread/buffer boundary.
 *
 * Usage:
 * @code
 * sess.add(sima::nodes::Queue());
 * @endcode
 *
 * @ingroup nodes_common
 */
class Queue : public Node {
public:
  /// Type label for this Node kind.
  std::string kind() const override {
    return "Queue";
  }
  /// Whether the Node negotiates static or dynamic caps.
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Dynamic;
  }
  /// GStreamer fragment this Node emits.
  std::string backend_fragment(int node_index) const override;
  /// Deterministic element names this Node will create.
  std::vector<std::string> element_names(int node_index) const override;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `Queue` Node.
std::shared_ptr<simaai::neat::Node> Queue();
/// Create a configured `Queue` Node.
std::shared_ptr<simaai::neat::Node> Queue(simaai::neat::QueueOptions options);
} // namespace simaai::neat::nodes
