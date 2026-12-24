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
 * On the Dataflow backend a Queue is the depth of the link between the Nodes around it. Unset, it
 * holds as many items as fit into 10 MB, at most 200 and at least one. Their memory is allocated
 * when the Graph is built: up to 10 MB per Queue, or `max_buffers` items. Away from a camera such a
 * Queue waits (`Block`, `Auto`); one that drops is refused, as its lost frames are not counted.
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
 *
 * On the GStreamer backend, a `KeepLatest` or `DropIncoming` Queue directly behind the H.264 or
 * H.265 decoder of an RTSP camera also:
 *  - takes Dataflow's depth when `max_buffers` is unset (the larger of `RunOptions::queue_depth`
 *    and the graph's `OutputOptions::max_buffers`), instead of GStreamer's default limits;
 *  - sizes the decoder's picture pool when more than 6 pictures can be held behind it (a deeper
 *    Queue, an Output with more buffers, a model stage) and the decoder's `num_buffers` is unset;
 *    up to 6 (`max_buffers = 1` into a default Output) the codec's own recommended pool suffices.
 *    Core sets at most 32 pictures on its own; a graph that needs more gets 32 and a build
 *    warning naming the value. A smaller explicit `num_buffers` is kept, with a build warning.
 *    The count covers a terminal Output, a model stage or a second Queue behind it, and only the
 *    first picture of any other node there (then it is a lower bound, noted in the build
 *    diagnostics). A stream that really uses its whole reference-picture buffer can still be
 *    paced at the default pool; the fix is an explicit `num_buffers` (the build diagnostics name
 *    the value);
 *  - stands without a framework queue on either side;
 *  - when it feeds an `Output` whose options are the defaults (or ends the graph), makes the
 *    terminal appsink hold one frame (replaced under `KeepLatest`, waiting under `DropIncoming`).
 *    To drop at the Queue but receive every frame that passes it, give the Output non-default
 *    options, e.g. `OutputOptions::EveryFrame()`.
 * The decoder's default tuning holds pictures for reordering: with a reorder-free camera stream (no
 * B-frames), `RtspDecodedInputOptions::decoder_tuning = "throughput-low-latency"` brings the age
 * of the newest frame from about 220 ms to about 50 ms on GStreamer (board measurement, 720p
 * 30 frames/s; the Dataflow backend chooses that tuning itself from the stream).
 * Not covered on GStreamer: sources other than RTSP (a file is paced by the application and keeps
 * every frame), JPEG/MJPEG decoders, and cameras fused into one multi-stream ingress (the realtime
 * latest-by-stream mux); there the Queue is the plain `queue` element it was before.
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
