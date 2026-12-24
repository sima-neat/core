#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The options a Queue node was made with (nodes::Queue(QueueOptions)), which the public node does
// not state: the Dataflow backend reads them where a Queue stands in a camera's chain
// (DataflowMediaSource.cpp). Defined in Queue.cpp.

#include "nodes/common/Queue.h"

#include <optional>

namespace simaai::neat::nodes_internal {

// QueueOptions{} for a Queue made without options (nodes::Queue()).
QueueOptions queue_options(const Queue& queue);
// Those of `node` when it is a Queue, the one of a loaded Graph (Graph::load) too, which knows
// only its fragment: max_buffers is 0 where that gives no number.
std::optional<QueueOptions> queue_of(const Node& node);

} // namespace simaai::neat::nodes_internal
