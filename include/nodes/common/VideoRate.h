/**
 * @file
 * @ingroup nodes_common
 * @brief `VideoRate` Node — limit framerate by dropping frames.
 *
 * Combine with a downstream `CapsRaw` whose `fps` selects the output rate; without one, every
 * frame passes. Preserves input timestamps and does not duplicate frames. On the GStreamer
 * backend it is `videorate` in drop-only mode. The Dataflow backend carries it right behind a
 * camera's or a video file's decoder (or its `Queue`), or a `CameraInput` that gives frames.
 */
#pragma once

#include "builder/Node.h"

#include <memory>

namespace simaai::neat::nodes {
/// Convenience factory for a `VideoRate` Node — pair with a downstream framerate caps filter.
std::shared_ptr<simaai::neat::Node> VideoRate();
} // namespace simaai::neat::nodes
