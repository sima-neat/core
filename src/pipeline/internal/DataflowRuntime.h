#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif
#if !defined(SIMANEAT_WITH_DATAFLOW)
#error "DataflowRuntime.h needs a build configured with the NeatDataflow package."
#endif

// The one place Core includes the Neat Dataflow runtime (the NeatDataflow package). Every Core
// file reaches the runtime through this header and no other.
//
// The runtime is its own shared library, libsimaai_dataflow.so.0 (the NeatDataflow package), which
// libsima_neat.so.8 links. Core's units compile the runtime's inline functions and instantiate its
// templates over runtime types themselves; with default visibility those land in libsima_neat.so.8
// as WEAK symbols (47 simaai::dataflow names today; libsimaai_dataflow may define the same ones
// from the same headers). The standard headers the runtime's headers use are included first.

#include <array>
#include <cassert>
#include <chrono>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#include <atomic>

// The runtime's declarations keep their default visibility: libsimaai_dataflow defines them.
#include "dataflow/dataflow.h"
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
// The Runner-backed source of device pools (the package's runner_memory component). It names no
// Runner type.
#include "dataflow/runner/block_source.h"
#endif
#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA)
// The RTSP client and the camera operator (the package's media component): a camera graph
// (DataflowMediaSource.h).
#include "dataflow/media/camera_fault.h"
#include "dataflow/media/camera_source.h"
#include "dataflow/media/fault.h"
#include "dataflow/media/rtsp_source.h"
#include "dataflow/media/uvc_source.h"
#endif

namespace simaai::neat::pipeline_internal {
namespace df = ::simaai::dataflow;
} // namespace simaai::neat::pipeline_internal
