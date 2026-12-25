#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The planner of a model route on the Dataflow backend as a pure function of the stage manifest
// and of what the build says of the input (DataflowModelRoute.h). These two functions have
// libsima_neat's default visibility, as Core's other internal functions do, so that a unit test
// feeds the planner manifests of its own: stated on each, since the route the planner returns is
// the hidden type of DataflowModelRoute.h, which would otherwise hide the function. Nothing of the
// Dataflow runtime is named here.

#include "builder/Node.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/runtime/DataflowDecodeGeometry.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::neat::runtime {

struct __attribute__((visibility("hidden"))) DataflowModelRoute; // DataflowModelRoute.h

// The NV12 frame a camera's decoder writes (soc::DecodeOp::FrameSpec), when a model's route takes
// such frames instead of pushed ones: the visible frame `width` x `height`, its luma plane at
// `y_offset` and its interleaved chroma plane at `uv_offset` of one buffer of `bytes`, both planes
// `pitch` bytes a row. `format` NV16: a 4:2:2 Motion JPEG camera's NV16 frame, whose chroma plane
// has `height` rows (a model route takes it when its preproc reads NV16 frames). `format` YUYV: a
// USB camera's packed 4:2:2 frame as it captures it, one plane of `height` rows at `pitch` (its
// bytesperline), the offsets 0 and `bytes` height x pitch. `matrix` and
// `range`: the frame's colour where a Preproc request takes one; an NV12 or NV16 frame keeps the
// defaults (the Preproc reads it as BT.601 full range), so that its layouts stay equal. The
// decoder's pitch and chroma offset are its own (the pitch a multiple of 256, the chroma plane
// behind the coded height rounded up to 64 rows), so the frame's planes are not where a pushed NV12
// frame's are. A `width` of 0: a camera not yet connected, whose size is not known (the route
// planned at its stage's largest frame, the planes tight; the connection plans it again for its
// frames).
struct DataflowDecodedFrame {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t pitch = 0;
  std::uint64_t y_offset = 0;
  std::uint64_t uv_offset = 0;
  std::uint64_t bytes = 0;
  enum class Format : std::uint8_t { NV12, NV16, YUYV };
  Format format = Format::NV12;
  ImageColorMatrix matrix = ImageColorMatrix::Bt601;
  ImageYuvRange range = ImageYuvRange::Full;
  std::string colorimetry; ///< a YUYV camera's, as its caps state it; empty: unknown
  bool operator==(const DataflowDecodedFrame&) const = default;
};

// The name of a frame's format as Core's image formats spell it: "NV12", "NV16", "YUYV".
inline const char* dataflow_frame_format_name(DataflowDecodedFrame::Format format) {
  using Format = DataflowDecodedFrame::Format;
  return format == Format::YUYV ? "YUYV" : format == Format::NV16 ? "NV16" : "NV12";
}

// Whether a stage's image format names YUYV frames (packed 4:2:2), in any case: Core's "YUYV" or
// GStreamer's "YUY2", which a Model's preprocess states (a program's Preproc may state either).
// Every compare of a stage's format with YUYV goes through it.
inline bool dataflow_yuyv_format(std::string_view format) {
  const auto is = [format](std::string_view name) {
    return std::equal(format.begin(), format.end(), name.begin(), name.end(), [](char a, char b) {
      return std::toupper(static_cast<unsigned char>(a)) == b;
    });
  };
  return is("YUYV") || is("YUY2");
}

// The layout table of the cameras of one component: equal frames (size, pitch, plane offsets,
// bytes and format, DataflowDecodedFrame) are one layout. One layout is today's path: a merge of
// one spec, a route planned for one frame. Several are a merge of unlike cameras: each frame
// forwarded as it is, and the stages behind the merge choose a frame's kernel by its camera's
// layout. An NV12 or NV16 layout has no colour (the Preproc reads it as BT.601 full range).
// A YUYV layout carries its camera's colour matrix and range, which its Preproc request takes:
// two YUYV cameras alike but for their colour are two layouts.
struct DataflowMergeLayouts {
  static constexpr std::size_t kMax = 16;    ///< as many as a KernelOp keeps variants
  std::vector<DataflowDecodedFrame> layouts; ///< distinct, in the order of the cameras
  std::vector<std::uint32_t> of;             ///< per camera, its layout's index in `layouts`
};

struct DataflowModelRoute; // DataflowModelRoute.h

// A merge of cameras of unlike layouts (DataflowMergeLayouts) in front of a route: each layout's
// route (the route planned for that layout's frame) and the streams of its cameras. The route's
// image preproc then runs each frame with its layout's kernel, at its layout's plane offsets, the
// input port the merge's bounded bytes, and its BoxDecode stage with its layout's kernel (the
// layout's image size and geometry); every other stage is the route's (add_dataflow_model_ops).
struct __attribute__((visibility("hidden"))) DataflowLayoutRoute {
  std::shared_ptr<const DataflowModelRoute> route;
  std::vector<std::uint32_t> streams;
};

// The layouts of `frames` (one per camera, in the component's order) into `out`. "" when there
// are at most kMax; otherwise the refusal's fact, which states the count and the limit.
__attribute__((visibility("default"))) std::string
dataflow_merge_layouts(std::span<const DataflowDecodedFrame> frames, DataflowMergeLayouts& out);

// An input of a Model of several that images are connected to: which of its inputs, and the route
// of the image preproc alone, planned for the images' format and size.
struct __attribute__((visibility("hidden"))) DataflowImageInput {
  std::size_t item = 0;
  std::shared_ptr<const DataflowModelRoute> route;
};

// The stage manifest of `route` (the nodes of GStreamer's segment: the Input, the model's stage
// nodes, the Output) as GStreamer's build compiles, renders and lowers it under `options`: each
// stage's contract and, for a kernel stage, its checked kernel recipe. nullopt with `why` when the
// kernel stages do not lower, or the contracts do not compile without `ingress`: the tensors that
// go into the route, whose shape and dtype a node without a Model takes from them. Throws
// GStreamer's build error when they do not compile with it. Cold; no device is touched. `decoded`:
// a camera's frames in front of the route (null: none). For a camera's YUYV frames, an image
// preproc of YUYV frames that states no input colour takes the camera's (its matrix and range)
// before the stages are lowered, as the request a camera's frame is planned with takes it
// (plan_dataflow_route_stages); a colour the stage states is kept.
__attribute__((visibility("default")))
std::optional<pipeline_internal::sima::SimaPluginStaticManifest>
dataflow_model_manifest(const std::vector<std::shared_ptr<Node>>& route,
                        const GraphOptions& options, pipeline_internal::DataflowNotCarried* why,
                        const DataflowDecodedFrame* decoded = nullptr,
                        const std::optional<Sample>& ingress = std::nullopt);

// The route's stages as this backend runs them, read from `manifest`: one operator per stage, the
// image stage's frames as `declared` (the Input's options) and `seed` (the build's seed, or none)
// say them, an EV74 kernel stage only where `ev74_obstacle` is empty (otherwise it says what the
// EV74 runs instead, soc::ev74_runs_kernels_firmware). Null with `why` otherwise: its subject the
// stage (or the route, for a fact that is no one stage's), its fact what of it this backend does
// not carry; a stage placed on an EV74 that does not run the Kernels firmware is the board's fact
// (infra.dispatcher_unavailable, DataflowRemedy::BackendOrFirmware). A pure function: no device, no
// file, no system state is read, and nothing is loaded (the kernel requests are the manifest's,
// checked by the Kernels package). `decoded`: the route takes a camera decoder's frames of that
// layout (its first stage must be the image preproc of NV12 frames, planned for that one frame);
// `declared` and `seed` then say nothing of the frames. `images`: inputs of a Model of several that
// take images: the first stage runs each one's preproc in place of the invocation that reads a
// ready tensor, and writes the same bytes at the same place. `node`: DataflowModelRoute::node.
// `route`: the nodes the manifest is of, whose Queues give the stages' DataflowModelStage::queue.
// `geometries`: the Input's, where the pushed frames' own facts reach the decode; null: a decode
// with no image preproc in front has its request's geometry.
__attribute__((visibility("default"))) std::shared_ptr<const DataflowModelRoute>
plan_dataflow_route_stages(const pipeline_internal::sima::SimaPluginStaticManifest& manifest,
                           const InputOptions& declared, std::span<const Tensor> seed,
                           const std::string& ev74_obstacle,
                           pipeline_internal::DataflowNotCarried* why,
                           const DataflowDecodedFrame* decoded = nullptr,
                           std::span<const DataflowImageInput> images = {}, bool node = false,
                           std::span<const std::shared_ptr<Node>> route = {},
                           const std::shared_ptr<DataflowDecodeGeometries>& geometries = {});

} // namespace simaai::neat::runtime
