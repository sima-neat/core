#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A model route on the Dataflow backend: one Input, the stages of a Model (or one processing Node
// of the program's own) between it and one Output. GStreamer builds it as appsrc !
// [neatkernelrunner !] neatprocessmla [! neatkernelrunner] ! appsink; here it is Feed ->
// [soc::KernelOp ->] soc::MlaOp [-> soc::KernelOp] -> Fetch, one operator per stage:
//   - Model::inference() of an MLA-only model: the MLA stage alone. The tensors a model publishes
//     in its output buffer may be several, each at its byte offset (the heads of a detection
//     model): when the MLA stage is the route's last, a pull returns them as GStreamer's does, a
//     TensorList of views of the one pulled message. Behind it, BoxDecode reads them as views of
//     the buffer, and so does a post stage of several invocations (below).
//   - A model that writes several output buffers (an embedding model's class and patch
//     embeddings). The MLA stage still has one output port: the buffers one behind the other in
//     the model's order, each at a multiple of 64 bytes, written in place by the MLA
//     (soc::MlaOp::Options::pack_outputs: one message per inference, no join). A tensor the model
//     publishes is a view of the port at its buffer's place plus its offset in that buffer; so is
//     the input of a kernel stage behind (one canonical transform, a stage of several
//     invocations: one cast per buffer, or BoxDecode: its heads). Which buffer such an input is,
//     the manifest says by the carrier of the model's execution plan that both name (GStreamer's
//     storage placement joins a stage's input to its producer's output by the same identity). A
//     pull at the route's end returns the tensors as GStreamer's does, views of one storage.
//     Where each buffer lies in that storage is Dataflow's own (a documented difference, as every
//     route's placement is);
//   - Model::preprocess(), inference(), postprocess() of a model package whose pre and post stages
//     are canonical transforms (quanttess, detessdequant, ...), each on the A65 or on the EV74 as
//     the Graph places it (GraphOptions::processcvu.pre_run_target / post_run_target,
//     ProcessCvuRunTargetPolicy.cpp). A stage on the EV74 is taken only where the EV74 runs the
//     Kernels firmware; on a board with another firmware the route is not carried, and the plan
//     says so as the board's fact. Model::preprocess() of such a model alone, between the Input
//     and the Output, is the one kernel operator (a dense output; a tiled one is not carried).
//   - The MLA's padding. The model compiler makes each buffer of an MLA model a multiple of 16
//     bytes, so a buffer is up to 15 bytes longer than the tensor in it, and a kernel beside the
//     MLA has exact bytes. Such a kernel stage has one port of the MLA's buffer as bytes on that
//     side, and its tensor is a view of it at the offset the manifest gives
//     (soc::KernelOp::Options::Packing); the MLA's own port is its buffer, as ever. What the
//     bytes behind the tensor hold, and who writes them:
//       - behind the MLA (its output buffer): the MLA writes its whole buffer; the kernel reads
//         its tensor's bytes and no others, and no pulled tensor covers the padding;
//       - in front of the MLA, written by a kernel stage (its packed output port): the kernel
//         writes its tensor's bytes and no others. The padding is written once, with zeros, by
//         the port's pool when the Session is made (the runtime writes every slot of a device
//         pool with zeros before its first use), and by nobody afterwards: the MLA reads zeros
//         there with every frame;
//       - in front of the MLA, pushed by the application (the MLA stage first:
//         DataflowModelRoute::input_padding): the route's input is the MLA's whole buffer, so
//         the padding is the application's own bytes, which Core neither reads nor writes. The
//         model's tensor alone is refused, as GStreamer's inference-only ingress refuses it
//         (with a model's own Input options GStreamer builds no such route for a padded model).
//     The model's outputs do not depend on those bytes: unit_dataflow_mla_route_test, row
//     padding, pushes the same tensor in front of paddings of zeros, of ones and of noise and
//     compares every output byte.
//   - A kernel stage in general (plan_general_stage): the canonical transforms of a model, however
//     many (the six dequantizations of a YOLO model's heads when its BoxDecode is off), and a
//     processing Node that the program puts into the Graph itself, alone between the Input and
//     the Output. The stage's checked recipe says everything: the request each kernel is made of
//     (KernelStageRecipe::requests), which tensor of the stage each of its ports is, the constants
//     it reads. It is one operator that runs every kernel once per message (soc::KernelOp), on the
//     A65 or on the EV74 as the stage is placed. A side of one tensor is that tensor; a side of
//     several is one buffer with each tensor at a multiple of 64 bytes, of which the kernels read
//     and write views:
//       - in: the tensors of one push in their declared order and the stage's constants behind
//         them (DataflowModelRoute::inputs, constants); behind the MLA stage its output port, each
//         tensor at the offset the manifest gives;
//       - out: the MLA's input buffer in front of the MLA stage; at the route's end the stage's
//         output tensors in their order. A pull returns the published ones as GStreamer's does, a
//         TensorList of views of the one pulled message (one storage, which each of them keeps).
//         They lie in it as in GStreamer's stage arena, the largest first; behind the MLA stage
//         in their order, which is Dataflow's own (a documented difference).
//     A kernel that reads another's output, a private buffer or per-frame variants, and a kernel
//     stage behind another one, are not carried.
//   - A model of several inputs: Model::preprocess(), inference() and what follows, where the pre
//     stage is one canonical transform per input tensor (a cast or a quantization of each), each
//     of one input and one output, independent of the others. One push is one frame: its tensors,
//     one per input in the model's declared order. The pre stage is one operator that runs every
//     invocation per frame (soc::KernelOp of several kernels), each one's output a view of one
//     output buffer; the MLA reads each of its input buffers as a range of that buffer
//     (soc::MlaOp::Options::pack_inputs: nothing is copied between the stages). An MLA input
//     buffer longer than the tensor in front of it (the MLA's padding) is a range longer than
//     the kernel's view at the same place, and its last bytes are the slot's zeros, as for one
//     input (above). How a frame's tensors reach the pre stage is settled when the input's Net is
//     compiled (DataflowInputPort.cpp), by the Run's options:
//       a Feed per input   unless the Run asks for a copy of what is pushed (the default). Each
//                          invocation has an input port and a Feed of its own
//                          (dataflow_joined_inputs); a pushed device tensor of the memory the
//                          stage reads is its Feed's message by its own descriptor, nothing
//                          copied, as GStreamer forwards it; any other tensor is copied into a
//                          slot of its Feed. A frame is one message on each Feed: the push
//                          takes every slot before it publishes anything (a try_push without
//                          room publishes nothing: under DropIncoming that is the frame's
//                          drop) and publishes every frame once on every Feed, one frame at a
//                          time. Under KeepLatest and behind an Output that drops the Feeds
//                          drop on their own (DropOldest links, and each Feed's flow limit):
//                          the push numbers the frames, the operator pairs a frame's messages
//                          by that number (their frame_id) and drops what is left of a frame
//                          that did not reach every port, and the frame_id the push proposed
//                          comes back at the pull from the stamp's user word.
//       one Feed           under RunOptions::advanced.copy_input (and under the policies that
//                          drop where the route's frames change size, whose stamps' user word
//                          is the frame's geometry): the input's port is one buffer
//                          of bytes with each input at a multiple of 64
//                          (DataflowModelRoute::inputs), the push copies each tensor to its
//                          place there, and each invocation reads a view of it. One message is
//                          one frame.
//     Not carried: an MLA stage of several input buffers that the application pushes itself (no
//     pre stage in front).
//   - Model::preprocess() of a model whose pre stage is the image preproc (the Kernels package's
//     "preproc", EV74 only: resize, colour, normalize, quantize and tessellate an RGB or BGR
//     frame, or an NV12 one), alone or in front of the stages above. GStreamer runs it
//     through a frame adapter that gives the kernel each frame's geometry; here the request for
//     a frame size is made from the same checked policy (PreprocFrameAdapter::
//     checked_fixed_frame), in one of two ways:
//       - the Input declares the frame's size (InputOptions::shape with every axis fixed, or
//         width and height): one kernel at that size, the port the frame. A frame of another
//         size is refused at the push;
//       - it does not: the port is bounded by the Input's capacity as GStreamer resolves it
//         (InputOptions::max_width / max_height, else the seed's size; the stage's capacity
//         envelope when the build says nothing, and never above it), the
//         operator keeps a kernel per frame size (soc::KernelOp::Options::Variants) and every
//         frame is run by its own (DataflowFrames, below). An RGB or BGR frame in EV74 memory is
//         wrapped whatever its size (the runtime takes a wrap shorter than a bounded port's
//         bound). A frame above the bound is refused at the push, with GStreamer's capacity
//         error below the envelope.
//     An NV12 frame is one port of bytes, the two planes views of it at fixed offsets
//     (soc::KernelOp::Options::Packing): a frame of the port's size, its chroma plane behind its
//     luma plane, is wrapped; a smaller one is copied to those offsets. A batched (ROI) stage is
//     not carried (the plan says so);
//     a frame with ROI metadata is refused at the push, and an upstream stage's preprocess
//     metadata without an ROI is not read (as GStreamer's stage does not read it on a frame that
//     is not the build's seed).
//   - A Resize, ColorConvert or Normalization of the program's own: the same kernel, for GRAY8 and
//     I420 frames too. An image is one buffer, each plane an output of the kernel at the offset the
//     stage publishes. A Resize takes each frame's size up to its bound, the others one size.
//   - Model::postprocess() of a detection model (BoxDecode) behind the MLA stage, at the route's
//     end: the Kernels package's "boxdecode" on the A65 as one kernel operator whose inputs are
//     the heads, views at their byte offsets of the MLA stage's one output port (one output
//     buffer of the model, or several and each head in the one the manifest names; no join),
//     and whose outputs (boxes, scores, classes, count) are views of one small buffer; behind it
//     a Core operator on the Worker writes the BBOX wire from them with the stage's own
//     serializer (BoxDecodePublication.cpp), which GStreamer runs as the stage's host task. The
//     kernel is made for the frames the route's image preproc is planned for
//     (boxdecode_geometry_for_frames: what GStreamer's per-frame resolver selects for such a
//     frame): once when the frame size is declared; otherwise the operator runs each frame size
//     with the Run's kernel's geometry variant (soc::Kernel::with: "image_size", or
//     "image_geometry" with the frame's model-to-original transform for oriented boxes), selected
//     by the stamp's user word (DataflowFrames). Carried: the decode families whose wire a device
//     row has shown byte-equal to GStreamer's (the table in front of plan_boxdecode_stage:
//     YOLOv8-style detection, wire BBOX, with C-blocked heads; YOLOv8-style and YOLO26 oriented
//     boxes, wire BBOX_OBB_V1; YOLO26 and YOLOX detection, whose heads are strided tensors in the
//     MLA's buffer; YOLO26 pose and segmentation, whose keypoints or masks are a fifth output
//     and whose wire is the BBOX wire with the keypoint blocks or the masks behind it: the masks
//     are copied from the kernel's output into the wire, where GStreamer's stage has the kernel
//     write them in place). A head that is a dense or strided tensor is one
//     whose kernel reads either the tensor's own extent or, of a strided head, its rows whole to
//     the end of their pitch (pixels pitched for more channels than the head has); another count is
//     not carried. An oriented-box decode maps boxes back with one scale for both axes: a frame
//     size resized with two (a stretch; not the rounding of a letterbox to whole pixels, which the
//     resolver evens out) is refused, at the build when it is the declared size or the port's
//     bound, at its push otherwise (the Run goes on). The other decode families, a
//     non-oriented decode that takes each frame's affine (a crop, an off-centre
//     letterbox, an explicit transform) behind the image preproc, and tiled heads (detess members)
//     are not carried (the plan says so). Without the image preproc in front the decode takes each
//     pushed frame's own geometry (DataflowDecodeGeometry.h).
// Here: what the route's stages are, read from what Core compiles and lowers for the same nodes on
// GStreamer (the rendered stage manifest and its checked kernel recipes), and what the input's
// port does with them: load the model and make the kernels, check the input's binding against
// the first stage's input, add the operators to the Net. The pulled tensor is described here
// once, as GStreamer's pull describes the last stage's published output (InputStreamPull.cpp
// apply_tensor_set_descriptor, StageRecipePreparation.cpp
// build_publish_contract_from_manifest_stage_local, finalize_processcvu_publication).
//
// Only this file's .cpp names dataflow::soc, and only in a build that has it
// (SIMANEAT_WITH_DATAFLOW_SOC: the Cortex-A65 with the Runner's MLA package;
// SIMANEAT_WITH_DATAFLOW_SOC_KERNELS: with the Runner's Executor and the Kernels package too).
// Without it the compiler does not recognise the route and nothing here is called.

#include "builder/Node.h"
#include "nodes/io/Input.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "pipeline/runtime/DataflowRun.h"

#include <simaai/scheduler/client/host_task.h>
#include <simaai/scheduler/client/parameters.h>
#include <simaai/scheduler/client/tensor.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace simaai::gst {
struct TensorBufferPreprocessFacts;
}

namespace simaai::dataflow::soc {
class Kernel; // dataflow/soc/kernel_op.h (libsimaai_dataflow)
}

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowInputBinding;
struct DataflowBindSite;

// The frames of a route whose image preproc takes a size that changes between pushes: Core's
// side table from the push to the stages and to the pull. The push states a frame's geometry in
// its stamp's user word (dataflow_frame_word), which the runtime carries through every operator
// untouched; the table, keyed by that word, holds what Core derives from the geometry: the
// preproc and BoxDecode kernels for it and the preprocess facts the pull publishes. Defined in
// DataflowModelRoute.cpp.
struct DataflowFrames;

// A tensor of a pulled message on a route whose Fetch does not carry the Feed's spec: a published
// output of the last stage, a view of `size_bytes` at `byte_offset` of that stage's one output
// buffer. The route's DataflowModelRoute::output is the stage's first published tensor; a stage
// that publishes several in its buffer (an MLA model with several heads) lists the others in
// `more`.
struct DataflowPulledTensor {
  TensorDType dtype = TensorDType::UInt8;
  TensorLayout layout = TensorLayout::Unknown;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides_bytes;
  std::int64_t byte_offset = 0;
  std::uint64_t size_bytes = 0;
  TensorRouteMeta route; ///< as GStreamer's tensor-set descriptor fills it
  std::optional<QuantSpec> quant;
  std::string format; ///< the caps format token of the output ("EVXX_INT8", "EVXX_FLOAT32")
  /// Sample::caps_string: the caps GStreamer's publication of the route's last stage gives its
  /// buffers, as GStreamer serializes them.
  std::string caps;
  /// A tiled output published as its packed storage (the image preproc's tensor in front of the
  /// MLA): the checked storage description GStreamer's publication gives it (the tile shape, the
  /// axes, the storage bytes), with `format` empty and no strides. Unset: a dense output, whose
  /// TessSpec is `format` alone.
  std::optional<TessSpec> tess;
  /// What the route's image preproc publishes with every frame (Semantic::preprocess of the
  /// pulled tensor): the declared frame size's, or, where the frames change size, the port's
  /// bound's (the pull publishes each frame's own then: `frames`). Unset: no such stage.
  std::optional<PreprocessRuntimeMeta> preprocess;
  /// A detection stage's wire (BoxDecode): Semantic::detection of the pulled tensor, beside the
  /// legacy TessSpec that carries the same `format`. Unset: no such stage.
  std::optional<DetectionSpec> detection;
  /// The tensor is a BoxDecode stage's wire (a detection's, or SuperPoint's feature points, which
  /// has no `detection`): its caps are the generic tensor-set's with the wire's format.
  bool wire = false;
  /// The result is an image: its format and colour as GStreamer's caps state it (range:matrix:
  /// transfer:primaries, 0: not known), and its planes in the stage's buffer (none: packed).
  std::optional<ImageSpec> image;
  std::vector<Plane> planes;
  /// One of `tess`, `preprocess`, `detection`, `image`: apply_dataflow_frame_semantics is called.
  bool frame_semantics = false;
  /// The route's frames have a size that changes between pushes: `preprocess` above is the
  /// port's bound's, and the pull publishes each frame's own from this table by the pulled
  /// message's stamp. The route owns it. Null: one frame size.
  const DataflowFrames* frames = nullptr;
  /// Behind a merge of cameras of unlike layouts: per stream, the facts its camera's layout's
  /// route publishes (that route's `preprocess`, which it owns), which the pull publishes for a
  /// message of that Stamp::stream (one search). Empty: `preprocess` for every message.
  std::vector<std::pair<std::uint32_t, const PreprocessRuntimeMeta*>> stream_preprocess;
  /// The stage's further published tensors, in its logical order, each one a view at its own
  /// `byte_offset` of the same output buffer: the pull returns this tensor and then these, all
  /// over the one pulled message (one storage, which every one of them keeps alive). Without a
  /// `format`, as GStreamer's generic tensor-set caps leave them: no TessSpec on the tensors, no
  /// tag on the Sample. Empty: the stage publishes one tensor. (`more` of a listed tensor is not
  /// read.)
  std::vector<DataflowPulledTensor> more;
  /// `frame_semantics`, or `more` is not empty: the pull builds its tensors out of line
  /// (fill_dataflow_stage_tensors). The one flag a pull reads on its way to the one dense tensor
  /// of every other route; set once, when the route is planned.
  bool beyond_leaf = false;
  std::string stage_key; ///< the stage's name in the model package, with the Graph's set names
  /// Sample::stream_label and segment_name: the stage's name for an MLA stage, the stage's
  /// published output name for a kernel stage (TensorStagePublication::output_name).
  std::string sample_label;
};

// One stage of the route, one operator: a model on the MLA, one kernel of the Kernels package on
// the A65 or on the EV74, or Core's BoxDecode wire serializer behind the BoxDecode kernel.
struct DataflowModelStage {
  // A tensor of a side whose tensors are views of the port's one buffer
  // (soc::KernelOp::Options::Packing): the tensor, and where it lies in the port's bytes.
  struct View {
    ::simaai::scheduler::client::TensorSpec tensor;
    std::size_t offset = 0, bytes = 0;
    /// Which of the route's `inputs` it lies in, where the application pushes several: the ready
    /// tensor itself, or a plane of the image pushed in its place.
    std::size_t item = 0;
  };
  // A range of a port's one buffer.
  struct Range {
    std::size_t offset = 0, bytes = 0;
  };
  // A model on the MLA: the admitted MLA ELF, and how many jobs are out at once
  // (soc::MlaOp::Options::depth). A model of several inputs reads them from the stage's one
  // input buffer: `inputs` is where each of the model's input buffers lies in it, in the model's
  // order (soc::MlaOp::Options::pack_inputs). Empty: the buffer is the model's one input.
  // `output_buffers`: a model that writes several output buffers, each one's place in the
  // stage's one output port (`output_bytes`) and its bytes, in the model's order
  // (soc::MlaOp::Options::pack_outputs), with the manifest's identity of the buffer: its carrier
  // in the model's execution plan and where it begins in that carrier, by which a stage behind
  // names the buffer it reads. Empty: the model writes one output buffer, which is the port.
  struct Mla {
    // User-provided only for clang: clang decides a nested class with default member initializers
    // is not default-constructible while DataflowModelStage is still incomplete, and
    // std::variant<Mla, ...> below asks exactly then (GCC does not). Members and initial values are
    // unchanged. It can go when Mla moves out of DataflowModelStage or clang stops caching that
    // answer. Every member keeps a default member initializer: value-initialisation no longer
    // zero-fills this type.
    Mla() noexcept {}
    struct Buffer {
      std::size_t offset = 0, bytes = 0;
      std::optional<std::uint32_t> carrier;
      std::int64_t origin = 0;
    };
    std::string model_path;
    std::uint32_t depth = 2;
    std::vector<Range> inputs;
    std::vector<Buffer> output_buffers;
  };
  // A kernel of the Kernels package: where it runs (the checked recipe's target), and the request
  // Core's lowering gave the Kernels package for this stage (KernelStageRecipe::Request): the
  // operation's name, its tensors, its parameters. A packed side lists every tensor of the side
  // in the kernel's order, each a view of the port's `input_bytes` or `output_bytes`; `input` or
  // `output` is then not read. An empty list: the side is its one tensor.
  // A stage of several kernels (`made`): this is the first one's request, and a packed side lists
  // the first kernel's tensors, then the second's, and so on.
  struct Kernel {
    // Which kernel runs a message (soc::KernelOp::Options::Variants): the stage's one kernel
    // (None); or, on a route whose frames change size, the image stage's or the BoxDecode kernel
    // of the frame's geometry (DataflowFrames), found by the message's extent (RGB or BGR frames
    // on the bounded port) or by its stamp's user word where the port's bytes do not tell the
    // geometry (an NV12 frame's byte port, the MLA's buffer that BoxDecode reads).
    enum class Variants : std::uint8_t { None, ImageByExtent, ImageByWord, DecodeByWord };
    bool ev74 = false;
    std::string operation;
    ::simaai::scheduler::client::TensorSpec input, output;
    std::vector<::simaai::scheduler::client::Parameter> parameters;
    std::vector<View> packed_inputs, packed_outputs;
    Variants variants = Variants::None;
    // The kernels the plan made of these requests (soc::Kernel::make: the runtime's own Kernels,
    // whose ports the plan read), one per invocation in the stage's order; the Run's operator
    // runs them. Empty: made when the route is loaded.
    std::vector<std::shared_ptr<::simaai::dataflow::soc::Kernel>> made;
  };
  // Core's BoxDecode wire serializer behind the BoxDecode kernel (KernelStageRecipe::
  // BoxDecodeProgram): `inputs` are the kernel's outputs in the stage's input buffer (offset and
  // bytes), from which `write` writes the `output_bytes` of the wire.
  struct Wire {
    std::vector<View> inputs;
    std::shared_ptr<const void> program;
    ::simaai::scheduler::client::HostStatus (*write)(
        const void* program, std::span<const ::simaai::scheduler::client::ConstBytes> inputs,
        ::simaai::scheduler::client::MutableBytes output) = nullptr;
  };
  std::string key; ///< the stage's name (messages, the operator's name)
  /// Its one input buffer and its one output buffer: the bytes of its ports. Beside an MLA stage
  /// whose buffer is longer than the kernel's tensor, a kernel stage's is the MLA's buffer and
  /// the tensor a view of it (Kernel::packed_inputs, packed_outputs). An MLA stage of several
  /// output buffers: the port that holds them all (Mla::output_buffers).
  std::uint64_t input_bytes = 0;
  std::uint64_t output_bytes = 0;
  std::uint32_t queue = 0; ///< how many items the Queue nodes in front of it hold (DataflowQueues)
  /// Which Node of the route it is a stage of: 0 the first one behind the Input, Queues left out.
  std::size_t node = 0;
  const char* work = ""; ///< what it does, for a report's reader (DataflowNodeTime::work)
  std::variant<Mla, Kernel, Wire> kind;
};
// DataflowModelStage::Mla's constructor exists for clang (see there); it must stay as cheap as the
// implicit one was.
static_assert(std::is_nothrow_default_constructible_v<DataflowModelStage::Mla>);

// The route's stages in execution order, and its two ends.
struct DataflowModelRoute {
  std::vector<DataflowModelStage> stages;
  std::uint64_t input_bytes = 0; ///< the first stage's input buffer
  TensorDType input_dtype = TensorDType::UInt8;
  std::vector<std::int64_t> input_shape; ///< the first stage's logical input
  /// The first stage is the MLA and its input buffer (`input_bytes`) is longer than the model's
  /// tensor (`input_shape`) by this many bytes, the MLA's padding (above). The input's port is
  /// the buffer; the binding's refusal of a tensor of other bytes says what the buffer is.
  /// 0: the buffer is the tensor.
  std::uint64_t input_padding = 0;
  /// The first stage is a kernel: a tensor that differs from `input_shape` by unit axes it leaves
  /// out only is pushed as `input_shape` (GStreamer takes both). On the A65 (`ev74_input` false) it
  /// reads its input through the CPU's address, so a pushed device tensor is wrapped with one.
  bool kernel_input = false;
  /// The first stage is a kernel on the EV74: it reads by descriptor and reaches linux,cma only.
  /// The input's pool is Ev74 memory whatever was declared; a pushed TensorMemory::DSP tensor is
  /// wrapped by its descriptor alone, and a TensorMemory::MLA tensor (the DMS heap) is copied into
  /// a slot, never handed on under the port's kind.
  bool ev74_input = false;
  /// The stages are a Node of the program's own, no Model's: what messages call it.
  bool node = false;
  /// An Output of these Nodes sets OutputPlacement::DSP, or an EV74 Node behind a match reads the
  /// results: the last stage writes linux,cma memory.
  bool dsp_output = false;
  const char* owner() const noexcept {
    return node ? "the Node" : "the model";
  }
  /// The first stage is the image preproc, planned for one frame size: `input_shape` is that
  /// frame as the kernel takes it ([1, height, width, channels]), which the input's port is
  /// fixed at whatever its declaration's bounds allow; a pushed frame of another size, or with
  /// ROI metadata, is refused.
  bool frame_input = false;
  std::string
      frame_format; ///< `frame_input`: the frames the Model reads ("BGR"), whatever is declared
  /// `frame_input`, and the build declares no frame size: the frames' table. `frame_shape` is
  /// then the port's bound ([1, max height, max width, channels]; an NV12 route: the byte port,
  /// [bytes]) and `input_shape` is EMPTY, so that every push of one tensor leaves the device
  /// push's fast path where it leaves it for a tensor without the stage's batch axis
  /// (dataflow_device::push), and takes the frames' own push. Null: one frame size.
  std::shared_ptr<DataflowFrames> frames;
  std::vector<std::int64_t> frame_shape;
  /// `frames`, and the frames are NV12 or I420: the port is one buffer of bytes with the planes at
  /// fixed offsets, and a pushed frame is brought to it by dataflow_planar_frame.
  bool planar_input = false;
  /// `inputs` are the model's heads, which the application pushes in the model's order.
  bool pushed_heads = false;
  /// One input of a model of several: what the pushed tensor is (its dtype and exact bytes; its
  /// shape as the model states it, for messages) and where its bytes lie in the input port's one
  /// buffer.
  struct PackedInput {
    std::string name;
    TensorDType dtype = TensorDType::UInt8;
    std::vector<std::int64_t> shape;
    std::size_t bytes = 0;
    std::size_t offset = 0;
    /// Not empty: the kernel reads the tensor in these strides (another order of its axes, or
    /// padding), and a push brings `bytes` as they lie, of a tensor that has them.
    std::vector<std::int64_t> strides_bytes;
  };
  /// A model of several inputs: one entry per input, in the model's declared order, which is the
  /// order of a pushed frame's tensors. The port is then one buffer of `input_bytes` bytes
  /// (`input_shape` is [input_bytes], `input_dtype` UInt8), bound by the route alone whatever
  /// the seed, and every push takes the packed push (DataflowInputPort::device_push_packed).
  /// Empty: one input.
  std::vector<PackedInput> inputs;
  /// `inputs`, and the first stage's kernels read constants of the stage beside them: their bytes,
  /// which every push writes into its slot behind the tensors, and where.
  struct Constants {
    std::vector<std::byte> bytes;
    std::size_t offset = 0;
  } constants;
  /// A route with a BoxDecode and no image preproc in front, whose frames bring their image
  /// geometry (Semantic::preprocess of a pushed tensor, as Model::benchmark's inputs carry it): the
  /// decode among those of the Input (DataflowDecodeGeometries). Null on every other route.
  struct PushedDecode;
  std::shared_ptr<const PushedDecode> pushed_decode;
  /// Its decode maps every frame's boxes by the geometry of the build: no image preproc is in
  /// front, and none comes with a frame.
  bool fixed_decode = false;
  /// The compact preprocess facts the route's image preproc publishes with every frame (what
  /// `output.preprocess` is converted from): what a BoxDecode stage behind it reads, as GStreamer's
  /// resolver reads them from each frame's buffer. Unset: no image preproc stage.
  std::shared_ptr<const ::simaai::gst::TensorBufferPreprocessFacts> preproc_facts;
  DataflowPulledTensor output;
  std::string text; ///< one line, for the [NEAT] trace and messages
};

// True when this build can run a model route at all (dataflow::soc is in it).
bool dataflow_has_model_route() noexcept;

// Whether `node` is a Resize, ColorConvert or Normalization of the program's own.
bool dataflow_image_node(const Node& node);

// A tensor as an Input of `declared` gives it (an axis of any size: at its bound), to plan what
// reads it. None: it declares no shape.
std::optional<Tensor> dataflow_declared_tensor(const InputOptions& declared);

// The stages of `route` when every stage is one this backend can carry; null with `why`
// otherwise: plan_dataflow_route_stages of its manifest (dataflow_model_manifest,
// DataflowRoutePlan.h), with the board's EV74 asked for a route with a kernel stage on the EV74
// (soc::ev74_runs_kernels_firmware). The element-name prefix and suffix of `options`, when set,
// name the stages as GStreamer's build names its elements. `node`: DataflowModelRoute::node.
// `geometries`: the Input's, where the pushed frames' own facts reach the decode.
std::shared_ptr<const DataflowModelRoute>
plan_dataflow_model_route(const std::vector<std::shared_ptr<Node>>& route,
                          const GraphOptions& options, const InputOptions& declared,
                          std::span<const Tensor> seed, pipeline_internal::DataflowNotCarried* why,
                          const DataflowDecodedFrame* decoded = nullptr,
                          std::span<const DataflowImageInput> images = {}, bool node = false,
                          const std::shared_ptr<DataflowDecodeGeometries>& geometries = {});

// What one Run's operators are made with: the loaded model (soc::MlaModel) of an MLA stage and
// the checked kernel (soc::Kernel) of a kernel stage, one per such stage. Throws NeatError when the
// MLA refuses the model or the Kernels package the request.
std::shared_ptr<void> load_dataflow_model_route(const DataflowModelRoute& route, const char* where);

// Brings the input's `binding` to what the first stage takes: its shape fixed at its bound (at
// the route's frame, in front of an image preproc), device memory, the stage's dtype and exactly
// its input bytes; and gives it the route's pulled tensor. "" when it fits; otherwise why it does
// not: `declared` is the Input's own declaration, whose frame format must be the Model's.
std::string bind_dataflow_model_input(const DataflowModelRoute& route, const InputOptions& declared,
                                      DataflowInputBinding& binding);

// What the route's first stage takes, as an Input's declaration that binds the input without a
// seed: an image of the route's frame format bounded by its port's bound, or, in front of a
// kernel stage (which takes a pushed tensor without some of its unit axes as its own), that stage's
// tensor (its shape and dtype), in `declared`'s memory. `declared` itself otherwise: an image
// stage planned for a declared frame size, an MLA stage first (a pushed tensor binds it as it is).
InputOptions dataflow_model_input_contract(const DataflowModelRoute& route,
                                           const InputOptions& declared);

// `tensor` as the route's first stage takes it: `tensor` itself, or, on a route whose first stage
// is a kernel, a view of the same storage with the stage's shape when the tensor's differs from it
// by unit axes that it leaves out only (a dense, contiguous tensor), or, in front of an MLA, a
// tiled tensor's packed bytes or the bytes of a byte stream; `view` holds it.
const Tensor& dataflow_model_input_view(const DataflowModelRoute& route, const Tensor& tensor,
                                        Tensor& view);

// bind_dataflow_item of a build's seed or a first item, as `route` (null: no route) takes it.
std::optional<DataflowInputBinding>
bind_dataflow_seed(const DataflowModelRoute* route, const InputOptions& declared,
                   std::span<const Tensor> seed, std::string* why, const DataflowBindSite& site);

// A route of several inputs (`route.inputs`) whose pushed tensors each reach their kernel in a
// buffer of their own, without the copy into one buffer: the first operator (the pre stage of one
// kernel invocation per input) then has one input port per invocation, each fed by a Feed of its
// own, and a frame is one message on each. One entry per input port of that operator, in its
// order: the port's spec (the invocation's own input tensor, in Ev74 memory for a stage on the
// EV74 and in `memory` otherwise) and which tensor of a pushed item it takes. Empty when the
// route has no such stage or `memory` is the host's.
struct DataflowJoinedInput {
  pipeline_internal::df::PortSpec spec;
  std::size_t item = 0;
};
std::vector<DataflowJoinedInput> dataflow_joined_inputs(const DataflowModelRoute& route,
                                                        const std::shared_ptr<void>& loaded,
                                                        pipeline_internal::df::MemoryKind memory);

// "Float32 [1,512,128]": a tensor in messages.
std::string dataflow_tensor_text(TensorDType dtype, const std::vector<std::int64_t>& shape);

// Sample::caps_string of an item no stage changed: the caps GStreamer's Input gives its buffer
// (caps_from_spec), of the item's first tensor.
std::string dataflow_input_caps(std::span<const Tensor> item);

// dataflow_input_caps of one Output's items, whose dtype its Input is bound to: the text is kept
// and made again when the shape, the image spec or the detection format changes.
class DataflowInputCaps {
public:
  std::string of(std::span<const Tensor> item);

private:
  std::mutex mu_;
  std::vector<std::int64_t> shape_;
  std::string detection_;
  std::optional<ImageSpec> image_;
  std::string text_;
};

// The branches of a match in front of such a route (Model::RouteOptions::match_within): the first
// operator has an input port per branch, in their order, on the match's outputs, and pairs their
// messages as they come. Its output has the first one's stamp, and the oldest capture time of those
// that are not reused.
struct DataflowRouteBranches {
  std::vector<pipeline_internal::df::PortSpec> ports; ///< per branch, as its producer gives it
  std::vector<std::size_t> items;                     ///< per branch: which of `route.inputs`
  std::vector<std::size_t> offsets;                   ///< per branch: its tensor's, in its port
  std::uint64_t reused = 0;                           ///< a bit per branch
};

// Adds the route's operators to `net` for an input port of `input` (the Feed's spec), one per
// stage. Returns their indices in stage order (each has one output; each one input, but the
// first with `joined`, which has the input ports of dataflow_joined_inputs and reads `input`
// for their memory only) and the spec of the last one's output port in `output`. The caller
// connects them. `media`: every operator's ports carry the media row its input message brought
// (a camera's frames: storage/media.h), handed on as it is. `layouts`: a merge of cameras of
// unlike layouts in front (DataflowLayoutRoute, each route checked by dataflow_layout_route_fact):
// the image preproc and the BoxDecode kernel run each frame with its layout's kernel, found by
// the frame's stream. `suffix`: after each operator's name, for a Net with several routes.
// `branches`: a match is in front (`joined` is then not read).
std::vector<std::uint32_t> add_dataflow_model_ops(
    pipeline_internal::df::Net& net, const DataflowModelRoute& route,
    const std::shared_ptr<void>& loaded, const pipeline_internal::df::PortSpec& input,
    pipeline_internal::df::PortSpec& output, bool joined = false, bool media = false,
    std::span<const DataflowLayoutRoute> layouts = {}, const std::string& suffix = {},
    const DataflowRouteBranches* branches = nullptr);

// What feeds a route, or a match: a port, its spec, and the link from it.
struct DataflowHead {
  pipeline_internal::df::OutputRef from;
  pipeline_internal::df::PortSpec spec;
  pipeline_internal::df::LinkPolicy link;
};
// Between a route's operators, and behind the last one: one message, waited for.
inline constexpr pipeline_internal::df::LinkPolicy kDataflowRouteLink{
    .depth = 1, .overflow = pipeline_internal::df::Overflow::Block, .stale_after = {}};

// A route in a Net, wherever its frames come from (an Input's Feed, a camera, a merge):
//
//   head ── its link ─> first stage ── 1 ─> ... ── 1 ─> last stage ─┬─ depth ─> Fetch, per Output
//                                                                   └─ `results`: a match
//
// Every link behind the head's waits for room, so nothing a stage produced is dropped, but for the
// one into an Output that drops.
struct DataflowRouteOutput {
  std::string name; ///< its Fetch's
  std::uint32_t depth = 1;
  bool drop = false; ///< OutputOptions::drop: its link keeps the newest `depth` results
};
struct DataflowRoutePart {
  std::uint32_t first = 0;            ///< the first stage's operator
  std::vector<DataflowTimedOp> timed; ///< every stage's
  std::vector<std::uint32_t> fetches; ///< per Output
  DataflowHead results;
};
// Adds it to `net`. `nodes`: the Graph's vertices of the route's Nodes (DataflowInputConfig::
// nodes). `joined` and what follows as add_dataflow_model_ops takes them; with `branches`, `head`
// is the first one, and the caller connects the others to `first`.
// Throws NeatError, naming `where` at `site`.
DataflowRoutePart
add_dataflow_route(pipeline_internal::df::Net& net, const DataflowModelRoute& route,
                   std::span<const std::size_t> nodes, const std::shared_ptr<void>& loaded,
                   const DataflowHead& head, std::span<const DataflowRouteOutput> outputs,
                   const char* where, pipeline_internal::DataflowErrorSite site,
                   bool joined = false, bool media = false,
                   std::span<const DataflowLayoutRoute> layouts = {},
                   const std::string& suffix = {}, const DataflowRouteBranches* branches = nullptr);

// The work of `ops` in `session` so far, added to `out`.
void add_node_times(const pipeline_internal::df::Session& session,
                    std::span<const DataflowTimedOp> ops, std::vector<DataflowNodeTime>& out);

// "" when `layout`, the route planned for another layout of a merge's cameras, runs behind the
// operators of `route` (add_dataflow_model_ops with layouts): the same stages, and a BoxDecode
// kernel of the same tensors (only its parameters, the image's size and geometry, are the
// layout's); otherwise what of it differs, its subject the stage.
__attribute__((visibility("default"))) std::string
dataflow_layout_route_fact(const DataflowModelRoute& route, const DataflowModelRoute& layout);

// The pulled tensor's Semantic behind an image preproc stage or a BoxDecode stage
// (`pulled.frame_semantics`): the tiled output's storage description in Semantic::tess, the
// frame's facts in Semantic::preprocess, the wire's format in Semantic::detection.
void apply_dataflow_frame_semantics(const DataflowPulledTensor& pulled, Tensor& tensor);

// The tensors of a pulled message on a route whose output is `pulled.beyond_leaf`, appended to
// `out`: the stage's first published tensor and then each of `pulled.more`, in the stage's
// order, every one a view at its own byte offset of the same `storage` (the output buffer of
// the pulled `message`, from its first byte: a model route's last stage writes a slot of its
// own pool, so its slot's DMA-BUF, or with OutputMemory::Owned one CPU copy of it), with its
// frame semantics: the route's, and on a route whose frames change size (`pulled.frames`) the
// preprocess facts of the frame the message's stamp names. The tensors share `storage`, and so
// the message: the slot returns to its pool when the last of them, or of their copies, is
// dropped. `envelope` is the list's one envelope (null in a Sample). The list is reserved once,
// for all of them.
void fill_dataflow_stage_tensors(const DataflowPulledTensor& pulled,
                                 const std::shared_ptr<TensorBuffer>& storage,
                                 const pipeline_internal::df::Message& message,
                                 const std::shared_ptr<const TensorEnvelope>& envelope,
                                 TensorList& out);

// Before a push into a route whose first stage is the image preproc at a declared frame size
// (`route.frame_input` without `route.frames`) of a tensor that is not the validated frame:
// throws NeatError (misconfig.input_shape) for a frame of another size than the declared one
// (with what to do instead), and the not-carried error for one that carries ROI metadata; returns
// for anything else
// (the binding's own check says what is wrong with it), and on a route whose frames change size
// (dataflow_frame_word checks those).
void refuse_dataflow_frame(const DataflowModelRoute& route, const Tensor& tensor,
                           const char* where);

// A route whose frames change size (`route.frames`), before a push of `tensor`: the stamp's
// user word that states the frame's geometry to the route's stages and to the pull. Throws
// NeatError (misconfig.input_shape), each with what to do instead, for a frame the route cannot
// run: one above the port's bound, of another format or layout than the route's frames (an image
// spec of another format: GStreamer's "image format mismatch"), or one whose kernel request the
// Kernels package refuses; and the not-carried error for a frame with ROI metadata. An upstream
// stage's preprocess metadata without an ROI is not read. So that nothing the Worker is later
// asked for can fail, the first frame of a size makes that size's kernels here, on the pushing
// thread (cold: the image stage's kernel is checked and made; the BoxDecode kernel is a variant of
// the Run's); a frame of a size the table holds costs a compare, and one of the port's bound's size
// nothing more at its first push (the table starts with it). Never 0.
std::uint64_t dataflow_frame_word(const DataflowModelRoute& route, const Tensor& tensor,
                                  const char* where);

// A route of NV12 frames (`route.planar_input`): whether `tensor` (a frame dataflow_frame_word
// passed) is the port's bytes as it is: its size the port's, the luma plane at the tensor's
// first byte, the chroma plane behind the luma's rows, rows not padded. Then the push backs the
// slot with the tensor's own DMA-BUF; otherwise it copies the planes to the port's offsets
// (copy_dataflow_planar_frame).
bool dataflow_planar_frame_wraps(const DataflowModelRoute& route, const Tensor& tensor);

// The planes of the NV12 `tensor`, rows tight, into `slot` (a slot of the route's byte port) at
// the port's plane offsets. False when the tensor's planes cannot be read.
bool copy_dataflow_planar_frame(const DataflowModelRoute& route, const Tensor& tensor,
                                std::span<std::byte> slot);

// A route of several inputs (`route.inputs`), before a push of `item`: throws NeatError
// (misconfig.input_shape) unless the item is one dense tensor per input, in the model's order,
// each of its input's dtype and exact bytes. With the Model's own input checks in front (a Run a
// Model built) those have refused such an item already, with GStreamer's texts.
void check_dataflow_packed_item(const DataflowModelRoute& route, std::span<const Tensor> item,
                                const char* where);

// The tensors of `item` (one that check_dataflow_packed_item passed) into `slot`, a slot of the
// route's input port, each at its input's offset. Bytes of the slot between two inputs are not
// written. The index of the first tensor whose bytes cannot be read, or the item's size when all
// were copied.
std::size_t copy_dataflow_packed_item(const DataflowModelRoute& route, std::span<const Tensor> item,
                                      std::span<std::byte> slot);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
