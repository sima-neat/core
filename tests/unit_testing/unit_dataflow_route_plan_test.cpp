// The Dataflow backend's model-route planner as a pure function (DataflowRoutePlan.h): every
// decline it can return, each executed. The manifests are what Core compiles, renders and lowers
// for real models' nodes (dataflow_model_manifest), and copies of them changed in one field each;
// the planner reads them with the Input's options, the build's seed and the EV74's state given
// here, so no device is opened, no model is loaded onto the MLA and no board state is read.
//
// Models: a YOLOv8 detection package (--model-package, or SIMA_TEST_BOXDECODE_MODEL_PACKAGE,
// SIMA_YOLO_TAR): the image preproc, the MLA stage of six heads and BoxDecode, for BGR and NV12
// frames; and a model package whose pre and post stages are canonical transforms (--resnet-package,
// SIMA_TEST_MODEL_PACKAGE or SIMA_RESNET50_TAR; ResNet-50 is the one it was written with), placed
// on the A65.
// Without the first the test is skipped; without the second its kernel-stage rows are (said in
// the output). A third, optional package is one whose MLA buffers are longer than the tensors of
// the canonical transforms beside the MLA (--padded-package, or SIMA_TEST_PADDED_MODEL_PACKAGE;
// Inception-v3 is the one the rows were written with: its MLA input is 299x299x3 elements in a
// buffer rounded up to 16 bytes); without it the row `padding` is not run (said in the output).
// A fourth, optional package is a model that writes several output buffers (--buffers-package, or
// SIMA_TEST_BUFFERS_MODEL_PACKAGE; a DINOv3 backbone is the one the rows were written with: a
// class embedding and the patch embeddings, a cast behind each); without it the row `buffers` is
// not run (said in the output).
// A fifth, optional package is a model of several inputs (--inputs-package, or
// SIMA_TEST_INPUTS_MODEL_PACKAGE; LightGlue is the one the rows were written with: four inputs,
// a pre stage of four invocations, an MLA stage of four input buffers); without it the row
// `inputs` is not run (said in the output).
// A sixth, optional package is a batched model of several inputs (--batch-package, or
// SIMA_TEST_BATCH_MODEL_PACKAGE, SIMA_SUPERTONIC_VECTOR_TAR; supertonic_3's vector_estimator is
// the one the rows were written with: eight inputs, batch 2, an MLA stage of sixteen input and two
// output buffers); without it the row `batch` is not run (said in the output). With --all-packages
// every package is needed, as the first is. It downloads nothing.
//
// Rows: `accepted` (the unchanged manifests plan), `route` (the route's shape: stage kinds, the
// stage count, buffers handed on), `mla` (the MLA stage), `frames` (what the build says of the
// frames: seed, declaration), `image` (the image preproc stage), `heads` (where BoxDecode reads
// each head, of a model that writes its heads into one output buffer and of one that writes
// several; each decline of a head whose buffer the manifest does not name), `boxdecode`, `kernel`
// (a canonical transform), `decoded` (a camera decoder's NV12 frames: the preproc on the decoder's
// pitch and plane offsets), `yuyv_color` (a USB camera's YUYV frames: the preproc request takes the
// camera's colour, or the input_color a program's Preproc states), `preproc_int8` (what a program's
// Preproc with output_dtype "INT8" publishes, normalized or not), `padding` (a kernel stage's
// tensor in an MLA buffer that is longer than it: the routes that plan, and each decline of a
// tensor that is not such a view), `invocations` (the YOLOv8 package with BoxDecode off: a post
// stage of six dequantizations behind the MLA, on the A65 and on the EV74; each decline of a stage
// of several invocations), `buffers` (a model of several output buffers: the routes that plan, with
// the MLA stage last and with kernel stages behind it reading each buffer; each decline of a buffer
// or a tensor that is not in its place), `inputs` (a model of several inputs: its pre stage of one
// invocation per input in front of an MLA stage of as many input buffers, on the EV74 and on the
// A65; each decline of such a pre stage and of the MLA stage's input buffers), `batch` (a batched
// model: each output of its pre stage read as one input buffer per batch entry, one output buffer
// per entry read back to back by the post stage; each decline of entries that are not equal parts
// back to back). Each decline's text is checked for the words that say what is not carried.

#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/FeatureTypes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "cli_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <simaai/scheduler/client/kernel.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace simaai::neat;
namespace si = pipeline_internal::sima;
namespace client = ::simaai::scheduler::client;
using runtime::dataflow_model_manifest;
using runtime::plan_dataflow_route_stages;

std::size_t g_declines = 0;
// Every row's failure, reported together at the end (one run says all that is wrong).
std::vector<std::string> g_failures;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cout << "[FAIL] " << what << "\n";
    g_failures.push_back(what);
  }
}

// What the planner is asked: a manifest, the Input's options, the seed and the EV74's state.
struct Ask {
  si::SimaPluginStaticManifest manifest;
  InputOptions declared;
  std::vector<Tensor> seed;
  std::string ev74_obstacle;
  const runtime::DataflowDecodedFrame* decoded = nullptr; ///< a camera decoder's frames
};

// What the planner answered: nothing when the route plans; otherwise who is not carried and the
// fact about it.
pipeline_internal::DataflowNotCarried ask_planner(const Ask& ask) {
  pipeline_internal::DataflowNotCarried why;
  const auto route = plan_dataflow_route_stages(ask.manifest, ask.declared, ask.seed,
                                                ask.ev74_obstacle, &why, ask.decoded);
  if (route) {
    return {};
  }
  if (!why) {
    why.subject = "(declined without a subject)";
  }
  return why;
}

// "" when the route plans; otherwise the planner's answer as the error's sentence.
std::string plan(const Ask& ask) {
  const pipeline_internal::DataflowNotCarried why = ask_planner(ask);
  return why ? pipeline_internal::dataflow_not_carried_sentence(why) : std::string();
}

// The form every answer of the planner has (DataflowNotCarried.h): a subject, a fact that is
// one clause in the present tense without a final period, no promise and no word of the old
// texts.
void check_form(const pipeline_internal::DataflowNotCarried& why, const std::string& what) {
  check(!why.subject.empty() && !why.fact.empty(), what + ": a subject and a fact");
  check(why.fact.empty() || why.fact.back() != '.', what + ": the fact ends in a period");
  const std::string text = pipeline_internal::dataflow_not_carried_sentence(why);
  for (const char* gone : {" yet", "not supported", "RunBackend", "the runtime", "on Dataflow"}) {
    check(text.find(gone) == std::string::npos, what + ": the text has '" + gone + "': " + text);
  }
}

void accepts(const Ask& ask, const std::string& what) {
  const std::string why = plan(ask);
  check(why.empty(), what + ": declined: " + why);
  if (why.empty()) {
    std::cout << "[accepted] " << what << "\n";
  }
}

void declines(const Ask& ask, const std::string& text, const std::string& what) {
  const pipeline_internal::DataflowNotCarried answer = ask_planner(ask);
  const std::string why =
      answer ? pipeline_internal::dataflow_not_carried_sentence(answer) : std::string();
  check(!why.empty(), what + ": the route planned");
  if (answer) {
    check_form(answer, what);
  }
  check(why.empty() || why.find(text) != std::string::npos,
        what + ": " + why + " (missing: " + text + ")");
  if (!why.empty() && why.find(text) != std::string::npos) {
    ++g_declines;
    std::cout << "[declined] " << what << ": " << why << "\n";
  }
}

// A copy of stage `i`'s kernel recipe that the caller changes.
si::KernelStageRecipe& recipe_of(si::SimaPluginStaticManifest& manifest, std::size_t i) {
  auto copy = std::make_shared<si::KernelStageRecipe>(*manifest.stages.at(i).native_kernel);
  si::KernelStageRecipe& recipe = *copy;
  manifest.stages.at(i).native_kernel = std::move(copy);
  return recipe;
}

si::SimaPluginStaticManifest only(const si::SimaPluginStaticManifest& manifest,
                                  std::initializer_list<std::size_t> stages) {
  si::SimaPluginStaticManifest out = manifest;
  out.stages.clear();
  for (const std::size_t i : stages) {
    out.stages.push_back(manifest.stages.at(i));
  }
  return out;
}

// Frames as the planner reads them (shape, dtype, layout, planes); CPU memory.
Tensor bgr(int width, int height, int channels = 3) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(width) * height * channels, 0);
  Tensor t = Tensor::from_vector(bytes, {height, width, channels}, TensorMemory::CPU);
  t.layout = TensorLayout::HWC;
  return t;
}

Tensor nv12(int width, int height) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(width) * height * 3U / 2U, 0);
  Tensor t =
      Tensor::from_vector(bytes, {static_cast<std::int64_t>(bytes.size())}, TensorMemory::CPU);
  t.layout = TensorLayout::HW;
  t.shape = {height, width};
  t.strides_bytes = {width, 1};
  t.semantic.image = ImageSpec{ImageSpec::PixelFormat::NV12, ""};
  Plane luma;
  luma.role = PlaneRole::Y;
  luma.shape = {height, width};
  luma.strides_bytes = {width, 1};
  Plane chroma;
  chroma.role = PlaneRole::UV;
  chroma.shape = {height / 2, width};
  chroma.strides_bytes = {width, 1};
  chroma.byte_offset = static_cast<std::int64_t>(width) * height;
  t.planes = {luma, chroma};
  return t;
}

Model::Options image_options(PreprocessColorFormat format) {
  Model::Options o;
  o.preprocess.kind = InputKind::Image;
  o.preprocess.enable = AutoFlag::On;
  o.preprocess.normalize.enable = AutoFlag::On;
  o.preprocess.color_convert.input_format = format;
  o.decode_type = BoxDecodeType::YoloV8;
  o.score_threshold = 0.49F;
  o.nms_iou_threshold = 0.5F;
  o.top_k = 100;
  return o;
}

std::shared_ptr<Node> output() {
  OutputOptions out;
  out.max_buffers = 4;
  out.sync = false;
  return nodes::Output(out);
}

// The manifest of Input -> the model's stages -> Output, as the Dataflow backend asks for it.
si::SimaPluginStaticManifest manifest_of(const Model& model, const InputOptions& in, bool pre,
                                         bool inf, bool post, const GraphOptions& options) {
  std::vector<std::shared_ptr<Node>> nodes{nodes::Input(in)};
  const auto add = [&nodes](std::vector<std::shared_ptr<Node>> more) {
    nodes.insert(nodes.end(), more.begin(), more.end());
  };
  if (pre) {
    add(internal::ModelAccess::build_public_preprocess_nodes(model));
  }
  if (inf) {
    add(internal::ModelAccess::build_public_inference_nodes(model));
  }
  if (post) {
    add(internal::ModelAccess::build_public_postprocess_nodes(model));
  }
  nodes.push_back(output());
  pipeline_internal::DataflowNotCarried why;
  std::optional<si::SimaPluginStaticManifest> manifest =
      dataflow_model_manifest(nodes, options, &why);
  require(manifest.has_value(),
          "the model's manifest: " + pipeline_internal::dataflow_not_carried_sentence(why));
  return *manifest;
}

// The manifest of a detection route (the image preproc, the MLA stage, BoxDecode) as the contracts
// state it for a model that writes its heads into one output buffer, or each into its own, whatever
// the package's model writes. EachReversed: each into its own, and the model's buffers in the
// opposite order of the heads.
enum class HeadBuffers { One, Each, EachReversed };
si::SimaPluginStaticManifest with_heads(si::SimaPluginStaticManifest manifest, HeadBuffers form) {
  si::StageStaticSpec& mla = manifest.stages.at(1);
  si::StageStaticSpec& decode = manifest.stages.at(2);
  // The published tensor of the MLA stage that each head is: the one at its place.
  std::vector<std::size_t> tensor_of;
  for (const si::LogicalInputStaticSpec& head : decode.logical_inputs) {
    const int buffer = decode.physical_inputs.at(static_cast<std::size_t>(head.physical_index))
                           .source_physical_index;
    const auto found = std::find_if(mla.logical_outputs.begin(), mla.logical_outputs.end(),
                                    [&](const si::LogicalTensorStaticSpec& tensor) {
                                      return tensor.physical_index == buffer &&
                                             tensor.byte_offset == head.byte_offset;
                                    });
    require(found != mla.logical_outputs.end(), "a head that is no published tensor of the MLA");
    tensor_of.push_back(static_cast<std::size_t>(found - mla.logical_outputs.begin()));
  }
  const si::PhysicalBufferStaticSpec output = mla.physical_outputs.at(0);
  const si::PhysicalBufferStaticSpec input = decode.physical_inputs.at(0);
  const int tensors = static_cast<int>(mla.logical_outputs.size());
  mla.physical_outputs.clear();
  decode.physical_inputs.clear();
  for (int t = 0; t < tensors; ++t) {
    si::LogicalTensorStaticSpec& tensor = mla.logical_outputs[static_cast<std::size_t>(t)];
    if (t == 0 || form != HeadBuffers::One) {
      const int index = form == HeadBuffers::EachReversed ? tensors - 1 - t : t;
      for (auto [buffers, like] : {std::pair{&mla.physical_outputs, &output},
                                   std::pair{&decode.physical_inputs, &input}}) {
        si::PhysicalBufferStaticSpec& buffer = buffers->emplace_back(*like);
        buffer.physical_index = buffer.source_physical_index = index;
        buffer.model_carrier_id = 100U + static_cast<std::uint32_t>(t);
        buffer.segment_name = "buffer_of_" + tensor.logical_name;
        buffer.size_bytes = 0;
        buffer.source_byte_offset = 0;
      }
    }
    tensor.physical_index = mla.physical_outputs.back().physical_index;
    tensor.byte_offset = static_cast<std::int64_t>(mla.physical_outputs.back().size_bytes);
    mla.physical_outputs.back().size_bytes += tensor.size_bytes;
    decode.physical_inputs.back().size_bytes += tensor.size_bytes;
  }
  if (form == HeadBuffers::EachReversed) {
    // The MLA stage lists its buffers by index; BoxDecode's list is left in the heads' order.
    std::reverse(mla.physical_outputs.begin(), mla.physical_outputs.end());
  }
  for (std::size_t h = 0; h < decode.logical_inputs.size(); ++h) {
    const si::LogicalTensorStaticSpec& tensor = mla.logical_outputs[tensor_of[h]];
    decode.logical_inputs[h].physical_index = tensor.physical_index;
    decode.logical_inputs[h].byte_offset = tensor.byte_offset;
  }
  return manifest;
}

struct Yolo {
  Ask full, pre, inf, nv12_pre, nv12_full;
  Ask stretched; ///< `full` with the image stretched onto the canvas (ResizeMode::Stretch)
};

// ---- rows ----------------------------------------------------------------------------------

// A camera decoder's NV12 frames (DataflowRoutePlan.h, DataflowDecodedFrame): the image preproc
// planned for the decoder's own layout, the planes read where the decoder writes them (its pitch a
// multiple of 256, its chroma plane behind the coded height rounded up to 64 rows),
// and each decline of a route that does not take such frames.
void decoded(const Yolo& y) {
  struct Layout {
    const char* what;
    runtime::DataflowDecodedFrame frame;
  };
  const Layout layouts[] = {
      {"1280x720 (pitch 1280, chroma at 1280 x 768)", {1280, 720, 1280, 0, 983040, 1474560}},
      {"1920x1080 (pitch 2048, chroma at 2048 x 1088)", {1920, 1080, 2048, 0, 2228224, 3342336}},
  };
  for (const Layout& layout : layouts) {
    for (const Ask* base : {&y.nv12_pre, &y.nv12_full}) {
      const std::string what = std::string("a camera's ") + layout.what +
                               (base == &y.nv12_pre ? ", preprocess alone" : ", the whole model");
      pipeline_internal::DataflowNotCarried why;
      const auto route = plan_dataflow_route_stages(base->manifest, base->declared, {},
                                                    base->ev74_obstacle, &why, &layout.frame);
      check(static_cast<bool>(route),
            what + ": declined: " + pipeline_internal::dataflow_not_carried_sentence(why));
      if (!route) {
        continue;
      }
      const auto* kernel =
          std::get_if<runtime::DataflowModelStage::Kernel>(&route->stages.front().kind);
      check(route->planar_input && route->kernel_input && route->ev74_input && !route->frames &&
                route->input_bytes == layout.frame.bytes &&
                route->frame_shape ==
                    std::vector<std::int64_t>{static_cast<std::int64_t>(layout.frame.bytes)} &&
                route->input_shape == route->frame_shape,
            what + ": one port of the decoder's bytes, one frame size");
      check(kernel && kernel->packed_inputs.size() == 2U &&
                kernel->packed_inputs[0].offset == layout.frame.y_offset &&
                kernel->packed_inputs[1].offset == layout.frame.uv_offset &&
                route->stages.front().input_bytes == layout.frame.bytes,
            what + ": the planes at the decoder's offsets");
      std::cout << "[accepted] " << what << "\n";
    }
  }
  const runtime::DataflowDecodedFrame hd = layouts[0].frame;
  Ask bgr_frames = y.pre;
  bgr_frames.decoded = &hd;
  declines(bgr_frames, "it reads BGR frames, and the camera's decoder gives NV12 frames",
           "a camera's frames into a model of BGR frames");
  Ask tensors = y.inf;
  tensors.decoded = &hd;
  declines(tensors,
           "its first stage is not the image preproc of NV12 frames, and the route takes the "
           "camera decoder's NV12 frames",
           "a camera's frames into the MLA stage alone");
  runtime::DataflowDecodedFrame short_frame = hd;
  short_frame.bytes = hd.uv_offset + 100U;
  Ask outside = y.nv12_pre;
  outside.decoded = &short_frame;
  declines(outside, "the camera decoder's NV12 planes do not lie in its frame's bytes",
           "a decoder's chroma plane beyond its frame");
}

// A USB camera's YUYV frames into a model whose preproc reads YUYV frames (spelled "YUY2", as
// GStreamer names them): the manifest's YUYV preproc that states no colour takes the camera's (the
// frame's matrix and range), and a preproc that states one (a program's Preproc with
// PreprocOptions::input_color) keeps it; with no camera's frames such a preproc does not lower, in
// the words GStreamer's build gives. The package's preproc of YUYV frames alone, its Input as a
// camera's route declares it (plan_camera_route); a failure to make a manifest is this row's.
void yuyv_color(const std::string& yolo) {
  InputOptions declared;
  declared.payload_type = PayloadType::Image;
  declared.format = FormatTag::NV12;
  declared.memory_policy = sima_test::legacy_input_policy::Cma;
  std::optional<Model> model;
  try {
    model.emplace(yolo, image_options(PreprocessColorFormat::YUYV));
  } catch (const std::exception& e) {
    check(false, std::string("the YUYV model: ") + e.what());
    return;
  }
  runtime::DataflowDecodedFrame camera{640, 480, 1280, 0, 0, 614400};
  camera.format = runtime::DataflowDecodedFrame::Format::YUYV;
  camera.matrix = ImageColorMatrix::Bt601;
  camera.range = ImageYuvRange::Full;
  runtime::DataflowDecodedFrame other = camera;
  other.matrix = ImageColorMatrix::Bt709;
  other.range = ImageYuvRange::Limited;
  // Input -> the Model's preproc, or a Preproc of the program's colour (`other`'s) -> Output.
  const auto route_of = [&](bool stated) {
    std::vector<std::shared_ptr<Node>> nodes{nodes::Input(declared)};
    if (stated) {
      PreprocOptions o(*model);
      ImageColorOptions program;
      program.matrix = other.matrix;
      program.range = other.range;
      o.input_color = program;
      nodes.push_back(nodes::Preproc(std::move(o)));
    } else {
      for (std::shared_ptr<Node>& node :
           internal::ModelAccess::build_public_preprocess_nodes(*model)) {
        nodes.push_back(std::move(node));
      }
    }
    nodes.push_back(output());
    return nodes;
  };
  // The request's colour_matrix parameter of the route made and planned for `frame`.
  const auto color = [&](bool stated, const runtime::DataflowDecodedFrame& frame,
                         const std::string& what) -> std::string {
    pipeline_internal::DataflowNotCarried why;
    std::optional<si::SimaPluginStaticManifest> manifest;
    try {
      manifest = dataflow_model_manifest(route_of(stated), GraphOptions{}, &why, &frame);
    } catch (const std::exception& e) {
      check(false, what + ": the manifest throws: " + e.what());
      return {};
    }
    check(manifest.has_value(),
          what + ": the manifest: " + pipeline_internal::dataflow_not_carried_sentence(why));
    if (!manifest) {
      return {};
    }
    // The Model's preprocess and a Preproc spell YUYV frames as GStreamer does, "YUY2".
    for (const si::StageStaticSpec& stage : manifest->stages) {
      if (stage.processcvu.graph_name == "preproc") {
        const std::string& spelled = stage.processcvu.input_img_type;
        check(spelled == "YUY2", what + ": the preproc reads " + spelled + " frames, not YUY2");
      }
    }
    const auto route = plan_dataflow_route_stages(*manifest, declared, {}, {}, &why, &frame);
    check(static_cast<bool>(route),
          what + ": declined: " + pipeline_internal::dataflow_not_carried_sentence(why));
    const auto* kernel =
        route ? std::get_if<runtime::DataflowModelStage::Kernel>(&route->stages.front().kind)
              : nullptr;
    for (const client::Parameter& parameter :
         kernel ? kernel->parameters : std::vector<client::Parameter>{}) {
      const auto* scalar = std::get_if<client::ParameterScalar>(&parameter.value.value);
      const auto* text = scalar ? std::get_if<std::string>(&scalar->value) : nullptr;
      if (parameter.name == "color_matrix" && text) {
        return *text;
      }
    }
    check(false, what + ": the preproc request has no color_matrix");
    return {};
  };
  const std::string camera_color = color(false, camera, "a YUYV camera of BT.601 full range");
  const std::string other_color = color(false, other, "a YUYV camera of BT.709 limited range");
  const std::string stated = color(true, camera, "a YUYV camera and the program's input_color");
  check(!camera_color.empty() && camera_color != other_color,
        "the camera's two colours give two requests (" + camera_color + ", " + other_color + ")");
  check(stated == other_color,
        "a program's input_color behind a YUYV camera: its request is the program's colour (" +
            other_color + "), not the camera's (" + camera_color + "): " + stated);
  // No camera's frames: the YUYV preproc that states no colour does not lower.
  pipeline_internal::DataflowNotCarried why;
  std::optional<si::SimaPluginStaticManifest> alone;
  try {
    alone = dataflow_model_manifest(route_of(false), GraphOptions{}, &why);
  } catch (const std::exception& e) {
    check(false, std::string("no camera: the manifest throws: ") + e.what());
  }
  check(
      !alone && why.fact.find("YUYV requires explicit input color") != std::string::npos,
      "no camera: a YUYV preproc without input_color does not lower: " +
          (alone ? std::string("it does") : pipeline_internal::dataflow_not_carried_sentence(why)));
  std::cout << "[accepted] a YUYV camera's frames: the camera's colour " << camera_color
            << ", another camera's " << other_color << ", the program's input_color " << stated
            << "\n";
}

// A program's Preproc with output_dtype "INT8": normalized, the kernel's INT8; without normalize
// the name of the image's own bytes, which the kernel writes as UInt8 and a pull gives as INT8.
void preproc_int8() {
  for (const bool normalize : {true, false}) {
    for (const bool tiled : {false, true}) {
      const std::string what = std::string("a Preproc with output_dtype INT8") +
                               (normalize ? ", normalized" : "") + (tiled ? ", tiled" : "");
      PreprocOptions options;
      options.output_shape = {32, 64, 3};
      options.output_dtype = "INT8";
      options.normalize = normalize;
      options.tessellate = tiled;
      if (tiled) {
        options.set_slice_shape({32, 32, 3});
      }
      Graph graph;
      graph.add(nodes::Input());
      graph.add(nodes::Preproc(options));
      graph.add(nodes::Output());
      pipeline_internal::DataflowNotCarried why;
      TensorList frame{bgr(64, 48)};
      frame.front().semantic.image.emplace().format = ImageSpec::PixelFormat::BGR;
      const std::optional<runtime::DataflowRunConfig> config =
          runtime::plan_dataflow_run(graph, RunOptions{}, {.tensors = frame}, "preproc_int8", &why);
      const auto route = config ? config->inputs.at(0).model : nullptr;
      check(static_cast<bool>(route),
            what + ": declined: " + pipeline_internal::dataflow_not_carried_sentence(why));
      if (!route) {
        continue;
      }
      const auto& kernel =
          std::get<runtime::DataflowModelStage::Kernel>(route->stages.front().kind);
      check(kernel.output.dtype == (normalize ? client::DType::Int8 : client::DType::UInt8),
            what + ": the kernel's own dtype");
      const runtime::DataflowPulledTensor& out = route->output;
      check(out.dtype == TensorDType::Int8 && out.size_bytes == 32U * 64U * 3U,
            what + ": a pull gives INT8");
      check(tiled ? out.tess && out.tess->format.starts_with("MLA_TILED_INT8")
                  : out.format == "EVXX_INT8",
            what + ": and names its format so");
      std::cout << "[accepted] " << what << "\n";
    }
  }
}

// The pool of the Input a Model made (Model::graph with its Input): the one the Model planned from
// where its pre stage runs, on the A65 the MLA's memory, on the EV74 the EV74's. The pre stage's
// kind alone would say the EV74's for both.
void planned_pool(const Model& model) {
  const auto pool_of = [&model](const std::string& target) {
    Model::RouteOptions route;
    route.include_input = true;
    route.include_output = true;
    route.processcvu.pre_run_target = target;
    route.processcvu.post_run_target = "A65";
    const Graph graph = model.graph(route);
    pipeline_internal::DataflowNotCarried why;
    const std::optional<runtime::DataflowRunConfig> config =
        runtime::plan_dataflow_run(graph, RunOptions{}, {}, "planned_pool", &why);
    check(config && config->inputs.size() == 1U,
          "a Model's Input before a pre stage on the " + target +
              ": declined: " + pipeline_internal::dataflow_not_carried_sentence(why));
    return config && !config->inputs.empty() ? config->inputs.front().input.memory_policy
                                             : InputMemoryPolicy::Auto;
  };
  check(pool_of("A65") == sima_test::legacy_input_policy::Dms0,
        "a Model's Input before a pre stage on the A65: its pool is the MLA's memory");
  check(pool_of("EV74") == sima_test::legacy_input_policy::Cma,
        "a Model's Input before a pre stage on the EV74: its pool is the EV74's memory");
  std::cout << "[accepted] the pool a Model planned for its Input\n";
}

void accepted(const Yolo& y, const Ask* resnet) {
  accepts(y.full, "YOLOv8: preprocess, inference, postprocess");
  accepts(y.pre, "YOLOv8: preprocess alone");
  accepts(y.inf, "YOLOv8: inference alone (six heads)");
  accepts(y.nv12_pre, "YOLOv8 of NV12 frames: preprocess alone");
  Ask seeded = y.full;
  seeded.seed = {bgr(1280, 720)};
  accepts(seeded, "YOLOv8 seeded with a 1280x720 frame");
  Ask declared = y.full;
  declared.declared.width = 1280;
  declared.declared.height = 720;
  accepts(declared, "YOLOv8 with a declared 1280x720 frame");
  if (resnet) {
    accepts(*resnet, "canonical transforms on the A65 around the MLA");
  }
}

void route_shape(const Yolo& y, const Ask* resnet) {
  {
    Ask a = y.full;
    a.manifest.stages.clear();
    declines(a, "the model's nodes render no stage", "no stage");
  }
  {
    Ask a = y.pre;
    a.manifest = only(y.pre.manifest, {0, 0});
    declines(a, "two kernel stages in a row", "two kernel stages in a row");
  }
  {
    Ask a = y.full;
    a.manifest.stages[0].payload_kind = si::StagePayloadKind::None;
    a.manifest.stages[0].native_kernel = nullptr;
    declines(a, "is neither an MLA stage nor a kernel stage", "a stage of no kind");
  }
  if (resnet) {
    // A canonical transform alone (Model::preprocess() between the Input and the Output) is a
    // route when the tensor it publishes is dense; one into the MLA's tiled layout is not.
    Ask a = *resnet;
    a.manifest = only(resnet->manifest, {0});
    const auto& pre = *resnet->manifest.stages[0].native_kernel;
    if (!pre.requests.empty() && !pre.requests.front().outputs.empty() &&
        std::holds_alternative<client::Contiguous>(pre.requests.front().outputs.front().layout)) {
      accepts(a, "a kernel stage alone, its output dense");
    } else {
      declines(a, "publishes a tiled or strided tensor as the route's output",
               "a kernel stage alone, its output tiled");
    }
    a.manifest = only(resnet->manifest, {1, 1});
    declines(a, "with 2 MLA stages", "two MLA stages");
    a = *resnet;
    a.manifest.stages[1].physical_inputs[0].size_bytes += 64;
    declines(a, "not one whole buffer handed on", "a stage reads other bytes than are written");
  }
}

void mla(const Yolo& y) {
  const auto mla_stage = [&y](const std::function<void(si::StageStaticSpec&)>& change) {
    Ask a = y.inf;
    change(a.manifest.stages[0]);
    return a;
  };
  declines(mla_stage([](si::StageStaticSpec& s) { s.processmla.model_path.clear(); }),
           "names no model file", "no model file");
  declines(mla_stage([](si::StageStaticSpec& s) { s.processmla.batch_size = 2; }),
           "a batched MLA model (batch 2)", "a batch of 2");
  declines(mla_stage([](si::StageStaticSpec& s) {
             s.physical_inputs.push_back(s.physical_inputs.front());
           }),
           "input buffers", "two input buffers");
  declines(mla_stage([](si::StageStaticSpec& s) {
             s.physical_outputs.push_back(s.physical_outputs.front());
           }),
           "output buffers are not listed in the model's order",
           "a second output buffer with the first one's index");
  declines(mla_stage([](si::StageStaticSpec& s) { s.physical_outputs.clear(); }),
           "it writes 0 output buffers", "no output buffer");
  declines(mla_stage([](si::StageStaticSpec& s) { s.logical_outputs.clear(); }), "(0 tensors)",
           "no published tensor");
  declines(mla_stage([](si::StageStaticSpec& s) { s.logical_inputs[0].dtype = "NO_IN_DTYPE"; }),
           "the dtype 'NO_IN_DTYPE' of its input is not a tensor dtype of Core",
           "an input dtype without a Core dtype");
  declines(mla_stage([](si::StageStaticSpec& s) { s.logical_inputs[0].byte_offset = 16; }),
           "is not one whole buffer", "an offset input");
  declines(mla_stage([](si::StageStaticSpec& s) { s.logical_outputs[1].dtype = "NO_OUT_DTYPE"; }),
           "the dtype 'NO_OUT_DTYPE' of the MLA stage's published tensor",
           "an output dtype without a Core dtype");
  declines(mla_stage([](si::StageStaticSpec& s) {
             s.logical_outputs[2].byte_offset =
                 static_cast<std::int64_t>(s.physical_outputs[0].size_bytes);
           }),
           "does not lie in its output buffer", "a head outside the buffer");
  declines(mla_stage([](si::StageStaticSpec& s) { s.logical_outputs[1].logical_index = 7; }),
           "is not published in the stage's logical order", "heads out of order");
  {
    // Six heads read by a kernel stage that is not BoxDecode's program: the stage is planned as
    // any kernel stage, from its recorded requests, which a decode does not have.
    Ask a = y.full;
    recipe_of(a.manifest, 2).boxdecode_program.reset();
    declines(a, "records no kernel request", "six heads read by another kernel");
  }
}

void frames(const Yolo& y) {
  {
    Ask a = y.pre;
    a.seed = {bgr(1280, 720), bgr(1280, 720)};
    declines(a, "the seed is several tensors", "a seed of two tensors");
  }
  {
    Ask a = y.nv12_pre;
    a.seed = {bgr(1280, 720)};
    declines(a, "the seed is not an NV12 frame", "a packed seed for NV12 frames");
  }
  {
    Ask a = y.pre;
    a.seed = {nv12(1280, 720)};
    declines(a, "the seed is a planar image", "an NV12 seed for packed frames");
  }
  {
    Ask a = y.pre;
    std::vector<float> values(16U * 16U * 3U, 0.F);
    Tensor f = Tensor::from_vector(values, {16, 16, 3}, TensorMemory::CPU);
    f.layout = TensorLayout::HWC;
    a.seed = {f};
    declines(a, "the seed is not a packed UInt8 image", "a float seed");
  }
  {
    Ask a = y.pre;
    Tensor padded = bgr(1280, 720);
    padded.strides_bytes = {1280 * 3 + 64, 3, 1};
    a.seed = {padded};
    accepts(a, "a seed with padded rows (copied into the slot tight)");
  }
  {
    Ask a = y.pre;
    a.declared.dtype = TensorDType::UInt8;
    a.declared.shape = {720, 1280};
    declines(a, "the Input's declared shape is not a UInt8 frame", "a declared shape of rank 2");
    a = y.nv12_pre;
    a.declared.dtype = TensorDType::UInt8;
    a.declared.shape = {720, 1280, 3};
    declines(a, "declares a tensor shape where the model reads NV12 frames",
             "a declared shape for NV12 frames");
    a = y.pre;
    a.declared.dtype = TensorDType::UInt8;
    a.declared.shape = {-1, -1, 3};
    a.declared.max_shape = {5};
    declines(a, "max_shape is not the bound of a frame", "a max_shape that is no frame");
  }
}

void image(const Yolo& y) {
  const auto pre_stage = [&y](const std::function<void(si::StageStaticSpec&)>& change) {
    Ask a = y.pre;
    change(a.manifest.stages[0]);
    return a;
  };
  declines(pre_stage([](si::StageStaticSpec& s) { s.processcvu.graph_name = "resize"; }),
           "is an image stage with per-frame geometry", "an image stage other than preproc");
  {
    // Behind an MLA stage of one tensor (of six, the stage behind would have to be BoxDecode).
    Ask a = y.full;
    a.manifest = only(y.full.manifest, {1, 0});
    a.manifest.stages[0].logical_outputs.resize(1);
    declines(a, "is an image stage with per-frame geometry", "the image preproc behind the MLA");
  }
  for (const char* format : {"I420", "GRAY8"}) {
    Ask a = pre_stage([format](si::StageStaticSpec& s) { s.processcvu.input_img_type = format; });
    a.seed.clear();
    a.declared.max_width = 1280;
    a.declared.max_height = 720;
    accepts(a, std::string(format) + " frames");
    // Nothing says the frame's channels: they are the format's.
    const auto route =
        plan_dataflow_route_stages(a.manifest, a.declared, a.seed, a.ev74_obstacle, nullptr);
    const std::size_t pixels = 1280U * 720U;
    check(route && route->input_bytes == (format[0] == 'I' ? pixels * 3U / 2U : pixels),
          std::string(format) + " frames: the bytes of the largest frame");
  }
  declines(pre_stage([](si::StageStaticSpec& s) { s.processcvu.input_img_type = "NV16"; }),
           "it reads NV16 frames, where a pushed image is RGB, BGR, GRAY8, NV12 or I420: push an "
           "NV16 frame as NV12",
           "NV16 frames");
  declines(pre_stage([](si::StageStaticSpec& s) { s.processcvu.batch_size = 2; }),
           "has a batch of 2", "a batched image stage");
  {
    Ask a = y.pre;
    recipe_of(a.manifest, 0).constant_data.push_back(std::byte{0});
    declines(a, "has several outputs, variants, constants or private buffers",
             "an image stage with constants");
  }
  declines(pre_stage([](si::StageStaticSpec& s) { s.processcvu.resolved_exec_backend = "A65"; }),
           "the stage's image policy does not check", "an image policy that does not check");
  {
    Ask a = y.pre;
    a.declared.max_width = 640;
    a.declared.max_height = 360;
    a.seed = {bgr(1280, 720)};
    declines(a, "the Input declares as its largest", "a seed above the declared bound");
  }
  {
    Ask a = y.nv12_pre;
    a.declared.max_width = 1280;
    a.declared.max_height = 720;
    a.seed = {nv12(641, 360)};
    declines(a, "frame (the seed) is not one the stage takes", "an NV12 seed of an odd width");
  }
  {
    Ask a = y.pre;
    a.declared.width = 100000;
    a.declared.height = 100000;
    declines(a, "frame (the Input's declaration) is not one the stage takes",
             "a declared size the stage does not take");
  }
  {
    Ask a = y.pre;
    a.seed = {bgr(1280, 720, 4)};
    declines(a, "the seed has 4 channels where the model's BGR input has 3",
             "a seed of four channels");
  }
  {
    // The chroma plane's alignment the kernel asks divides every even-sized luma plane (an
    // NV12 bound is even): a bound of 1918x1078, whose luma plane is four times an odd number of
    // bytes, plans. The planner's alignment decline guards a contract the Kernels package does
    // not give today.
    Ask a = y.nv12_pre;
    a.declared.max_width = 1918;
    a.declared.max_height = 1078;
    accepts(a, "an NV12 bound of 1918x1078");
  }
  declines(pre_stage([](si::StageStaticSpec& s) { s.logical_outputs[0].dtype = "FP32"; }),
           "the published tensor's dtype 'FP32' is not the kernel's: set "
           "PreprocOptions::output_dtype to \"INT8\" or \"BF16\"",
           "a published dtype other than the kernel's");
  declines(pre_stage([](si::StageStaticSpec& s) { s.logical_outputs[0].byte_offset = 64; }),
           "is not the kernel's whole output buffer", "a published view inside the buffer");
  if (y.pre.manifest.stages[0].logical_outputs[0].publication_relation ==
      si::PublicationViewRelation::PackedStorage) {
    declines(pre_stage([](si::StageStaticSpec& s) {
               s.logical_outputs[0].publication_relation = si::PublicationViewRelation::Identity;
             }),
             "publishes its tiled output as another view than its packed storage",
             "a tiled output published as a view");
  } else {
    std::cout << "[image] the model's preproc writes a dense tensor: the decline of a tiled output "
                 "published as a view is not run\n";
  }
}

void boxdecode(const Yolo& y) {
  const auto decode =
      [&y](const std::function<void(si::StageStaticSpec&, si::KernelStageRecipe&)>& change) {
        Ask a = y.full;
        si::KernelStageRecipe& recipe = recipe_of(a.manifest, 2);
        change(a.manifest.stages[2], recipe);
        return a;
      };
  {
    Ask a = y.full;
    a.manifest = only(y.full.manifest, {2});
    declines(a,
             "required resize-mode metadata is missing: the model's input says nothing about the "
             "image it was made from. Set Model::Options::boxdecode_original_width",
             "BoxDecode on heads without facts");
    a.manifest = only(y.full.manifest, {1, 2, 2});
    declines(a, "it is not the route's last stage: BoxDecode publishes", "BoxDecode not last");
  }
  // The decode families: a (profile, task) pair runs once a device row has shown its wire
  // byte-equal to GStreamer's; the stage's shape is the same for all of them.
  for (const char* profile : {"yolo_dfl_obb_v1", "yolo26_obb_v1", "yolo26_v1", "yolox_v1",
                              "detr_v1", "ssd_multiclass_v1"}) {
    accepts(decode([profile](si::StageStaticSpec&, si::KernelStageRecipe& r) {
              r.boxdecode_program->profile = profile;
            }),
            std::string("the decode family ") + profile + "/detection");
  }
  accepts(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.boxdecode_program->profile = "yolo26_v1";
            r.boxdecode_program->task = "pose";
          }),
          "the decode family yolo26_v1/pose");
  accepts(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.boxdecode_program->profile = "yolo26_v1";
            r.boxdecode_program->task = "segmentation";
          }),
          "the decode family yolo26_v1/segmentation");
  // The wire tags develop #1442 publishes for the box family (contracts::boxdecode_output_format):
  // the stage publishes them as the recipe names them; a tag outside the family is declined.
  accepts(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.boxdecode_program->profile = "yolo26_v1";
            r.boxdecode_program->task = "pose";
            r.output_format = "BBOX_POSE";
          }),
          "the decode family yolo26_v1/pose with its wire tag BBOX_POSE");
  accepts(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.boxdecode_program->profile = "yolo26_v1";
            r.boxdecode_program->task = "segmentation";
            r.output_format = "BBOX_SEGMENTATION";
          }),
          "the decode family yolo26_v1/segmentation with its wire tag BBOX_SEGMENTATION");
  for (const char* wire : {kFeatureFormatPointsV1, kFeatureFormatLegacyA65V0}) {
    accepts(decode([wire](si::StageStaticSpec&, si::KernelStageRecipe& r) {
              r.boxdecode_program->profile = "a65_v1";
              r.boxdecode_program->task = "features";
              r.output_format = wire;
            }),
            std::string("the decode family a65_v1/features with its wire tag ") + wire);
  }
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.output_format = "BBOX_UNKNOWN";
           }),
           "it publishes another wire than BBOX, BBOX_POSE, BBOX_SEGMENTATION, "
           "BBOX_SEGMENTATION_POSE, BBOX_OBB_V1, FEATURE_POINTS_V1 or "
           "FEATURE_POINTS_LEGACY_A65_V0 ('BBOX_UNKNOWN')",
           "a wire tag outside the box family");
  for (const char* profile :
       {"ssd_v1", "yolov5_v1", "yolov6_v1", "yolov7_v1", "yolox_seg_pose_v1"}) {
    declines(decode([profile](si::StageStaticSpec&, si::KernelStageRecipe& r) {
               r.boxdecode_program->profile = profile;
             }),
             "the BoxDecode stage runs the decode families yolo_dfl_v1/detection",
             std::string("a decode family without a device row: ") + profile);
  }
  // A decode that takes each frame's affine: a detection profile behind a frame-geometry source
  // (develop #1509), and the oriented-box families on frames whose letterbox has one scale for
  // both axes, or two that differ by its rounding to whole pixels.
  accepts(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.boxdecode_program->geometry.complete_geometry = true;
          }),
          "a detection decode that takes each frame's affine");
  const auto oriented = [](const Ask& route, int width, int height) {
    Ask a = route;
    auto& program = *recipe_of(a.manifest, 2).boxdecode_program;
    program.profile = "yolo_dfl_obb_v1";
    program.geometry.complete_geometry = true;
    program.geometry.uniform_transform_required = true;
    a.declared.width = width;
    a.declared.height = height;
    return a;
  };
  accepts(oriented(y.full, 1280, 720), "oriented boxes on 1280x720 frames (one scale)");
  accepts(oriented(y.full, 642, 362),
          "oriented boxes on 642x362 frames (the letterbox rounded to whole pixels)");
  declines(oriented(y.stretched, 1280, 720),
           "oriented boxes require equal authoritative affine scales",
           "oriented boxes on 1280x720 frames stretched onto the canvas (two scales)");
  for (const char* task : {"pose", "segmentation", "segmentation_pose"}) {
    declines(decode([task](si::StageStaticSpec&, si::KernelStageRecipe& r) {
               r.boxdecode_program->task = task;
             }),
             std::string("task '") + task + "': the BoxDecode stage runs the decode families",
             std::string("a task without a device row: ") + task);
  }
  // A head stated as a strided tensor of which the kernel reads neither its own extent nor its
  // rows whole (here: rows pitched far wider than the bytes the kernel reads).
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             client::TensorSpec& head = r.boxdecode_program->request.inputs.front();
             const std::size_t rank = head.shape.size();
             client::Strided pitched;
             std::int64_t pitch = 1024;
             for (std::size_t axis = rank; axis-- > 0U;) {
               pitched.strides_bytes[axis] = axis + 1U == rank ? 4 : pitch;
               pitch = axis + 1U == rank ? pitch : pitch * head.shape[axis];
             }
             head.layout = pitched;
           }),
           "the Kernels package refused the request",
           "a strided head whose kernel reads neither of its two byte counts");
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.boxdecode_program->write = nullptr;
           }),
           "publishes another wire than BBOX", "no wire serializer");
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members.push_back(r.members.front());
           }),
           "detess invocations in front of the decode", "a detess member");
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) { r.members.pop_back(); }),
           "runs 1 invocations where it runs the decode and its serializer",
           "a decode without its serializer");
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.constant_data.push_back(std::byte{0});
           }),
           "is not one decode on the A65", "a decode with constants");
  declines(decode([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.logical_inputs[1].physical_index = 1;
           }),
           "reads an input buffer the stage does not have", "a head in a second input buffer");
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.boxdecode_program->geometry.resize = simaai::neat::ResizeMode::Stretch;
           }),
           "are not ones the decode takes", "frames the decode does not take");
  {
    // Without the image preproc in front each pushed frame's own facts give its geometry, where
    // they reach the decode; otherwise it is the decode's own when it takes neither each frame's
    // size nor its resize mode.
    Ask a = y.full;
    a.manifest = only(y.full.manifest, {1, 2});
    const auto& program = *y.full.manifest.stages[2].native_kernel->boxdecode_program;
    if (program.size_from_frame || program.resize_required) {
      declines(a, "the route has no image preproc stage in front", "BoxDecode without frames");
    } else {
      accepts(a, "BoxDecode of a fixed original size without the image preproc");
    }
    pipeline_internal::DataflowNotCarried why;
    const auto pushed = plan_dataflow_route_stages(
        a.manifest, a.declared, a.seed, a.ev74_obstacle, &why, nullptr, {}, false, {},
        std::make_shared<runtime::DataflowDecodeGeometries>());
    check(pushed &&
              std::get<runtime::DataflowModelStage::Kernel>(pushed->stages.at(1).kind).variants ==
                  runtime::DataflowModelStage::Kernel::Variants::DecodeByWord,
          "BoxDecode of pushed tensors: a decode per frame's geometry" + why.fact);
  }
  {
    // Another kernel's executable under the decode's request: the route plans the kernel from
    // the request (soc::Kernel::make), so a contract other than the request's does not arise.
    Ask a = y.full;
    const client::KernelExecutable preproc =
        y.full.manifest.stages[0].native_kernel->members[0].executable;
    recipe_of(a.manifest, 2).members[0].executable = preproc;
    accepts(a, "a decode under another kernel's executable (planned from its request)");
  }
  declines(decode([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[0].inputs[0].source = client::TensorStagePortSource::Constant;
           }),
           "reads a private buffer", "a head from a private buffer");
  declines(decode([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.logical_inputs[0].byte_offset =
                 static_cast<std::int64_t>(s.physical_inputs[0].size_bytes);
           }),
           "does not lie in the output buffer of", "a head outside the buffer");
  declines(decode([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.logical_inputs[1].byte_offset = s.logical_inputs[0].byte_offset;
           }),
           "shares bytes with another head", "two heads on the same bytes");
  declines(decode([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.logical_outputs[0].size_bytes = 1;
           }),
           "is not the wire of", "a published output that is not the wire");
}

// Where BoxDecode reads each head of `ask`: in the MLA output buffer of the name the head's own
// input buffer has (which the planner does not read), at the head's place in it, the tensor of the
// decode's request, and no two heads in one place.
void check_heads(const Ask& ask, const std::string& what) {
  pipeline_internal::DataflowNotCarried why;
  const auto route = plan_dataflow_route_stages(ask.manifest, ask.declared, ask.seed,
                                                ask.ev74_obstacle, &why, ask.decoded);
  check(static_cast<bool>(route),
        what + ": declined: " + pipeline_internal::dataflow_not_carried_sentence(why));
  if (!route) {
    return;
  }
  const si::StageStaticSpec& mla = ask.manifest.stages.at(1);
  const si::StageStaticSpec& decode = ask.manifest.stages.at(2);
  const auto& model = std::get<runtime::DataflowModelStage::Mla>(route->stages.at(1).kind);
  const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(route->stages.at(2).kind);
  const std::vector<client::TensorStagePort>& ports = decode.native_kernel->members.front().inputs;
  check(kernel.packed_inputs.size() == ports.size() &&
            route->stages[1].output_bytes == route->stages[2].input_bytes,
        what + ": every head is a view of the MLA stage's output port");
  check(model.output_buffers.size() ==
            (mla.physical_outputs.size() > 1U ? mla.physical_outputs.size() : 0U),
        what + ": the MLA stage's output buffers");
  check(!route->frames ||
            kernel.variants == runtime::DataflowModelStage::Kernel::Variants::DecodeByWord,
        what + ": frames of a changing size: a decode per frame size");
  for (std::size_t h = 0; h < ports.size() && h < kernel.packed_inputs.size(); ++h) {
    const si::LogicalInputStaticSpec& head = decode.logical_inputs.at(ports[h].tensor);
    const auto input = std::find_if(
        decode.physical_inputs.begin(), decode.physical_inputs.end(),
        [&](const auto& buffer) { return buffer.physical_index == head.physical_index; });
    const auto output = std::find_if(
        mla.physical_outputs.begin(), mla.physical_outputs.end(),
        [&](const auto& buffer) { return buffer.segment_name == input->segment_name; });
    const std::string which = what + ": head " + std::to_string(h) + " (" + head.logical_name + ")";
    check(output != mla.physical_outputs.end(), which + " has an output buffer of its name");
    if (output == mla.physical_outputs.end()) {
      continue;
    }
    const std::size_t begin =
        model.output_buffers.empty()
            ? 0U
            : model.output_buffers.at(static_cast<std::size_t>(output->physical_index)).offset;
    const runtime::DataflowModelStage::View& view = kernel.packed_inputs[h];
    check(view.offset == begin + static_cast<std::size_t>(head.byte_offset) &&
              view.offset + view.bytes <= begin + output->size_bytes,
          which + " is read at " + std::to_string(view.offset) + ", not at " +
              std::to_string(head.byte_offset) + " of the buffer at " + std::to_string(begin));
    check(view.tensor.shape == head.shape, which + " is read with the shape of another head");
  }
  std::cout << "[accepted] " << what << ": " << route->text << "\n";
}

// BoxDecode behind a model that writes its heads into one output buffer or into several: each head
// is read in the buffer the manifest names, whatever the buffers' order; and each decline of a head
// whose buffer the manifest does not name, or names in two ways.
void heads(const Yolo& y) {
  check_heads(y.full, "the package's heads");
  Ask nv12 = y.nv12_full;
  nv12.seed = {::nv12(1280, 720)};
  check_heads(nv12, "the package's heads, NV12 frames");
  Ask several = y.full;
  for (const auto& [form, what] :
       {std::pair{HeadBuffers::One, "six heads in one output buffer"},
        std::pair{HeadBuffers::EachReversed, "six heads in buffers in the opposite order"},
        std::pair{HeadBuffers::Each, "six heads in an output buffer each"}}) {
    several.manifest = with_heads(y.full.manifest, form);
    check_heads(several, what);
    Ask fixed = several;
    fixed.declared.width = 1280;
    fixed.declared.height = 720;
    check_heads(fixed, std::string(what) + ", frames of a declared size");
  }
  const auto decode = [&several](const std::function<void(si::StageStaticSpec&)>& change) {
    Ask a = several;
    change(a.manifest.stages[2]);
    return a;
  };
  // The first head fits in the fourth one's buffer: only the stage's own index says it is
  // another's.
  declines(decode([](si::StageStaticSpec& s) {
             std::swap(s.physical_inputs[0].model_carrier_id,
                       s.physical_inputs[3].model_carrier_id);
           }),
           "is in output buffer 3 of the MLA stage by its carrier and in output buffer 0 by its "
           "index",
           "two heads in each other's buffers by their carriers");
  declines(decode([](si::StageStaticSpec& s) {
             std::swap(s.physical_inputs[0].source_physical_index,
                       s.physical_inputs[3].source_physical_index);
           }),
           "is in output buffer 0 of the MLA stage by its carrier and in output buffer 3 by its "
           "index",
           "two heads in each other's buffers by their indices");
  declines(decode([](si::StageStaticSpec& s) { s.physical_inputs[2].model_carrier_id.reset(); }),
           "none of the 6 output buffers the MLA stage", "a head whose buffer names no carrier");
  declines(decode([](si::StageStaticSpec& s) { s.physical_inputs[2].model_carrier_id = 1000U; }),
           "none of the 6 output buffers the MLA stage",
           "a head in a carrier the MLA does not write");
  declines(decode([](si::StageStaticSpec& s) { s.physical_inputs.pop_back(); }),
           "reads an input buffer the stage does not have", "a head without its input buffer");
  declines(decode([](si::StageStaticSpec& s) { s.logical_inputs[4].byte_offset = 64; }),
           "does not lie in output buffer 4 of", "a head that ends past its buffer");
  declines(decode([](si::StageStaticSpec& s) {
             s.logical_inputs[1].physical_index = s.logical_inputs[0].physical_index;
           }),
           "shares bytes with another head", "two heads in one place of one buffer");
}

void kernel(const Yolo& y, const Ask* resnet) {
  {
    Ask a = y.full;
    a.ev74_obstacle = "the EV74 is running with firmware 'simaai_cvu'";
    declines(a,
             "is not carried by the Dataflow backend on this board: the EV74 is running with "
             "firmware 'simaai_cvu', and the Dataflow backend runs EV74 kernels on the firmware "
             "'sima-neat-native-cvu-fw' only",
             "an EV74 kernel stage on the stock firmware");
    // The board's fact is an error of its own: its code, and a second remedy.
    const pipeline_internal::DataflowNotCarried board = ask_planner(a);
    check(board.code != nullptr && std::string(board.code) == error_codes::kDispatcherUnavailable &&
              board.remedy == pipeline_internal::DataflowRemedy::BackendOrFirmware,
          "the stock firmware: infra.dispatcher_unavailable, with the firmware as a remedy");
    check(board.subject.rfind("stage 0 '", 0) == 0 &&
              board.subject.find("(kernel preproc on the EV74)") != std::string::npos,
          "the stock firmware: the subject is the stage, its kind and target: " + board.subject);
    try {
      pipeline_internal::throw_dataflow_not_carried("Graph::build", board);
      check(false, "throw_dataflow_not_carried returned");
    } catch (const NeatError& e) {
      const std::string text = e.what();
      check(text.rfind("[infra.dispatcher_unavailable] Graph::build: stage 0 '", 0) == 0,
            "the stock firmware: the error's head: " + text);
      check(text.find("only.\nHint: To run this program on the GStreamer backend, ") !=
                    std::string::npos &&
                text.find(" Or select the Kernels firmware on the board (package "
                          "simaai-kernels-firmware) and start the program again.") !=
                    std::string::npos,
            "the stock firmware: the fact, then both remedies: " + text);
    }
  }
  if (!resnet) {
    std::cout << "[kernel] the canonical-transform rows need --resnet-package, "
                 "SIMA_TEST_MODEL_PACKAGE or SIMA_RESNET50_TAR: not run\n";
    return;
  }
  const auto pre =
      [resnet](const std::function<void(si::StageStaticSpec&, si::KernelStageRecipe&)>& change) {
        Ask a = *resnet;
        si::KernelStageRecipe& recipe = recipe_of(a.manifest, 0);
        change(a.manifest.stages[0], recipe);
        return a;
      };
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members.push_back(r.members.front());
           }),
           "records no kernel request", "two kernel invocations, one request");
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members.push_back(r.members.front());
             r.requests.push_back(r.requests.front());
           }),
           "writes bytes that another tensor of the stage's kernels has",
           "two kernel invocations that write one tensor");
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) { r.requests.clear(); }),
           "records no kernel request", "no recorded request");
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[0].inputs.push_back(r.members[0].inputs.front());
           }),
           "is not the one its request states", "a kernel of another input than its request");
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[0].inputs[0].byte_offset = 64;
           }),
           " bytes at 64 of a tensor of ", "a kernel reading past the pushed tensor");
  {
    // As for the decode: the kernel is planned from its request, not the recorded executable.
    Ask a = *resnet;
    const client::KernelExecutable decode =
        y.full.manifest.stages[2].native_kernel->members[0].executable;
    recipe_of(a.manifest, 0).members[0].executable = decode;
    accepts(a, "a kernel under another kernel's executable (planned from its request)");
  }
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.requests[0].inputs[0].dtype = client::DType::Float16;
           }),
           "a tensor's dtype has no Core dtype", "a Float16 input");
  declines(pre([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.requests[0].inputs[0].layout = client::Strided{};
           }),
           "the Kernels package refused the request", "a first input with no strides stated");
  {
    Ask a = *resnet;
    si::StageStaticSpec& post = a.manifest.stages[2];
    post.logical_outputs[0].dtype = post.logical_outputs[0].dtype == "INT8" ? "FP32" : "INT8";
    declines(a, "not the kernel's", "a published dtype other than the kernel's");
    a = *resnet;
    a.manifest.stages[2].logical_outputs[0].byte_offset = 1 << 30;
    declines(a, "does not lie in what the kernels write", "a published output outside");
  }
}

// A post stage of several invocations: YOLOv8 with BoxDecode off, its tensors in and out (the
// model package's default post stage: one dequantization per head of the MLA's buffer).
struct Invocations {
  Ask a65, ev74;
};

void invocations(const Invocations& v) {
  const si::StageStaticSpec& post = v.a65.manifest.stages.at(2);
  const si::KernelStageRecipe& recipe = *post.native_kernel;
  const std::size_t n = recipe.members.size();
  check(n == 6U && post.logical_outputs.size() == n,
        "YOLOv8 without BoxDecode: a post stage of six invocations, six published tensors");
  accepts(v.a65, "YOLOv8 without BoxDecode: six dequantizations on the A65 behind the MLA");
  accepts(v.ev74, "YOLOv8 without BoxDecode: six dequantizations on the EV74 behind the MLA");
  const auto change =
      [&v](const std::function<void(si::StageStaticSpec&, si::KernelStageRecipe&)>& edit) {
        Ask a = v.a65;
        edit(a.manifest.stages[2], recipe_of(a.manifest, 2));
        return a;
      };
  accepts(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
            r.members[3].dependencies.push_back(1);
          }),
          "an invocation ordered behind another whose output it does not read");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.constant_data.push_back(std::byte{0});
             r.members[3].inputs[0].source = client::TensorStagePortSource::Constant;
           }),
           "reads a constant beside the MLA's output", "an invocation reading a constant");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[2].inputs[0].source = client::TensorStagePortSource::Output;
           }),
           "reads another kernel's output", "an invocation reading the stage's output");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[1].inputs.push_back(r.members[1].inputs.front());
           }),
           "is not the one its request states", "an invocation of two inputs");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[4].outputs[0].tensor = r.members[3].outputs[0].tensor;
           }),
           "writes bytes that another tensor of the stage's kernels has",
           "two invocations writing one tensor");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) { r.requests.pop_back(); }),
           "records no kernel request", "a request missing");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.private_buffers.push_back(si::PhysicalBufferStaticSpec{});
           }),
           "per-frame variants or private buffers", "a private buffer");
  accepts(
      change([](si::StageStaticSpec& s, si::KernelStageRecipe&) { s.logical_outputs.pop_back(); }),
      "five published tensors of six written");
  const bool one_buffer = v.a65.manifest.stages[1].physical_outputs.size() == 1U;
  declines(change([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.physical_inputs[3].source_byte_offset = 1 << 30;
           }),
           one_buffer ? "does not lie in the output buffer" : "none of the 6 output buffers",
           "a head outside the MLA's buffer");
  if (one_buffer) {
    declines(change([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
               s.physical_inputs[1].source_physical_index = 1;
             }),
             "reads output buffer 1 of the MLA stage", "a head in a second MLA buffer");
  }
  declines(change([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             const std::string& was = s.logical_outputs[2].dtype;
             s.logical_outputs[2].dtype = was == "int8" || was == "INT8" ? "float32" : "int8";
           }),
           "not the kernel's", "a published dtype other than the kernel's");
  {
    Ask a = v.a65;
    a.manifest = only(v.a65.manifest, {2});
    if (!one_buffer) { // each is pushed at the place where the MLA stage publishes it
      accepts(a, "the heads' dequantizations alone (a buffer each)");
      const auto route = plan_dataflow_route_stages(a.manifest, a.declared, a.seed, "", nullptr);
      for (std::size_t i = 0; route && i < n; ++i) {
        const auto& head = v.a65.manifest.stages[1].logical_outputs[i];
        check(route->inputs.at(i).name == head.logical_name, "another head at a place");
      }
      auto& buffers = a.manifest.stages[0].physical_inputs;
      buffers[4].model_carrier_id = buffers[1].model_carrier_id;
      declines(a, "are not the 6 tensors the application pushes", "two heads of one carrier");
      return;
    }
    declines(a, "is not the whole of a buffer of the stage",
             "the heads' dequantizations alone (views of one buffer)");
  }
}

// A model of several inputs: its pre stage of one invocation per input and its MLA stage of as
// many input buffers, with the pre stage on the EV74 and on the A65, and its sub-routes.
struct Inputs {
  Ask ev74, a65, pre, inf, pre_inf;
};

// A batched model (Ask of its whole route, the pre stage on the EV74).
void batch(const Ask& full) {
  const si::StageStaticSpec& pre = full.manifest.stages.at(0);
  const si::StageStaticSpec& mla = full.manifest.stages.at(1);
  const int entries = std::max(mla.processmla.batch_size, mla.processmla.batch_sz_model);
  check(entries > 1 && mla.physical_inputs.size() == pre.physical_outputs.size() * entries &&
            mla.physical_outputs.size() == static_cast<std::size_t>(entries),
        "a batched model: an MLA input buffer per batch entry of each pre output, an output "
        "buffer per entry");
  std::cout << "[batch] batch " << entries << ", " << pre.physical_outputs.size()
            << " pre outputs, " << mla.physical_inputs.size() << " MLA input buffers, "
            << mla.physical_outputs.size() << " MLA output buffers\n";
  accepts(full, "a batched model of several inputs, pre, inference and post");
  const auto change_mla = [&full](const std::function<void(si::StageStaticSpec&)>& edit) {
    Ask a = full;
    edit(a.manifest.stages[1]);
    return a;
  };
  declines(
      change_mla([](si::StageStaticSpec& s) { s.physical_inputs[1].source_byte_offset += 64; }),
      "the entries are not equal parts of it, back to back",
      "a batch entry that is not where its part of the output begins");
  declines(change_mla([](si::StageStaticSpec& s) {
             s.physical_inputs[1].size_bytes -= 64;
             s.logical_inputs[1].size_bytes -= 64;
           }),
           "the entries are not equal parts of it, back to back",
           "a batch entry of another size than its part of the output");
  declines(
      change_mla([](si::StageStaticSpec& s) { s.physical_inputs[1].model_carrier_id.reset(); }),
      "is a batch entry of no one output", "a batch entry without the output's carrier");
  declines(change_mla([](si::StageStaticSpec& s) { s.physical_inputs[1].segment_name += "x"; }),
           "is a batch entry of no one output", "a batch entry not numbered");
  declines(
      change_mla([](si::StageStaticSpec& s) { s.physical_outputs[1].source_byte_offset += 64; }),
      "does not lie in", "output buffers of one carrier that are not back to back");
  declines(change_mla([](si::StageStaticSpec& s) {
             s.physical_outputs[1].model_carrier_id =
                 *s.physical_outputs[1].model_carrier_id + 1000U;
           }),
           "does not lie in", "output buffers of two carriers read as one tensor");
}

void inputs(const Inputs& v) {
  const si::StageStaticSpec& pre = v.ev74.manifest.stages.at(0);
  const si::StageStaticSpec& mla = v.ev74.manifest.stages.at(1);
  const std::size_t n = pre.native_kernel->members.size();
  check(n > 1U && pre.physical_inputs.size() == n && pre.physical_outputs.size() == n &&
            mla.physical_inputs.size() == n,
        "a model of several inputs: a pre stage of one invocation per input, an MLA stage of as "
        "many input buffers");
  std::cout << "[inputs] " << n << " inputs:";
  for (std::size_t k = 0; k < n; ++k) {
    std::cout << " stage input " << k << " = the model's input "
              << pre.physical_inputs[k].source_physical_index << " ("
              << pre.physical_inputs[k].size_bytes << " -> " << pre.physical_outputs[k].size_bytes
              << " bytes, the MLA reads " << mla.physical_inputs[k].size_bytes << ");";
  }
  std::cout << "\n";
  {
    // Inference alone: what the manifest says of the MLA's input buffers when the application
    // pushes them (printed; the route is not carried).
    const si::StageStaticSpec& alone = v.inf.manifest.stages.at(0);
    std::cout << "[inputs] inference alone:";
    for (const si::PhysicalBufferStaticSpec& buffer : alone.physical_inputs) {
      std::cout << " buffer " << buffer.physical_index << " source " << buffer.source_physical_index
                << " at " << buffer.source_byte_offset << " " << buffer.size_bytes << " bytes '"
                << buffer.segment_name << "' address source "
                << static_cast<int>(buffer.address_source) << ";";
    }
    for (const si::LogicalInputStaticSpec& tensor : alone.logical_inputs) {
      std::cout << " tensor " << tensor.logical_index << " in buffer " << tensor.physical_index
                << " " << tensor.dtype << " " << tensor.size_bytes << " bytes '"
                << tensor.logical_name << "';";
    }
    for (const si::InputBindingStaticSpec& binding : alone.input_bindings) {
      std::cout << " binding " << binding.local_logical_input_index << " <- output "
                << binding.src_physical_output_index << " ('" << binding.source_segment_name
                << "');";
    }
    std::cout << "\n";
  }
  accepts(v.ev74, "several inputs: the pre stage on the EV74");
  accepts(v.a65, "several inputs: the pre stage on the A65");
  accepts(v.pre_inf, "several inputs: preprocess and inference");
  accepts(v.pre, "several inputs: preprocess alone");
  declines(v.inf, "that the application pushes", "an MLA stage of several inputs first");
  const auto change =
      [&v](const std::function<void(si::StageStaticSpec&, si::KernelStageRecipe&)>& edit) {
        Ask a = v.ev74;
        edit(a.manifest.stages[0], recipe_of(a.manifest, 0));
        return a;
      };
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[0].inputs.push_back(r.members[0].inputs.front());
           }),
           "is not the one its request states", "a pre invocation of two inputs");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) { r.requests.pop_back(); }),
           "records no kernel request", "a pre request missing");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.private_buffers.push_back(si::PhysicalBufferStaticSpec{});
           }),
           "per-frame variants or private buffers", "a private buffer in front");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[1].inputs[0].tensor = r.members[0].inputs[0].tensor;
           }),
           "none of its kernels reads its input tensor", "two invocations reading one input");
  declines(change([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.physical_inputs[1].source_physical_index =
                 s.physical_inputs[0].source_physical_index;
           }),
           "tensors the application pushes, one each", "two stage inputs of one model input");
  declines(change([](si::StageStaticSpec&, si::KernelStageRecipe& r) {
             r.members[1].outputs[0].byte_offset = 64;
           }),
           "is not the whole of a buffer that the MLA stage reads",
           "an invocation writing at an offset");
  declines(change([](si::StageStaticSpec& s, si::KernelStageRecipe&) {
             s.physical_outputs[1].size_bytes += 64;
           }),
           "is not the whole of a buffer that the MLA stage reads",
           "an output buffer longer than the kernel writes");
  const auto change_mla = [&v](const std::function<void(si::StageStaticSpec&)>& edit) {
    Ask a = v.ev74;
    edit(a.manifest.stages[1]);
    return a;
  };
  declines(change_mla([](si::StageStaticSpec& s) { s.input_bindings.pop_back(); }),
           "is bound to no one output buffer", "an MLA input without a binding");
  declines(change_mla([](si::StageStaticSpec& s) {
             s.input_bindings[1].src_physical_output_index = 1 << 20;
           }),
           "is bound to no one output buffer", "an MLA input bound to an output that is not there");
  declines(change_mla([](si::StageStaticSpec& s) { s.physical_inputs[1].segment_name += ".half"; }),
           "is not output", "an MLA input buffer named as another view of the outputs");
  declines(change_mla([](si::StageStaticSpec& s) { s.logical_inputs[0].byte_offset = 16; }),
           "is not the whole of its input buffer", "an MLA input tensor at an offset");
  declines(change_mla([](si::StageStaticSpec& s) {
             s.input_bindings[1].src_physical_output_index =
                 s.input_bindings[0].src_physical_output_index;
             s.physical_inputs[1].segment_name = s.physical_inputs[0].segment_name;
           }),
           "share bytes of one output buffer", "two MLA inputs reading one output's bytes");
  declines(change_mla([](si::StageStaticSpec& s) { s.processmla.batch_size = 2; }),
           "is not a batch entry of an output", "a batched model of several inputs");
  {
    // An MLA input buffer longer than the kernel's bytes in front (the MLA's padding): a longer
    // range at the same place.
    Ask a = v.ev74;
    a.manifest.stages[1].physical_inputs[0].size_bytes += 16;
    a.manifest.stages[1].logical_inputs[0].size_bytes += 16;
    accepts(a, "several inputs: an MLA input buffer 16 bytes longer than the tensor in front");
  }
}

// The manifests of a model whose MLA buffers are longer than the tensors beside them.
struct Padded {
  Ask full, pre, inf, pre_inf, inf_post;
};

// What the kernel of stage `i`'s one invocation asks of its input tensor's alignment.
std::size_t input_alignment(const si::SimaPluginStaticManifest& manifest, std::size_t i) {
  const auto inspected =
      client::inspect_kernel(manifest.stages.at(i).native_kernel->members.at(0).executable);
  const auto* contract = std::get_if<client::KernelInspection>(&inspected);
  return contract && !contract->input_requirements().empty()
             ? contract->input_requirements().front().alignment_bytes
             : 0U;
}

void padding(const Padded& p) {
  const si::StageStaticSpec& mla = p.full.manifest.stages[1];
  const std::uint64_t in_buffer = mla.physical_inputs.at(0).size_bytes;
  const std::uint64_t out_buffer = mla.physical_outputs.at(0).size_bytes;
  const std::uint64_t pre_bytes = p.full.manifest.stages[0].physical_outputs.at(0).size_bytes;
  const std::uint64_t post_bytes = p.full.manifest.stages[2].physical_inputs.at(0).size_bytes;
  std::cout << "[padding] the pre stage writes " << pre_bytes << " bytes, the MLA reads "
            << in_buffer << " and writes " << out_buffer << ", the post stage reads " << post_bytes
            << "\n";
  check(pre_bytes < in_buffer && (pre_bytes + 15U) / 16U * 16U == in_buffer,
        "the padded model's MLA input buffer is its pre stage's tensor rounded up to 16 bytes");
  accepts(p.full, "padded: preprocess, inference, postprocess");
  accepts(p.pre_inf, "padded: preprocess and inference (the kernel writes the buffer's front)");
  accepts(p.inf_post, "padded: inference and postprocess (a pushed tensor is the buffer's front)");
  accepts(p.inf, "padded: inference alone");
  accepts(p.pre, "padded: preprocess alone (one kernel stage, its output dense)");
  {
    Ask a = p.full;
    a.ev74_obstacle = "the EV74 is running with firmware 'simaai_cvu'";
    if (a.manifest.stages[0].native_kernel->target != client::Hardware::A65) {
      declines(a, "is not carried by the Dataflow backend on this board",
               "padded: an EV74 kernel stage on the stock firmware");
    }
  }
  // In front of the MLA: a buffer that is not the kernel's tensor rounded up to 16 bytes.
  {
    Ask a = p.full;
    a.manifest.stages[1].physical_inputs[0].size_bytes += 16;
    declines(a, "nor a tensor at the front of an MLA input buffer",
             "the MLA reads 16 bytes more than its padding");
    a = p.full;
    a.manifest.stages[1].physical_inputs[0].size_bytes = pre_bytes - 1U;
    declines(a, "not one whole buffer handed on", "the MLA reads fewer bytes than are written");
  }
  // Behind the MLA: the kernel's tensor is a view of the MLA's output buffer.
  {
    // A buffer 16 bytes longer than the manifest's: the tensor is its front, or lies 8 bytes in.
    Ask longer = p.full;
    longer.manifest.stages[1].physical_outputs[0].size_bytes += 16;
    accepts(longer, "padded: a post tensor at the front of a longer MLA buffer");
    const std::size_t alignment = input_alignment(p.full.manifest, 2);
    Ask a = longer;
    a.manifest.stages[2].physical_inputs[0].source_byte_offset = 8;
    if (alignment != 0U && 8U % alignment == 0U) {
      accepts(a, "padded: a post tensor 8 bytes into a longer MLA buffer");
    }
    a = longer;
    a.manifest.stages[2].physical_inputs[0].source_byte_offset = 64;
    declines(a, "does not lie in the output buffer of", "a post tensor that ends past the buffer");
    a = longer;
    a.manifest.stages[2].logical_inputs[0].byte_offset = -1;
    declines(a, "does not lie in the output buffer of", "a post tensor at a negative offset");
    a = longer;
    a.manifest.stages[2].physical_inputs[0].source_physical_index = 1;
    declines(a, "reads output buffer 1 of the MLA stage", "a post tensor in a second MLA buffer");
    if (alignment > 1U) {
      a = longer;
      recipe_of(a.manifest, 2).members[0].inputs[0].byte_offset = 1;
      declines(a, "asks for an alignment of " + std::to_string(alignment) + " bytes",
               "a post tensor at an offset its kernel's alignment does not divide");
    } else {
      std::cout << "[padding] the post kernel reads bytes (alignment " << alignment
                << "): the alignment decline is not run\n";
    }
  }
}

// The manifests of a model that writes several output buffers, a cast behind each: the whole
// model (its post stage on the A65 and on the EV74) and its sub-routes.
struct Buffers {
  Ask full, ev74, inf, pre_inf, inf_post;
};

void buffers(const Buffers& m) {
  const si::StageStaticSpec& mla = m.full.manifest.stages[1];
  const si::StageStaticSpec& post = m.full.manifest.stages[2];
  const std::size_t n = mla.physical_outputs.size();
  // A buffer's identity in the manifest: its carrier in the model's execution plan and where it
  // begins there.
  const auto carrier_text = [](const si::PhysicalBufferStaticSpec& buffer) {
    return (buffer.model_carrier_id ? "carrier " + std::to_string(*buffer.model_carrier_id)
                                    : std::string("no carrier")) +
           " at " + std::to_string(buffer.source_byte_offset);
  };
  std::cout << "[buffers] the MLA writes " << n << " output buffers:";
  for (const si::PhysicalBufferStaticSpec& buffer : mla.physical_outputs) {
    std::cout << " " << buffer.size_bytes << " bytes (index " << buffer.physical_index << ", "
              << carrier_text(buffer) << ")";
  }
  std::cout << "; publishes";
  for (const si::LogicalTensorStaticSpec& tensor : mla.logical_outputs) {
    std::cout << " " << tensor.logical_name << " (" << tensor.size_bytes << " bytes at "
              << tensor.byte_offset << " of buffer " << tensor.physical_index << ")";
  }
  std::cout << "; the post stage of " << post.native_kernel->members.size() << " invocations reads";
  for (const si::PhysicalBufferStaticSpec& carrier : post.physical_inputs) {
    std::cout << " input buffer " << carrier.physical_index << " (" << carrier.size_bytes
              << " bytes, source index " << carrier.source_physical_index << ", "
              << carrier_text(carrier) << ")";
  }
  std::cout << "\n";
  check(n >= 2U && post.native_kernel->members.size() == n && post.physical_inputs.size() == n,
        "the several-buffers model: an MLA stage of two or more output buffers, a post stage of "
        "one invocation per buffer");
  bool carriers = true;
  for (std::size_t b = 0; b < n && b < post.physical_inputs.size(); ++b) {
    carriers = carriers && mla.physical_outputs[b].model_carrier_id.has_value() &&
               post.physical_inputs[b].model_carrier_id == mla.physical_outputs[b].model_carrier_id;
  }
  check(carriers, "the several-buffers model: each input buffer of the post stage names the "
                  "carrier of one of the MLA's output buffers");
  accepts(m.full, "several buffers: preprocess, inference, postprocess (a cast per buffer)");
  accepts(m.ev74, "several buffers: the same with the post stage on the EV74");
  accepts(m.inf, "several buffers: inference alone (the pull returns a tensor per buffer)");
  accepts(m.pre_inf, "several buffers: preprocess and inference");
  accepts(m.inf_post, "several buffers: inference and postprocess");
  // The MLA stage last: each buffer in the model's order with its bytes, each tensor in its own.
  const auto mla_last = [&m](const std::function<void(si::StageStaticSpec&)>& change) {
    Ask a = m.inf;
    change(a.manifest.stages[0]);
    return a;
  };
  declines(mla_last([](si::StageStaticSpec& s) {
             std::swap(s.physical_outputs[0], s.physical_outputs[1]);
           }),
           "output buffers are not listed in the model's order", "output buffers out of order");
  declines(mla_last([](si::StageStaticSpec& s) { s.physical_outputs[1].size_bytes = 0; }),
           "each with its bytes", "an output buffer of no bytes");
  declines(mla_last([n](si::StageStaticSpec& s) {
             s.logical_outputs[1].physical_index = static_cast<int>(n);
           }),
           "lies in output buffer " + std::to_string(n) + ", and the model writes " +
               std::to_string(n) + " output buffers",
           "a published tensor in a buffer the model does not write");
  declines(mla_last([](si::StageStaticSpec& s) {
             s.logical_outputs[1].byte_offset =
                 static_cast<std::int64_t>(s.physical_outputs[1].size_bytes);
           }),
           "does not lie in its output buffer", "a published tensor outside its own buffer");
  declines(mla_last([](si::StageStaticSpec& s) { s.logical_outputs[1].logical_index = 7; }),
           "is not published in the stage's logical order from its output buffers",
           "published tensors out of order");
  // Behind it, a stage of one invocation per buffer: each input in the buffer it names.
  const auto post_stage = [&m](const std::function<void(si::StageStaticSpec&)>& change) {
    Ask a = m.full;
    change(a.manifest.stages[2]);
    return a;
  };
  // The buffer an input is in is the one of its carrier; the manifest's source index is not read.
  accepts(post_stage([n](si::StageStaticSpec& s) {
            s.physical_inputs[1].source_physical_index = static_cast<int>(n);
          }),
          "several buffers: an input's source index is not what names its buffer");
  declines(
      post_stage([](si::StageStaticSpec& s) { s.physical_inputs[1].model_carrier_id.reset(); }),
      "none of the " + std::to_string(n) + " output buffers the MLA stage",
      "an invocation's input that names no carrier");
  declines(post_stage([](si::StageStaticSpec& s) {
             s.physical_inputs[1].model_carrier_id = *s.physical_inputs[1].model_carrier_id + 1000U;
           }),
           "none of the " + std::to_string(n) + " output buffers the MLA stage",
           "an invocation's input in a carrier the MLA does not write");
  declines(post_stage([&mla](si::StageStaticSpec& s) {
             s.physical_inputs[0].source_byte_offset +=
                 static_cast<std::int64_t>(mla.physical_outputs[0].size_bytes);
           }),
           "none of the " + std::to_string(n) + " output buffers the MLA stage",
           "an invocation's input that begins behind its buffer's end");
  declines(
      post_stage([](si::StageStaticSpec& s) { s.physical_inputs[0].source_byte_offset += 64; }),
      "does not lie in output buffer 0 of", "an invocation's tensor that ends past its buffer");
  if (mla.physical_outputs[1].size_bytes > mla.physical_outputs[0].size_bytes) {
    declines(post_stage([](si::StageStaticSpec& s) {
               s.physical_inputs[1].model_carrier_id = s.physical_inputs[0].model_carrier_id;
               s.physical_inputs[1].source_byte_offset = s.physical_inputs[0].source_byte_offset;
             }),
             "does not lie in output buffer 0 of",
             "the second invocation's tensor in the first, shorter buffer");
  }
  {
    // One canonical transform behind the model, of one of its buffers: the post stage cut down to
    // one invocation (its first; then its second, which reads the second buffer).
    for (const std::size_t keep : {std::size_t{0}, std::size_t{1}}) {
      Ask a = m.full;
      si::StageStaticSpec& s = a.manifest.stages[2];
      si::KernelStageRecipe& r = recipe_of(a.manifest, 2);
      const auto only_one = [keep](auto& list) {
        if (list.size() > keep) {
          auto kept = list[keep];
          list.clear();
          list.push_back(std::move(kept));
        }
      };
      only_one(r.members);
      r.members[0].inputs[0].tensor = 0;
      r.members[0].outputs[0].tensor = 0;
      only_one(r.requests);
      only_one(s.logical_inputs);
      only_one(s.physical_inputs);
      only_one(s.logical_outputs);
      only_one(s.physical_outputs);
      only_one(s.input_bindings);
      s.logical_outputs[0].backend_output_index = 0;
      accepts(a, "several buffers: one cast behind the model, of buffer " + std::to_string(keep));
      a.manifest.stages[2].physical_inputs[0].model_carrier_id.reset();
      declines(a, "none of the " + std::to_string(n) + " output buffers the MLA stage",
               "one cast of a buffer that names no carrier");
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  std::string yolo;
  sima_test::get_arg(argc, argv, "--model-package", yolo);
  for (const char* name : {"SIMA_TEST_BOXDECODE_MODEL_PACKAGE", "SIMA_YOLO_TAR"}) {
    if (const char* staged = std::getenv(name); yolo.empty() && staged) {
      yolo = staged;
    }
  }
  if (yolo.empty() || !file_exists(yolo)) {
    return skip_test("unit_dataflow_route_plan_test needs a YOLOv8 detection model package: "
                     "--model-package <X_mpk.tar.gz>, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or "
                     "SIMA_YOLO_TAR");
  }
  std::string resnet_archive;
  sima_test::get_arg(argc, argv, "--resnet-package", resnet_archive);
  for (const char* name : {"SIMA_TEST_MODEL_PACKAGE", "SIMA_RESNET50_TAR"}) {
    if (const char* staged = std::getenv(name); resnet_archive.empty() && staged) {
      resnet_archive = staged;
    }
  }
  std::string padded_archive;
  sima_test::get_arg(argc, argv, "--padded-package", padded_archive);
  if (const char* staged = std::getenv("SIMA_TEST_PADDED_MODEL_PACKAGE");
      padded_archive.empty() && staged) {
    padded_archive = staged;
  }
  std::string buffers_archive;
  sima_test::get_arg(argc, argv, "--buffers-package", buffers_archive);
  if (const char* staged = std::getenv("SIMA_TEST_BUFFERS_MODEL_PACKAGE");
      buffers_archive.empty() && staged) {
    buffers_archive = staged;
  }
  std::string inputs_archive;
  sima_test::get_arg(argc, argv, "--inputs-package", inputs_archive);
  if (const char* staged = std::getenv("SIMA_TEST_INPUTS_MODEL_PACKAGE");
      inputs_archive.empty() && staged) {
    inputs_archive = staged;
  }
  std::string batch_archive;
  sima_test::get_arg(argc, argv, "--batch-package", batch_archive);
  for (const char* name : {"SIMA_TEST_BATCH_MODEL_PACKAGE", "SIMA_SUPERTONIC_VECTOR_TAR"}) {
    if (const char* staged = std::getenv(name); batch_archive.empty() && staged) {
      batch_archive = staged;
    }
  }
  if (sima_test::has_flag(argc, argv, "--all-packages")) {
    for (const auto& [name, archive] :
         {std::pair{"kernel-stage", resnet_archive}, std::pair{"padded", padded_archive},
          std::pair{"several-buffers", buffers_archive},
          std::pair{"several-inputs", inputs_archive}, std::pair{"batched", batch_archive}}) {
      if (!file_exists(archive)) {
        return skip_test(std::string("unit_dataflow_route_plan_test --all-packages: no ") + name +
                         " package");
      }
    }
  }
  std::string only_row;
  sima_test::get_arg(argc, argv, "--row", only_row);
  return sima_test::run_test("unit_dataflow_route_plan_test", [&] {
    const auto row = [&](const char* name, const std::function<void()>& body) {
      if (!only_row.empty() && only_row != name) {
        return;
      }
      body();
      std::cout << "[row] " << name << " ok\n";
    };
    const Model bgr_model(yolo, image_options(PreprocessColorFormat::BGR));
    const Model nv12_model(yolo, image_options(PreprocessColorFormat::NV12));
    // No decode_type: a YOLOv8 decode takes no stretched image, so its preproc is planned alone.
    Model::Options stretch;
    stretch.preprocess.kind = InputKind::Image;
    stretch.preprocess.enable = AutoFlag::On;
    stretch.preprocess.normalize.enable = AutoFlag::On;
    stretch.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
    stretch.preprocess.resize.enable = AutoFlag::On; // left Auto, the mode is ignored (#1721)
    stretch.preprocess.resize.mode = ResizeMode::Stretch;
    const Model stretched_model(yolo, stretch);
    const InputOptions frame_input{};
    const GraphOptions defaults{};
    Yolo y;
    y.full.manifest = manifest_of(bgr_model, frame_input, true, true, true, defaults);
    y.pre.manifest = manifest_of(bgr_model, frame_input, true, false, false, defaults);
    y.inf.manifest = manifest_of(bgr_model, frame_input, false, true, false, defaults);
    y.nv12_pre.manifest = manifest_of(nv12_model, frame_input, true, false, false, defaults);
    y.nv12_full.manifest = manifest_of(nv12_model, frame_input, true, true, true, defaults);
    y.stretched.manifest = y.full.manifest;
    y.stretched.manifest.stages.at(0) =
        manifest_of(stretched_model, frame_input, true, false, false, defaults).stages.at(0);
    require(y.full.manifest.stages.size() == 3U && y.pre.manifest.stages.size() == 1U &&
                y.inf.manifest.stages.size() == 1U && y.nv12_pre.manifest.stages.size() == 1U,
            "the YOLOv8 manifests have the stages the rows change");
    std::optional<Ask> resnet;
    if (!resnet_archive.empty() && file_exists(resnet_archive)) {
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(resnet_archive, tensor);
      GraphOptions on_a65;
      on_a65.processcvu.pre_run_target = "A65";
      on_a65.processcvu.post_run_target = "A65";
      resnet.emplace();
      resnet->declared = model.input_appsrc_options(true);
      resnet->manifest = manifest_of(model, resnet->declared, true, true, true, on_a65);
      require(resnet->manifest.stages.size() == 3U,
              "the canonical-transform model's manifest has three stages");
      row("planned_pool", [&] { planned_pool(model); });
    }
    row("preproc_int8", preproc_int8);
    const Ask* const r = resnet ? &*resnet : nullptr;
    {
      // The same package with BoxDecode off and its tensors in and out: a post stage of six
      // invocations, on the A65 and on the EV74.
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(yolo, tensor);
      Invocations v;
      GraphOptions post;
      for (Ask* ask : {&v.a65, &v.ev74}) {
        post.processcvu.post_run_target = ask == &v.a65 ? "A65" : "EV74";
        ask->declared = model.input_appsrc_options(true);
        ask->manifest = manifest_of(model, ask->declared, true, true, true, post);
      }
      require(v.a65.manifest.stages.size() == 3U && v.a65.manifest.stages[2].native_kernel &&
                  v.ev74.manifest.stages.size() == 3U,
              "YOLOv8 without BoxDecode: three stages, a kernel stage behind the MLA");
      row("invocations", [&] { invocations(v); });
    }
    row("accepted", [&] { accepted(y, r); });
    row("route", [&] { route_shape(y, r); });
    row("mla", [&] { mla(y); });
    row("frames", [&] { frames(y); });
    row("image", [&] { image(y); });
    row("heads", [&] { heads(y); });
    row("boxdecode", [&] {
      // Its rows change the one buffer of the six heads.
      Yolo one = y;
      one.full.manifest = with_heads(y.full.manifest, HeadBuffers::One);
      one.stretched.manifest = with_heads(y.stretched.manifest, HeadBuffers::One);
      boxdecode(one);
    });
    row("kernel", [&] { kernel(y, r); });
    row("decoded", [&] { decoded(y); });
    row("yuyv_color", [&] { yuyv_color(yolo); });
    if (!padded_archive.empty() && file_exists(padded_archive)) {
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(padded_archive, tensor);
      const InputOptions declared = model.input_appsrc_options(true);
      Padded p;
      for (Ask* ask : {&p.full, &p.pre, &p.inf, &p.pre_inf, &p.inf_post}) {
        ask->declared = declared;
      }
      p.full.manifest = manifest_of(model, declared, true, true, true, defaults);
      p.pre.manifest = manifest_of(model, declared, true, false, false, defaults);
      p.inf.manifest = manifest_of(model, declared, false, true, false, defaults);
      p.pre_inf.manifest = manifest_of(model, declared, true, true, false, defaults);
      p.inf_post.manifest = manifest_of(model, declared, false, true, true, defaults);
      require(p.full.manifest.stages.size() == 3U && p.full.manifest.stages[0].native_kernel &&
                  p.full.manifest.stages[2].native_kernel &&
                  p.full.manifest.stages[0].native_kernel->members.size() == 1U &&
                  p.full.manifest.stages[2].native_kernel->members.size() == 1U,
              "the padded model's manifest has a canonical transform on either side of the MLA");
      row("padding", [&] { padding(p); });
    } else {
      std::cout << "[padding] the row needs --padded-package or SIMA_TEST_PADDED_MODEL_PACKAGE: "
                   "not run\n";
    }
    if (!buffers_archive.empty() && file_exists(buffers_archive)) {
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(buffers_archive, tensor);
      const InputOptions declared = model.input_appsrc_options(true);
      Buffers m;
      for (Ask* ask : {&m.full, &m.ev74, &m.inf, &m.pre_inf, &m.inf_post}) {
        ask->declared = declared;
      }
      GraphOptions post_on_ev74;
      post_on_ev74.processcvu.post_run_target = "EV74";
      m.full.manifest = manifest_of(model, declared, true, true, true, defaults);
      m.ev74.manifest = manifest_of(model, declared, true, true, true, post_on_ev74);
      m.inf.manifest = manifest_of(model, declared, false, true, false, defaults);
      m.pre_inf.manifest = manifest_of(model, declared, true, true, false, defaults);
      m.inf_post.manifest = manifest_of(model, declared, false, true, true, defaults);
      require(m.full.manifest.stages.size() == 3U && m.full.manifest.stages[2].native_kernel &&
                  m.inf.manifest.stages.size() == 1U &&
                  m.inf.manifest.stages[0].physical_outputs.size() >= 2U &&
                  m.inf.manifest.stages[0].logical_outputs.size() >= 2U &&
                  m.full.manifest.stages[2].physical_inputs.size() >= 2U,
              "the several-buffers model's manifest: an MLA stage of several output buffers, a "
              "kernel stage behind it");
      row("buffers", [&] { buffers(m); });
    } else {
      std::cout << "[buffers] the row needs --buffers-package or SIMA_TEST_BUFFERS_MODEL_PACKAGE: "
                   "not run\n";
    }
    if (!inputs_archive.empty() && file_exists(inputs_archive)) {
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(inputs_archive, tensor);
      // The declaration of the model's first input, as its own Input carries it.
      const InputOptions declared = model.input_appsrc_options_list(true).at(0);
      Inputs v;
      for (Ask* ask : {&v.ev74, &v.a65, &v.pre, &v.inf, &v.pre_inf}) {
        ask->declared = declared;
      }
      GraphOptions on_a65;
      on_a65.processcvu.pre_run_target = "A65";
      v.ev74.manifest = manifest_of(model, declared, true, true, true, defaults);
      v.a65.manifest = manifest_of(model, declared, true, true, true, on_a65);
      v.pre.manifest = manifest_of(model, declared, true, false, false, defaults);
      v.inf.manifest = manifest_of(model, declared, false, true, false, defaults);
      v.pre_inf.manifest = manifest_of(model, declared, true, true, false, defaults);
      require(v.ev74.manifest.stages.size() == 3U && v.ev74.manifest.stages[0].native_kernel &&
                  v.ev74.manifest.stages[0].native_kernel->members.size() > 1U,
              "the model of several inputs: a pre stage of several invocations, the MLA, a post "
              "stage");
      row("inputs", [&] { inputs(v); });
    } else {
      std::cout << "[inputs] the row needs --inputs-package or SIMA_TEST_INPUTS_MODEL_PACKAGE: "
                   "not run\n";
    }
    if (!batch_archive.empty() && file_exists(batch_archive)) {
      Model::Options tensor;
      tensor.preprocess.kind = InputKind::Tensor;
      const Model model(batch_archive, tensor);
      Ask full;
      full.declared = model.input_appsrc_options_list(true).at(0);
      full.manifest = manifest_of(model, full.declared, true, true, true, defaults);
      require(full.manifest.stages.size() == 3U, "the batched model: pre, MLA, post stages");
      row("batch", [&] { batch(full); });
    } else {
      std::cout << "[batch] the row needs --batch-package or SIMA_TEST_BATCH_MODEL_PACKAGE: "
                   "not run\n";
    }
    std::cout << "[summary] " << g_declines << " declines executed, " << g_failures.size()
              << " failures\n";
    require(g_failures.empty(), std::to_string(g_failures.size()) + " rows failed (above)");
  });
}
