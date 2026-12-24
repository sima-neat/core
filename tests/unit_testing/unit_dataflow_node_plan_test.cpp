// The Dataflow plan of every kernel Node that a program can put into a Graph itself, from the
// description the Node's contract records: no device, no model package. A Node is one row of the
// table in main(): its kernels, and how many tensors it reads and publishes. What the planner owes
// each of them is checked for all alike (check_ports): it knows no Node and no kernel by name.
// Then the Nodes whose result is an image behind cameras (behind_cameras): which frames each reads,
// what the camera's size decides, one Node behind several cameras, and a merge.
// First, in the process as it starts: what Graph::validate says of a graph that is sound, and that
// it leaves nothing behind.

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "neat/nodes.h"
#include "neat/runtime.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "support/bevfusion_kernel_reference.h"
#include "support/graph_validate.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
namespace ref = bevfusion_test::reference;
namespace si = pipeline_internal::sima;
using Shape = std::vector<std::int64_t>;
using View = runtime::DataflowModelStage::View;

// A zero tensor named `name`; `layout` where the Node asks for one.
template <class T>
Tensor zeros(const char* name, const Shape& shape, TensorLayout layout = TensorLayout::Unknown) {
  const auto count =
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
  Tensor t = Tensor::from_vector(std::vector<T>(static_cast<std::size_t>(count)), shape,
                                 TensorMemory::CPU);
  t.route.name = name;
  t.layout = layout;
  return t;
}

constexpr auto f32 = zeros<float>;
constexpr auto i32 = zeros<std::int32_t>;
constexpr auto i8 = zeros<std::int8_t>;
constexpr auto u8 = zeros<std::uint8_t>;
constexpr TensorLayout kAny = TensorLayout::Unknown, kHw = TensorLayout::HW,
                       kHwc = TensorLayout::HWC, kChw = TensorLayout::CHW;

Tensor image(const char* name) {
  Tensor t = u8(name, {1, 48, 64}, kHw);
  t.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W};
  return t;
}

si::SimaPluginStaticManifest manifest_of(std::vector<std::shared_ptr<Node>> route,
                                         const TensorList& seed) {
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  pipeline_internal::DataflowNotCarried why;
  route.insert(route.begin(), nodes::Input(in));
  route.push_back(nodes::Output());
  auto manifest =
      runtime::dataflow_model_manifest(route, {}, &why, nullptr, sample_from_tensors(seed));
  require(manifest.has_value(), pipeline_internal::dataflow_not_carried_sentence(why));
  return *manifest;
}

std::shared_ptr<const runtime::DataflowModelRoute>
plan(const si::SimaPluginStaticManifest& manifest, const TensorList& seed, std::string& refusal) {
  pipeline_internal::DataflowNotCarried why;
  auto route = runtime::plan_dataflow_route_stages(manifest, {}, seed, {}, &why, nullptr, {}, true);
  refusal = route ? "" : pipeline_internal::dataflow_not_carried_sentence(why);
  return route;
}

// Every tensor of a packed side at a multiple of 64 bytes and inside the port; written ones apart.
void check_side(const std::vector<View>& side, std::uint64_t port, bool written,
                const std::string& what) {
  for (std::size_t i = 0; i < side.size(); ++i) {
    require(side[i].offset % 64U == 0U && side[i].bytes > 0U &&
                side[i].offset + side[i].bytes <= port,
            what + ": a kernel's tensor outside its place");
    for (std::size_t j = 0; written && j < i; ++j) {
      require(side[i].offset >= side[j].offset + side[j].bytes ||
                  side[j].offset >= side[i].offset + side[i].bytes,
              what + ": two kernels' tensors share bytes");
    }
  }
}

// A build ends in a Run or in an error whatever the first item is: none, the Node's own tensors,
// one of them missing, another one.
void any_first_item(const std::string& name, const std::shared_ptr<Node>& node,
                    const TensorList& own) {
  for (const TensorList& first : {TensorList{}, own, TensorList(own.begin() + 1, own.end()),
                                  TensorList{i8("other", {1, 8, 2}, kAny)}}) {
    Graph g;
    g.add(nodes::Input("in"));
    g.add(node);
    g.add(nodes::Output("out"));
    std::string end = "a Run";
    try {
      (void)(first.empty() ? g.build() : g.build(first));
    } catch (const std::exception& error) {
      end = error.what();
    }
    std::cout << "[build] " << name << ", " << first.size() << " tensors: " << end.substr(0, 240)
              << "\n";
  }
}

struct Expected {
  std::string kernels; ///< the kernels' operations, in order
  std::size_t published = 0;
  std::string label; ///< the pulled Sample's stream_label
};

void carried(const std::string& name, const std::shared_ptr<Node>& node, const TensorList& seed,
             const Expected& expected) {
  std::string refusal;
  const si::SimaPluginStaticManifest manifest = manifest_of({node}, seed);
  const auto route = plan(manifest, seed, refusal);
  require(route != nullptr, name + ": " + refusal);
  require(route->stages.size() == 1U, name + ": one operator");
  const runtime::DataflowModelStage& stage = route->stages.front();
  const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(stage.kind);
  const si::KernelStageRecipe& recipe = *manifest.stages.front().native_kernel;
  std::string kernels;
  for (const auto& request : recipe.requests) {
    kernels += (kernels.empty() ? "" : ", ") + request.operation;
  }
  require(kernels == expected.kernels && kernel.made.size() == recipe.members.size(),
          name + ": its kernels are " + kernels);
  // The pushed tensors, in the order the program pushes them, each whole and apart.
  if (route->inputs.empty()) {
    require(seed.size() == 1U && route->input_bytes == seed.front().dense_bytes_tight(),
            name + ": one tensor is the port");
  } else {
    require(route->inputs.size() == seed.size(), name + ": every input tensor has a place");
    std::size_t end = 0;
    for (std::size_t i = 0; i < seed.size(); ++i) {
      const auto& input = route->inputs[i];
      require(input.name == seed[i].route.name && input.dtype == seed[i].dtype &&
                  input.shape == seed[i].shape && input.bytes == seed[i].dense_bytes_tight() &&
                  input.offset >= end && input.offset % 64U == 0U,
              name + ": input " + std::to_string(i));
      end = input.offset + input.bytes;
    }
    require(route->constants.bytes == recipe.constant_data &&
                (recipe.constant_data.empty() || route->constants.offset >= end) &&
                route->constants.offset + route->constants.bytes.size() <= route->input_bytes,
            name + ": the constants lie behind the tensors");
  }
  check_side(kernel.packed_inputs, stage.input_bytes, false, name);
  check_side(kernel.packed_outputs, stage.output_bytes, true, name);
  // The published tensors: the stage's, in its order, each inside the one message.
  std::vector<const runtime::DataflowPulledTensor*> published{&route->output};
  for (const auto& more : route->output.more) {
    published.push_back(&more);
  }
  require(published.size() == expected.published && route->output.sample_label == expected.label,
          name + ": published tensors, named " + route->output.sample_label);
  for (std::size_t i = 0; i < published.size(); ++i) {
    const auto& out = manifest.stages.front().logical_outputs.at(i);
    require(published[i]->route.name == out.logical_name && published[i]->shape == out.shape &&
                published[i]->size_bytes == out.size_bytes && published[i]->byte_offset % 64 == 0 &&
                static_cast<std::uint64_t>(published[i]->byte_offset) + out.size_bytes <=
                    stage.output_bytes,
            name + ": published tensor " + std::to_string(i));
  }
  std::cout << "[carried] " << name << ": " << route->text << "\n";
  any_first_item(name, node, seed);
}

// A Node's options for the images of image().
template <class Options> Options sized() {
  Options options;
  options.width = 64;
  options.height = 48;
  return options;
}

const TensorList& klt_frame() {
  static const TensorList frame{image("prev_image"), image("cur_image"),
                                i32("input_points", {1, 20, 2}, kHw)};
  return frame;
}

std::shared_ptr<Node> tracker(bool detect, bool error) {
  auto klt = sized<TrackKLTOptions>();
  klt.num_points = 20;
  klt.detect_new_features = detect;
  klt.publish_error = error;
  return nodes::TrackKLT(klt);
}

void every_node() {
  for (const SimaKernelTarget target : {SimaKernelTarget::CPU, SimaKernelTarget::DSP}) {
    const std::string on = target == SimaKernelTarget::CPU ? " on the A65" : " on the EV74";
    const auto c = ref::voxelize_case(target);
    const auto points = static_cast<std::int64_t>(c.points.size() / 4U);
    carried("SimaVoxelize" + on, nodes::SimaVoxelize(c.options),
            {f32("points", {points, 4}, kAny), i32("point_count", {1}, kAny)},
            {"voxelize", 3U, "decorated"});
    const auto pillars = ref::pillar_scatter_case(target);
    const auto rows = static_cast<std::int64_t>(pillars.coordinates.size() / 2U);
    const auto channels = static_cast<std::int64_t>(pillars.features.size()) / rows;
    carried("SimaPillarScatter" + on, nodes::SimaPillarScatter(pillars.options),
            {i8("features", {rows, channels}, kAny), i32("coordinates", {rows, 2}, kAny),
             i32("count", {1}, kAny)},
            {"pillar_scatter", 1U, "canvas"});
  }
  auto pool = ref::bev_pool_case(SimaKernelTarget::CPU);
  pool.options.input_storage = SimaBEVPoolStorage::Contiguous;
  carried("SimaBEVPool on the A65", nodes::SimaBEVPool(pool.options),
          {i8("depth", {pool.cameras, pool.depth_bins, pool.rows, pool.columns}, kChw),
           i8("context", {pool.cameras, pool.channels, pool.rows, pool.columns}, kChw),
           u8("plan", {static_cast<std::int64_t>(pool.plan.size())}, kAny)},
          {"bev_pool", 1U, "bev"});
  const auto plan = ref::bev_pool_plan_case();
  const auto cameras = static_cast<std::int64_t>(plan.calibration.camera2lidar.size());
  carried("SimaBEVPoolPlan", nodes::SimaBEVPoolPlan(plan.options),
          {f32("camera2lidar", {cameras, 4, 4}, kHwc),
           f32("camera_intrinsics", {cameras, 4, 4}, kHwc),
           f32("img_aug_matrix", {cameras, 4, 4}, kHwc), f32("lidar_aug_matrix", {4, 4}, kAny)},
          {"bev_pool_plan", 1U, "plan"});
  carried("SimaCenterHeadDecode",
          nodes::SimaCenterHeadDecode(ref::centerhead_decode_case().options),
          {f32("heatmap", {1, 8, 8, 3}, kHwc), f32("box", {1, 8, 8, 16}, kHwc),
           f32("rot", {1, 8, 8, 4}, kHwc)},
          {"centerhead_decode", 4U, "boxes"});
  const TensorList scores{f32("scores", {8, 8, 5}, kHwc)};
  carried("SimaArgMax", nodes::SimaArgMax({}), scores, {"argmax", 1U, "argmax_0"});
  const TensorList picture{image("input_image")};
  ResizeArgMaxOptions map;
  map.output_width = 32;
  map.output_height = 16;
  carried("ResizeArgMax", nodes::ResizeArgMax(map), scores, {"resize_argmax", 1U, "class_map"});
  carried("FeatureHistogram", nodes::FeatureHistogram(sized<FeatureHistogramOptions>()), picture,
          {"histogram", 1U, "output_hist"});
  carried("GriderFast", nodes::GriderFast(sized<GriderFastOptions>()), picture,
          {"fast", 1U, "output_features"});
  carried("TrackDescriptor", nodes::TrackDescriptor(sized<TrackDescriptorOptions>()), picture,
          {"fast_brief", 2U, "output_features"});
  carried("MetoakDepth", nodes::MetoakDepth(sized<MetoakDepthOptions>()),
          {u8("y_src", {48, 64}, kAny), u8("u_src", {24, 32}, kAny), u8("v_src", {24, 32}, kAny),
           zeros<std::uint16_t>("disp_src", {48, 64}), f32("bf_mm_src", {1}, kAny),
           f32("proj_src", {3}, kAny)},
          {"simor_depth_map", 3U, "depth_dst"});
  const TensorList& frame = klt_frame();
  carried("TrackKLT", tracker(false, false), frame, {"tracker", 2U, "output_points"});
  carried("TrackKLT, new features", tracker(true, false), frame,
          {"tracker, fast", 3U, "output_points"});
  // The features, of the second kernel, are published in front of the first one's error.
  carried("TrackKLT, new features and error", tracker(true, true), frame,
          {"tracker, fast", 4U, "output_points"});
}

// Two Nodes in a row: the second one reads the whole of the one tensor the first one writes.
void in_a_row() {
  const auto planned = [](const std::vector<std::shared_ptr<Node>>& nodes, const Tensor& pushed) {
    std::string refusal;
    const auto route = plan(manifest_of(nodes, {pushed}), {pushed}, refusal);
    require(!route || (route->stages.size() == nodes.size() &&
                       route->stages[0].output_bytes == route->stages[1].input_bytes),
            "two Nodes: a stage each, and one buffer between them");
    return route ? std::string("carried") : refusal;
  };
  DequantOptions dequant;
  dequant.q_scale = 20.0;
  dequant.q_zp = 3;
  const Tensor scores = i8("scores", {1, 8, 8, 5}, kHwc);
  require(planned({nodes::Dequant(dequant), nodes::SimaArgMax({})}, scores) == "carried",
          "Dequant and SimaArgMax");
  const std::string text = planned(
      {nodes::Dequant(dequant), nodes::FeatureHistogram(sized<FeatureHistogramOptions>())}, scores);
  require_contains(text, "does not read the one whole tensor of the Node in front of it", text);
}

// Kernels of one stage run beside each other: a recipe in which that would be wrong is refused.
void refused_recipes() {
  const TensorList& frame = klt_frame();
  const auto refused = [&](const std::function<void(si::KernelStageRecipe&)>& change,
                           const std::string& text) {
    si::SimaPluginStaticManifest manifest = manifest_of({tracker(true, false)}, frame);
    auto recipe = std::make_shared<si::KernelStageRecipe>(*manifest.stages.front().native_kernel);
    change(*recipe);
    manifest.stages.front().native_kernel = std::move(recipe);
    std::string refusal;
    require(!plan(manifest, frame, refusal), "carried, and not to be: " + text);
    require_contains(refusal, text, refusal);
    std::cout << "[refused] " << refusal << "\n";
  };
  using Source = simaai::scheduler::client::TensorStagePortSource;
  refused([](auto& recipe) { recipe.members[1].inputs[0].source = Source::Output; },
          "reads another kernel's output");
  refused([](auto& recipe) { recipe.members[1].outputs[0] = recipe.members[0].outputs[0]; },
          "writes bytes that another tensor of the stage's kernels has");
}

// The program's own image Nodes planned for a camera's frames of 30000/1001 a second.
std::shared_ptr<const runtime::DataflowModelRoute>
behind(const runtime::DataflowDecodedFrame& camera, std::vector<std::shared_ptr<Node>> route,
       std::string& refusal) {
  InputOptions in{.payload_type = PayloadType::Image, .format = FormatTag::NV12};
  in.fps_n = 30000;
  in.fps_d = 1001;
  route.insert(route.begin(), nodes::Input(in));
  route.push_back(nodes::Output());
  pipeline_internal::DataflowNotCarried why;
  const auto manifest = runtime::dataflow_model_manifest(route, {}, &why, &camera);
  auto planned = manifest ? runtime::plan_dataflow_route_stages(*manifest, in, {}, {}, &why,
                                                                &camera, {}, true, route)
                          : nullptr;
  refusal = planned ? "" : pipeline_internal::dataflow_not_carried_sentence(why);
  return planned;
}

void behind_cameras() {
  using To = ImageFormat;
  using Camera = runtime::DataflowDecodedFrame;
  using Nodes = std::vector<std::shared_ptr<Node>>;
  const auto carries = [](const Camera& camera, const Nodes& nodes, const std::string& caps) {
    std::string why;
    const auto route = behind(camera, nodes, why);
    require(route != nullptr, caps + ": " + why);
    require_contains(route->output.caps, caps, "caps");
    const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(route->stages[0].kind);
    require(route->input_bytes == camera.bytes &&
                kernel.packed_inputs.back().offset == camera.uv_offset,
            caps + ": it reads the camera's own buffer");
    return route;
  };
  const auto refuses = [](const Camera& camera, const Nodes& nodes, const std::string& text) {
    std::string why;
    require(!behind(camera, nodes, why), "carried, and not to be: " + text);
    require_contains(why, text, why);
  };
  const auto to = [](To format, ImageYuvRange range = ImageYuvRange::Full) {
    return nodes::ColorConvert({.output_format = format, .color = {.range = range}});
  };
  const auto size = [](int width, int height, ResizeFit fit = ResizeFit::Stretch,
                       ResizeInterpolation by = ResizeInterpolation::Bilinear, int max = 0) {
    const ResizeOptions o{width, height, by, fit, max, max};
    return nodes::Resize(o);
  };
  // A decoder's 1080p frames, 4:2:0 and 4:2:2, an ISP's, small ones, and a USB camera's YUYV.
  const Camera hd{1920, 1080, 2048, 0, 2228224, 3342336};
  const Camera hd422{1920, 1080, 2048, 0, 2228224, 4456448, Camera::Format::NV16};
  const Camera isp{1920, 1080, 1920, 0, 2073600, 3110400}, small{320, 240, 320, 0, 76800, 115200};
  Camera yuyv{640, 480, 1280, 0, 0, 614400, Camera::Format::YUYV};
  const std::string sized = "width=(int)64, height=(int)48";
  for (const Camera& camera : {hd, hd422, isp}) {
    carries(camera, {to(To::RGB)},
            "RGB, width=(int)1920, height=(int)1080, framerate=(fraction)30000/1001");
    const auto two = carries(camera, {size(64, 48), nodes::Queue(QueueOptions{5}), to(To::BGR)},
                             "BGR, " + sized);
    require(two->stages[1].queue == 5U, "a Queue between two Nodes is the depth of their link");
    carries(camera, {to(To::RGB), size(64, 48, ResizeFit::Cover)}, "format=(string)RGB, " + sized);
    refuses(camera, {to(To::GRAY8)}, "node ColorConvert: ColorConvert has no kernel from");
    refuses(camera, {nodes::Normalization()}, "use ColorConvert first");
    refuses(camera, {size(64, 48, ResizeFit::Cover)}, "requires RGB, BGR or Gray");
  }
  carries(yuyv, {to(To::NV12)}, "format=(string)NV12, width=(int)640, height=(int)480");
  refuses(yuyv, {size(64, 48)}, "a camera's 640x480 YUYV frame is not carried by");
  // A YUYV camera's colour, once it is connected, is the one that the Node converts from.
  yuyv.colorimetry = "2:4:5:1"; // limited range
  carries(yuyv, {to(To::RGB, ImageYuvRange::Limited)}, "format=(string)RGB, width=(int)640");
  refuses(yuyv, {to(To::RGB)}, "another colour than the camera's frames (2:4:5:1");
  // What the camera's size decides: the refusal names it, and what to change.
  for (const auto& [node, text] :
       {std::pair{size(64, 48, {}, ResizeInterpolation::BoxAverage), "resize in two steps"},
        {size(64, 48, {}, ResizeInterpolation::Bilinear, 640),
         "exceeds ResizeOptions::max_input_width"},
        {size(224, 224, ResizeFit::Contain), "put a ColorConvert to RGB in front of it"}}) {
    carries(small, {node}, "format=(string)NV12, width=(int)");
    refuses(hd, {node}, text);
  }
  // One Node behind one camera after another stays as the program made it. One that has read
  // another Graph's frames keeps their size.
  const auto node = std::static_pointer_cast<Preproc>(to(To::RGB));
  for (const Camera& camera : {hd, small, hd422}) {
    carries(camera, {node}, "format=(string)RGB");
    require(node->options().input_width() <= 0, "the program's own Node has taken a size");
  }
  node->apply_input_contract(
      {.media_type = "video/x-raw", .format = "RGB", .width = 64, .height = 48}, nullptr);
  refuses(hd, {node}, "a camera's 1920x1080 NV12 frame is not carried by");
  refuses(hd, {node}, "it keeps the 64x48 RGB frames that another Graph gave it: make a new Node");
  // Two cameras of unlike frames in a merge: carried where every camera's image is alike.
  const auto merged = [&](const Nodes& nodes, const Camera& other) {
    return runtime::dataflow_layout_route_fact(*carries(hd, nodes, ""), *carries(other, nodes, ""));
  };
  require(merged({size(64, 48), to(To::RGB)}, small).empty(), "a merge of two sizes, resized");
  require(merged({to(To::RGB)}, isp).empty(), "a merge of one size, converted");
  require_contains(merged({to(To::RGB)}, small), "put a Resize or a ColorConvert", "two sizes");
}

// What the process has open: a device, or the filter over stdout and stderr, would show here.
std::map<std::string, std::string> open_files() {
  std::map<std::string, std::string> files;
  for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code gone; // the directory's own descriptor
    const std::string target = std::filesystem::read_symlink(entry.path(), gone).string();
    if (!gone && target.find("/proc/") == std::string::npos) {
      files[entry.path().filename()] = target;
    }
  }
  return files;
}

Graph chain(const InputOptions& in, const std::shared_ptr<Node>& node = nullptr) {
  Graph g;
  g.add(nodes::Input(in));
  if (node) {
    g.add(node);
  }
  g.add(nodes::Output());
  return g;
}

// What the program reads of a graph that can run: what was not looked at, and an Input that
// declares too little.
void validate_says_what_it_did_not_check() {
  const auto note = [](const Graph& g, const char* row) {
    return sima_test::validated(g, "", row).repro_note;
  };
  InputOptions floats;
  floats.shape = {4};
  floats.dtype = TensorDType::Float32;
  const std::string sound =
      "Graph::validate: the Dataflow backend finds no error in this graph. Not checked "
      "here: the device's memory and firmware.";
  require(note(chain(floats), "a declared Input") == sound,
          note(chain(floats), "a declared Input"));
  // Its build without a first frame is refused, as on GStreamer.
  Graph open = chain({});
  const std::string refused_later = note(open, "an open Input");
  require_contains(refused_later,
                   "The Input declares no shape: Graph::build() without a first frame refuses this "
                   "graph.",
                   "an open Input");
  bool threw = false;
  try {
    (void)open.build();
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "a linear graph with an open Input needs a first frame");
  // Named endpoints: the first push binds the Input.
  Graph named;
  named.connect(nodes::Input("image"), nodes::Output("classes"));
  require_contains(note(named, "a named open Input"),
                   "Input [image] declares no shape: it is checked at its first push.",
                   "a named open Input");
  const cv::Mat frame(48, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  for (const Graph* g : {&open, &named}) {
    const GraphReport report = g->validate({}, frame);
    require(report.error_code.empty() &&
                report.repro_note.find("declares no shape") == std::string::npos,
            "with a frame: " + report.repro_note);
  }
  const GraphReport report = open.validate();
  require(report.nodes.size() == 2U && report.nodes[0].kind == "Input" &&
              report.nodes[1].kind == "Output" && report.nodes[1].index == 1,
          "a linear graph's Nodes");
  ValidateOptions contracts_only;
  contracts_only.parse_launch = false;
  require_contains(open.validate(contracts_only).repro_note, "skipped", "parse_launch = false");
}

// No device, no filter over the program's output, no fixed backend, and a build after it that is
// the build without it.
void validate_leaves_nothing() {
  const auto before = open_files();
  InputOptions scores;
  scores.shape = {8, 8, 5};
  scores.dtype = TensorDType::Float32;
  (void)sima_test::validated(chain(scores, nodes::SimaArgMax({})), "", "a kernel Node");
  PreprocOptions options;
  options.output_shape = {32, 32, 3};
  options.output_dtype = "INT8";
  options.q_scale = 1.0;
  options.q_zp = 0;
  options.tessellate = false;
  const auto preproc = std::make_shared<Preproc>(options);
  const Graph kept = chain({}, preproc);
  const auto plan_of = [](const Graph& g, int height, int width) {
    const GraphReport report = g.validate({}, cv::Mat(height, width, CV_8UC3, cv::Scalar(0, 0, 0)));
    require(report.error_code.empty(), "an own Preproc: " + report.repro_note);
    return report.pipeline_string;
  };
  const std::string open_input = kept.validate().pipeline_string;
  const std::string large = plan_of(kept, 48, 64);
  require(preproc->options().input_shape == options.input_shape,
          "the program's Preproc has taken the size of validate's frame");
  require(kept.validate().pipeline_string == open_input, "the Input is as open as before");
  const std::string small = plan_of(kept, 24, 32);
  require(small != large && small == plan_of(chain({}, nodes::Preproc(options)), 24, 32),
          "another size after it: the plan of a new graph");
  require(open_files() == before, "validate opened a file or a device");
  set_backend(RunBackend::GStreamer); // still the program's choice
  set_backend(RunBackend::Dataflow);
}

} // namespace

int main() {
  return sima_test::run_test("unit_dataflow_node_plan_test", [] {
    set_backend(RunBackend::Dataflow);
    validate_leaves_nothing();
    validate_says_what_it_did_not_check();
    every_node();
    in_a_row();
    refused_recipes();
    behind_cameras();
  });
}
