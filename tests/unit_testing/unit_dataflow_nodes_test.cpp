// Processing Nodes that a program puts into a Graph itself, without a Model: the same graph and the
// same frames on both backends, compared with GStreamer's record (support/backend_selection.h).
// The kernels run on the A65; --target=<GraphOptions::processcvu_requested_run_target> runs them
// elsewhere. Rows (--row=<name> runs one): dequant, casts, voxelize and track_klt (several inputs
// and outputs, kernel constants), declared (a shape and no seed), beside
// (an Output of the Input's own), mistake (the same error on both backends), refused (what Dataflow
// does not carry says what to do), every_node (any Node builds or says why).

#include "builder/Node.h"
#include "neat/nodes.h"
#include "nodes/sima/Quant.h"
#include "nodes/sima/Tess.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using Shape = std::vector<std::int64_t>;
constexpr int kFrames = 4;
std::string g_target = "CPU";

// Frame `frame` of `shape`: value(n) of a count n that differs per element and per frame.
template <class T>
Tensor tensor(const Shape& shape, int frame, const std::function<T(std::uint32_t)>& value) {
  std::vector<T> values(
      std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = value(static_cast<std::uint32_t>(i) * 7U + static_cast<std::uint32_t>(frame) * 31U);
  }
  // A kernel on the EV74 takes no tensor in CPU memory (tensor.dsp()).
  Tensor t =
      Tensor::from_vector(values, shape, g_target == "CPU" ? TensorMemory::CPU : TensorMemory::DSP);
  t.layout = shape.size() == 3U ? TensorLayout::HWC : TensorLayout::Unknown; // Cast needs one
  return t;
}

Tensor int8(const Shape& shape, int frame) {
  return tensor<std::int8_t>(shape, frame,
                             [](std::uint32_t n) { return static_cast<std::int8_t>(n); });
}

InputOptions declared(const Shape& shape) {
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  in.dtype = TensorDType::Int8;
  in.shape = shape;
  return in;
}

std::shared_ptr<Node> dequant() {
  DequantOptions options;
  options.q_scale = 20.0;
  options.q_zp = 3;
  return nodes::Dequant(options);
}

Graph line(const std::vector<std::shared_ptr<Node>>& nodes, InputOptions in = {},
           OutputOptions out = {}) {
  GraphOptions options;
  options.processcvu_requested_run_target = g_target;
  Graph g(options);
  g.add(nodes::Input("in", std::move(in)));
  for (const auto& node : nodes) {
    g.add(node);
  }
  g.add(nodes::Output("out", out));
  return g;
}

Sample stamped(const TensorList& tensors, int frame) {
  Sample s =
      tensors.size() == 1U ? make_tensor_sample("in", tensors[0]) : sample_from_tensors(tensors);
  s.frame_id = 100 + frame;
  s.stream_id = "cam";
  return s;
}

using MakeFrame = std::function<TensorList(int frame)>;

// The tensors a frame publishes, all of what a program can read of each but its place in memory,
// which is each backend's own: the names and their order, the types, and the bytes. A kernel that
// says how much of a tensor it filled (`filled`: the bytes of published tensor i of `all`) leaves
// the rest as it was.
using Filled = std::function<std::size_t(const TensorList& all, std::size_t i)>;
void published(const std::string& at, const TensorList& all, sima_test::Reference& ref,
               const Filled& filled) {
  ref.equal(at + ".count", std::to_string(all.size()));
  for (std::size_t i = 0; i < all.size(); ++i) {
    const Tensor& t = all[i];
    const std::string one = all.size() == 1U ? at : at + "." + std::to_string(i);
    ref.equal(one + ".tensor", sima_test::text(t.dtype) + sima_test::text(t.shape) +
                                   sima_test::text(t.layout) +
                                   sima_test::text(t.semantic.quant.has_value()));
    if (all.size() > 1U) {
      ref.equal(one + ".route",
                std::vector<std::string>{t.route.name, std::to_string(t.route.logical_index),
                                         std::to_string(t.route.route_slot)});
    }
    std::vector<std::uint8_t> bytes = t.copy_dense_bytes_tight();
    if (filled) {
      bytes.resize(std::min(bytes.size(), filled(all, i)));
    }
    ref.equal(one + ".bytes", sima_test::bytes_digest(bytes));
  }
}

std::vector<std::string> digests(const TensorList& all) {
  std::vector<std::string> out;
  for (const Tensor& t : all) {
    out.push_back(sima_test::bytes_digest(t.copy_dense_bytes_tight()));
  }
  return out;
}

// kFrames frames through `node`, `seeded` with the first one's like. Everything of a pulled Sample
// is compared, but for its sequence number: a build's seed takes one on Dataflow. The program
// keeps every frame's tensors to the end, and one tensor of the first frame longer than the Run.
void frames(const std::string& key, const std::shared_ptr<Node>& node, const MakeFrame& make,
            sima_test::Reference& ref, InputOptions in = {}, bool seeded = true,
            const Filled& filled = {}) {
  Graph g = line({node}, std::move(in));
  Run run = seeded ? g.build(make(9)) : g.build();
  std::vector<TensorList> kept;
  std::vector<std::vector<std::string>> pulled; // each kept tensor's bytes at its pull
  Sample s;
  for (int f = 0; f < kFrames; ++f) {
    const std::string at = key + "." + std::to_string(f);
    PullError error;
    require(run.push("in", stamped(make(f), f)), at + ": push");
    require(run.pull("out", 20000, s, &error) == PullStatus::Ok, at + ": " + error.message);
    ref.equal(at + ".sample", std::vector<std::string>{std::to_string(s.frame_id), s.stream_id,
                                                       s.stream_label, s.media_type, s.payload_tag,
                                                       sima_test::text(s.kind), s.caps_string});
    kept.push_back(tensors_from_sample(s, true));
    pulled.push_back(digests(kept.back()));
    published(at, kept.back(), ref, filled);
  }
  for (std::size_t f = 0; f < kept.size(); ++f) {
    require(digests(kept[f]) == pulled[f], key + ": a later frame wrote into kept tensors");
  }
  const TensorList last{kept.front().back()};
  kept.clear();
  s = {};
  run.close();
  require(digests(last).back() == pulled.front().back(), key + ": a kept tensor outlives its Run");
  std::cout << "[OK] " << key << "\n";
}

void dequants(sima_test::Reference& ref) {
  for (const Shape& shape : {Shape{1, 8, 8, 4}, Shape{8, 8, 4}, Shape{3, 5}, Shape{1, 7}}) {
    frames(
        "dequant" + sima_test::text(shape), dequant(),
        [&](int f) { return TensorList{int8(shape, f)}; }, ref);
  }
  // The Node's own quantization holds, not the tensor's.
  const auto other = [](int f) {
    Tensor t = int8({1, 8, 8, 4}, f);
    t.semantic.quant.emplace().scale = 0.25F;
    return TensorList{t};
  };
  frames("dequant, another quantization", dequant(), other, ref);
}

void casts(sima_test::Reference& ref) {
  const Shape shape{16, 16, 8};
  CastOptions cast;
  cast.direction = CastDirection::Fp32ToBf16;
  const auto fp32 = [&](int f) {
    return TensorList{tensor<float>(
        shape, f, [](std::uint32_t n) { return static_cast<float>(n) * 0.25F - 100.0F; })};
  };
  frames("cast to bf16", nodes::Cast(cast), fp32, ref);
  cast.direction = CastDirection::Bf16ToFp32;
  const auto bf16 = [&](int f) {
    Tensor t = tensor<std::uint16_t>(
        shape, f, [](std::uint32_t n) { return static_cast<std::uint16_t>(0x3F80U + n % 512U); });
    t.dtype = TensorDType::BFloat16;
    return TensorList{t};
  };
  frames("cast to fp32", nodes::Cast(cast), bf16, ref);
}

Tensor named(const char* name, Tensor t, TensorLayout layout = TensorLayout::Unknown) {
  t.route.name = name;
  t.layout = layout;
  return t;
}

// Two inputs, three outputs; a frame's pillar count says how many rows of the first two hold one.
void voxelize(sima_test::Reference& ref) {
  SimaVoxelizeOptions options;
  options.voxel_size = {1.0F, 1.0F, 4.0F};
  options.point_cloud_range = {0.0F, 0.0F, -2.0F, 8.0F, 8.0F, 2.0F};
  options.quantization = {4.0F, -3, SimaQuantRounding::NearestEven};
  options.max_pillars = 24;
  options.max_points_per_pillar = 8;
  options.target = g_target == "CPU" ? SimaKernelTarget::CPU : SimaKernelTarget::DSP;
  const auto points = [](int f) {
    return TensorList{
        named("points",
              tensor<float>({64, 4}, f,
                            [](std::uint32_t n) { return static_cast<float>(n % 61U) * 0.125F; })),
        named("point_count",
              tensor<std::int32_t>({1}, f, [f](std::uint32_t) { return 64 - 5 * f; }))};
  };
  frames("voxelize", nodes::SimaVoxelize(options), points, ref);
}

// Three inputs and the point count, a constant of the Node; with new features a second kernel, on
// the second image. A feature list is its count and then as many entries of three.
void track_klt(sima_test::Reference& ref) {
  if (g_target == "CPU") {
    std::cout << "[SKIP] track_klt: its kernels run on the EV74 only\n";
    return;
  }
  const auto inputs = [](int f) {
    const auto image = [](const char* name, int shift) {
      Tensor t = tensor<std::uint8_t>({1, 96, 128}, 0, [shift](std::uint32_t n) {
        const std::uint32_t i = n / 7U, x = i % 128U + static_cast<std::uint32_t>(shift);
        return static_cast<std::uint8_t>(((x / 8U + i / 128U / 8U) % 2U) * 160U + x % 32U);
      });
      t.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W};
      return named(name, std::move(t), TensorLayout::HW);
    };
    return TensorList{image("prev_image", f), image("cur_image", f + 1),
                      named("input_points",
                            tensor<std::int32_t>({1, 20, 2}, f,
                                                 [](std::uint32_t n) {
                                                   return static_cast<std::int32_t>(24U + n % 48U);
                                                 }),
                            TensorLayout::HW)};
  };
  const Filled features = [](const TensorList& all, std::size_t i) {
    const std::vector<std::uint8_t> bytes = all[i].copy_dense_bytes_tight();
    std::int32_t count = 0;
    std::memcpy(&count, bytes.data(), sizeof(count));
    return i < 2U ? bytes.size() : 4U * (1U + 3U * static_cast<std::size_t>(count));
  };
  for (const bool detect : {false, true}) {
    TrackKLTOptions options;
    options.width = 128;
    options.height = 96;
    options.num_points = 20;
    options.detect_new_features = detect;
    frames(detect ? "track_klt, new features" : "track_klt", nodes::TrackKLT(options), inputs, ref,
           {}, true, features);
  }
}

void declared_input(sima_test::Reference& ref) {
  const InputOptions in = declared({1, 8, 8, 4});
  frames(
      "declared", dequant(), [&](int f) { return TensorList{int8(in.shape, f)}; }, ref, in,
      /*seeded=*/false);
}

// One declared Input that feeds a Node and an Output of its own.
void beside(sima_test::Reference& ref) {
  GraphOptions options;
  options.processcvu_requested_run_target = g_target;
  Graph in;
  in.add(nodes::Input("in", declared({1, 8, 8, 4})));
  Graph floats;
  floats.add(dequant());
  floats.add(nodes::Output("floats"));
  Graph raw;
  raw.add(nodes::Output("raw"));
  Graph g(options);
  g.connect(in, floats);
  g.connect(in, raw);
  Run run = g.build();
  for (int f = 0; f < kFrames; ++f) {
    require(run.push("in", stamped({int8({1, 8, 8, 4}, f)}, f)), "beside: push");
    for (const char* name : {"floats", "raw"}) {
      Sample s;
      require(run.pull(name, 20000, s) == PullStatus::Ok, std::string("beside: pull ") + name);
      ref.equal(
          "beside." + std::to_string(f) + name,
          sima_test::bytes_digest(tensors_from_sample(s, true).at(0).copy_dense_bytes_tight()));
    }
  }
  run.close();
}

std::string build_error(Graph g, const TensorList& seed) {
  try {
    (void)(seed.empty() ? g.build() : g.build(seed));
  } catch (const NeatError& error) {
    return error.report().error_code + ": " + error.what();
  }
  return "built";
}

void mistake(sima_test::Reference& ref) {
  const Tensor wide = tensor<std::int16_t>(
      {1, 8, 8, 4}, 0, [](std::uint32_t n) { return static_cast<std::int16_t>(n); });
  const std::string error = build_error(line({dequant()}), {wide});
  require_contains(error, "Dequant requires INT8 input and FP32 output", "INT16 into Dequant");
  ref.equal("mistake", error);
}

void refused() {
  const TensorList seed{int8({1, 8, 8, 4}, 0)};
  const auto says = [](const std::string& error, const std::string& text) {
    require_contains(error, "is not carried by the Dataflow backend", error);
    require_contains(error, text, error);
    std::cout << "[refused] " << error << "\n";
  };
  says(build_error(line({dequant()}), {}), "declare them with InputOptions::shape and dtype");
  says(build_error(line({dequant(), nodes::Custom("identity")}), seed),
       "it is a GStreamer fragment");
  InputOptions caps;
  caps.caps_override = "application/vnd.simaai.tensor";
  says(build_error(line({dequant()}, caps), seed), "option InputOptions::caps_override");
  OutputOptions drop;
  drop.drop = true;
  says(build_error(line({dequant()}, {}, drop), seed), "option OutputOptions::drop");

  Graph g = line({dequant()}, declared({1, 8, 8, 4}));
  Run run = g.build(seed);
  bool failed = false;
  try {
    failed = !run.push("in", TensorList{int8({1, 8, 4, 4}, 0)});
  } catch (const NeatError& error) {
    failed = error.report().error_code == error_codes::kInputShape;
    std::cout << "[refused] " << error.what() << "\n";
  }
  require(failed, "a tensor of another shape fails its push");
  require(run.push("in", seed), "push after the refusal");
  Sample after;
  require(run.pull("out", 20000, after) == PullStatus::Ok, "pull after the refusal");
  run.close();
}

// Every processing Node alone between an Input and an Output, with options and tensors it may not
// take: the build gives a Run or a NeatError, whatever the Node.
void every_node() {
  ResizeOptions resize;
  resize.width = 32;
  resize.height = 24;
  ResizeOptions bounded = resize;
  bounded.max_input_width = 128;
  bounded.max_input_height = 96;
  const std::vector<std::pair<const char*, std::function<std::shared_ptr<Node>()>>> all{
      {"Preproc", [] { return nodes::Preproc(); }},
      {"Resize", [&] { return nodes::Resize(resize); }},
      {"Resize with bounds", [&] { return nodes::Resize(bounded); }},
      {"ColorConvert", [] { return nodes::ColorConvert(); }},
      {"Normalization", [] { return nodes::Normalization(); }},
      {"Cast", [] { return nodes::Cast(); }},
      {"CastTess", [] { return nodes::CastTess(); }},
      {"Quant", [] { return nodes::Quant(); }},
      {"QuantTess", [] { return nodes::QuantTess(); }},
      {"Tess", [] { return nodes::Tess(); }},
      {"Dequant", [] { return nodes::Dequant(); }},
      {"Detess", [] { return nodes::Detess(); }},
      {"DetessCast", [] { return nodes::DetessCast(); }},
      {"DetessDequant", [] { return nodes::DetessDequant(); }},
      {"SimaArgMax", [] { return nodes::SimaArgMax(); }},
      {"ResizeArgMax", [] { return nodes::ResizeArgMax({}); }},
      {"SimaBoxDecode",
       [] { return nodes::SimaBoxDecode(BoxDecodeOptions(BoxDecodeType::YoloV8)); }},
      {"SimaVoxelize", [] { return nodes::SimaVoxelize({}); }},
      {"SimaPillarScatter", [] { return nodes::SimaPillarScatter({}); }},
      {"SimaBEVPool", [] { return nodes::SimaBEVPool({}); }},
      {"SimaBEVPoolPlan", [] { return nodes::SimaBEVPoolPlan({}); }},
      {"SimaCenterHeadDecode", [] { return nodes::SimaCenterHeadDecode({}); }},
      {"FeatureHistogram", [] { return nodes::FeatureHistogram(); }},
      {"GriderFast", [] { return nodes::GriderFast(); }},
      {"TrackDescriptor", [] { return nodes::TrackDescriptor(); }},
      {"TrackKLT", [] { return nodes::TrackKLT(); }},
      {"MetoakDepth", [] { return nodes::MetoakDepth(); }},
      {"VideoConvert", [] { return nodes::VideoConvert(); }},
      {"VideoScale", [] { return nodes::VideoScale(); }},
  };
  const Tensor image = tensor<std::uint8_t>(
      {48, 64, 3}, 0, [](std::uint32_t n) { return static_cast<std::uint8_t>(n); });
  const std::vector<std::pair<const char*, TensorList>> seeds{
      {"no seed", {}},
      {"an image", {image}},
      {"INT8", {int8({1, 8, 8, 4}, 0)}},
      {"three tensors", {image, image, int8({1, 8, 2}, 0)}}};
  for (const auto& [name, make] : all) {
    std::shared_ptr<Node> node;
    try {
      node = make();
    } catch (const std::exception& error) {
      std::cout << "[options] " << name << ": " << error.what() << "\n";
      continue;
    }
    for (const auto& [seeded, seed] : seeds) {
      std::cout << "[build] " << name << ", " << seeded << ": "
                << build_error(line({node}), seed).substr(0, 300) << "\n";
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  g_target = sima_test::arg_value(argc, argv, "target", g_target);
  return sima_test::run_test("unit_dataflow_nodes_test", [&] {
    sima_test::Reference ref = sima_test::Reference::from_args(argc, argv);
    const std::string only = sima_test::arg_value(argc, argv, "row");
    const auto row = [&](const std::string& name, const std::function<void()>& body) {
      if (only.empty() || only == name) {
        body();
        std::cout << "[row] " << name << " ok\n";
      }
    };
    row("dequant", [&] { dequants(ref); });
    row("casts", [&] { casts(ref); });
    row("voxelize", [&] { voxelize(ref); });
    row("track_klt", [&] { track_klt(ref); });
    row("declared", [&] { declared_input(ref); });
    row("beside", [&] { beside(ref); });
    row("mistake", [&] { mistake(ref); });
    if (sima_test::on_dataflow()) {
      row("refused", refused);
      row("every_node", every_node);
    }
    ref.finish();
  });
}
