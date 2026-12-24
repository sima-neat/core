// Processing Nodes that a program puts into a Graph itself, without a Model: the same graph and the
// same frames on both backends, compared with GStreamer's record (support/backend_selection.h).
// The kernels run on the A65; --target=<GraphOptions::processcvu_requested_run_target> runs them
// elsewhere. Rows (--row=<name> runs one): dequant, casts, declared (a shape and no seed), beside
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

#include <cstdint>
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

Sample stamped(const Tensor& t, int frame) {
  Sample s = make_tensor_sample("in", t);
  s.frame_id = 100 + frame;
  s.stream_id = "cam";
  return s;
}

using MakeFrame = std::function<Tensor(int frame)>;

// kFrames frames through `node`, `seeded` with the first one's like. Everything of a pulled Sample
// is compared, but for its sequence number: a build's seed takes one on Dataflow.
void frames(const std::string& key, const std::shared_ptr<Node>& node, const MakeFrame& make,
            sima_test::Reference& ref, InputOptions in = {}, bool seeded = true) {
  Graph g = line({node}, std::move(in));
  Run run = seeded ? g.build(TensorList{make(9)}) : g.build();
  Sample s;
  for (int f = 0; f < kFrames; ++f) {
    const std::string at = key + "." + std::to_string(f);
    PullError error;
    require(run.push("in", stamped(make(f), f)), at + ": push");
    require(run.pull("out", 20000, s, &error) == PullStatus::Ok, at + ": " + error.message);
    const Tensor t = tensors_from_sample(s, true).at(0);
    ref.equal(at + ".sample", std::vector<std::string>{std::to_string(s.frame_id), s.stream_id,
                                                       s.stream_label, s.media_type, s.payload_tag,
                                                       sima_test::text(s.kind), s.caps_string});
    ref.equal(at + ".tensor", sima_test::text(t.dtype) + sima_test::text(t.shape) +
                                  sima_test::text(t.layout) +
                                  sima_test::text(t.semantic.quant.has_value()));
    ref.equal(at + ".bytes", sima_test::bytes_digest(t.copy_dense_bytes_tight()));
  }
  run.close();
  std::cout << "[OK] " << key << "\n";
}

void dequants(sima_test::Reference& ref) {
  for (const Shape& shape : {Shape{1, 8, 8, 4}, Shape{8, 8, 4}, Shape{3, 5}, Shape{1, 7}}) {
    frames(
        "dequant" + sima_test::text(shape), dequant(), [&](int f) { return int8(shape, f); }, ref);
  }
  // The Node's own quantization holds, not the tensor's.
  const auto other = [](int f) {
    Tensor t = int8({1, 8, 8, 4}, f);
    t.semantic.quant.emplace().scale = 0.25F;
    return t;
  };
  frames("dequant, another quantization", dequant(), other, ref);
}

void casts(sima_test::Reference& ref) {
  const Shape shape{16, 16, 8};
  CastOptions cast;
  cast.direction = CastDirection::Fp32ToBf16;
  const auto fp32 = [&](int f) {
    return tensor<float>(shape, f,
                         [](std::uint32_t n) { return static_cast<float>(n) * 0.25F - 100.0F; });
  };
  frames("cast to bf16", nodes::Cast(cast), fp32, ref);
  cast.direction = CastDirection::Bf16ToFp32;
  const auto bf16 = [&](int f) {
    Tensor t = tensor<std::uint16_t>(
        shape, f, [](std::uint32_t n) { return static_cast<std::uint16_t>(0x3F80U + n % 512U); });
    t.dtype = TensorDType::BFloat16;
    return t;
  };
  frames("cast to fp32", nodes::Cast(cast), bf16, ref);
}

void declared_input(sima_test::Reference& ref) {
  const InputOptions in = declared({1, 8, 8, 4});
  frames(
      "declared", dequant(), [&](int f) { return int8(in.shape, f); }, ref, in, /*seeded=*/false);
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
    require(run.push("in", stamped(int8({1, 8, 8, 4}, f), f)), "beside: push");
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
