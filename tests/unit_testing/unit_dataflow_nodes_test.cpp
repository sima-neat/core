// Processing Nodes that a program puts into a Graph itself, without a Model: the same graph and the
// same frames on both backends, compared with GStreamer's record (support/backend_selection.h).
// The kernels run on the A65; --target=<GraphOptions::processcvu_requested_run_target> runs them
// elsewhere. Rows (--row=<name> runs one): dequant, casts, argmax, voxelize and track_klt (several
// inputs and outputs, kernel constants), preproc (its input's size from the build), held (more
// results kept than a stage has slots), single_calls (Graph::run's memory), declared (a shape and
// no seed), first_item (neither), beside (an Output of the Input's own), combined (what a Node
// gives and what is pushed, by frame_id), pushed_facts (Semantic::preprocess of a pushed tensor),
// own_facts (what else a pushed tensor says of itself), decode (BoxDecode of pushed heads, each
// frame in the image geometry that it states), queues,
// queue_limits, queue_overflow (Queue nodes), placement (OutputOptions::placement), unnamed (the
// branches of a Combine without a name), mistake (the same error on both backends), refused (what
// Dataflow does not carry says what to do), every_node (any Node builds or says why).

#include "builder/Node.h"
#include "dataflow/dataflow.h"
#include "neat/nodes.h"
#include "nodes/common/Queue.h"
#include "nodes/sima/Quant.h"
#include "nodes/sima/Tess.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "support/graph_validate.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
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

InputOptions declared(const Shape& shape, TensorDType dtype = TensorDType::Int8) {
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  in.dtype = dtype;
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

// The tensors a frame publishes: their names, order and types, each one's place in the result, and
// the bytes. A kernel that says how much of a tensor it filled (`filled`: the bytes of published
// tensor i of `all`) leaves the rest as it was.
using Filled = std::function<std::size_t(const TensorList& all, std::size_t i)>;
void published(const std::string& at, const TensorList& all, sima_test::Reference& ref,
               const Filled& filled) {
  ref.equal(at + ".count", std::to_string(all.size()));
  for (std::size_t i = 0; i < all.size(); ++i) {
    const Tensor& t = all[i];
    const std::string one = all.size() == 1U ? at : at + "." + std::to_string(i);
    ref.equal(one + ".tensor", sima_test::text(t.dtype) + sima_test::text(t.shape) +
                                   sima_test::text(t.layout) +
                                   sima_test::text(t.semantic.quant.has_value()) +
                                   (t.semantic.tess ? "tess " + t.semantic.tess->format : ""));
    if (all.size() > 1U) {
      ref.equal(one + ".route",
                std::vector<std::string>{t.route.name, std::to_string(t.route.logical_index),
                                         std::to_string(t.route.route_slot),
                                         std::to_string(t.byte_offset)});
    }
    std::vector<std::uint8_t> bytes = t.copy_dense_bytes_tight();
    if (filled) {
      bytes.resize(std::min(bytes.size(), filled(all, i)));
    }
    ref.equal(one + ".bytes", sima_test::bytes_digest(bytes));
  }
}

// The results that a program keeps, each with its bytes at the pull: nothing may write them again.
struct Kept {
  std::vector<std::pair<TensorList, std::string>> results;

  static std::string digest(const TensorList& all) {
    std::string out;
    for (const Tensor& t : all) {
      out += sima_test::bytes_digest(t.copy_dense_bytes_tight());
    }
    return out;
  }
  void add(const TensorList& all) {
    results.emplace_back(all, digest(all));
  }
  void check(const std::string& key) const {
    for (const auto& [all, pulled] : results) {
      require(digest(all) == pulled, key + ": a kept result changed");
    }
  }
};

// kFrames frames through `node`, `seeded` with the first one's like. Everything of a pulled Sample
// is compared, but for its sequence number: a build's seed takes one on Dataflow. The program
// keeps every frame's tensors to the end, and one tensor of the first frame longer than the Run.
void frames(const std::string& key, const std::shared_ptr<Node>& node, const MakeFrame& make,
            sima_test::Reference& ref, InputOptions in = {}, bool seeded = true,
            const Filled& filled = {}) {
  Graph g = line({node}, std::move(in));
  Run run = seeded ? g.build(make(9)) : g.build();
  Kept kept;
  Sample s;
  for (int f = 0; f < kFrames; ++f) {
    const std::string at = key + "." + std::to_string(f);
    PullError error;
    require(run.push("in", stamped(make(f), f)), at + ": push");
    require(run.pull("out", 20000, s, &error) == PullStatus::Ok, at + ": " + error.message);
    ref.equal(at + ".sample", std::vector<std::string>{std::to_string(s.frame_id), s.stream_id,
                                                       s.stream_label, s.media_type, s.payload_tag,
                                                       sima_test::text(s.kind), s.caps_string});
    kept.add(tensors_from_sample(s, true));
    published(at, kept.results.back().first, ref, filled);
  }
  kept.check(key);
  Kept last;
  last.add({kept.results.front().first.back()});
  kept = {};
  s = {};
  run.close();
  last.check(key + ", its Run closed");
  std::cout << "[OK] " << key << "\n";
}

// Graph::run's Run takes one tensor a call: the memory of a tensor that the program has let go
// serves a later one, although the kernel knows its buffer, and two kept results stop no call
// (Dataflow only: how many GStreamer lets a caller keep is its pool's matter).
void single_calls(sima_test::Reference& ref) {
  Graph g = line({dequant()});
  std::deque<TensorList> kept;
  std::set<const void*> places;
  for (int f = 0; f < 20; ++f) {
    const TensorList frame = {int8({1, 64, 64, 4}, f).to(Device{DeviceType::DSP, 0})};
    places.insert(frame[0].map(MapMode::Read).data);
    kept.push_back(g.run(frame));
    ref.equal("single call " + std::to_string(f), Kept::digest(kept.back()));
    if (kept.size() == (sima_test::on_dataflow() ? 3U : 1U)) {
      kept.pop_front();
    }
  }
  require(!sima_test::on_dataflow() || places.size() <= 4U,
          "twenty tensors lay at " + std::to_string(places.size()) + " places");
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

// One tensor in and out, without a format of its own.
void argmax(sima_test::Reference& ref) {
  const auto scores = [](int f) {
    return TensorList{tensor<float>(
        {4, 6, 5}, f, [](std::uint32_t n) { return static_cast<float>(n * 2654435761U % 997U); })};
  };
  frames("argmax", nodes::SimaArgMax(), scores, ref);
}

Tensor named(const char* name, Tensor t, TensorLayout layout = TensorLayout::Unknown) {
  t.route.name = name;
  t.layout = layout;
  return t;
}

// Two inputs, three outputs; a frame's pillar count says how many rows of the first two hold one.
std::shared_ptr<Node> voxelizer() {
  SimaVoxelizeOptions options;
  options.voxel_size = {1.0F, 1.0F, 4.0F};
  options.point_cloud_range = {0.0F, 0.0F, -2.0F, 8.0F, 8.0F, 2.0F};
  options.quantization = {4.0F, -3, SimaQuantRounding::NearestEven};
  options.max_pillars = 24;
  options.max_points_per_pillar = 8;
  options.target = g_target == "CPU" ? SimaKernelTarget::CPU : SimaKernelTarget::DSP;
  return nodes::SimaVoxelize(options);
}

TensorList points(int f) {
  return {named("points", tensor<float>({64, 4}, f,
                                        [](std::uint32_t n) {
                                          return static_cast<float>(n % 61U) * 0.125F;
                                        })),
          named("point_count",
                tensor<std::int32_t>({1}, f, [f](std::uint32_t) { return 64 - 5 * (f % 10); }))};
}

void voxelize(sima_test::Reference& ref) {
  frames("voxelize", voxelizer(), points, ref);
  // The documented Input of a Node of several tensors.
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  in.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                     "storage=(string)tensorbuffer";
  frames("voxelize, caps", voxelizer(), points, ref, in);
}

// A program that keeps every result: once the stage's slots are all kept, the next result waits
// until one is given back, and no kept one changes.
void held() {
  constexpr std::size_t kMost = 40;
  Run run = line({voxelizer()}).build(points(9));
  Kept kept;
  PullStatus status = PullStatus::Ok;
  const auto pull = [&](int timeout_ms) {
    Sample s;
    status = run.pull("out", timeout_ms, s);
    if (status == PullStatus::Ok) {
      kept.add(tensors_from_sample(s, true));
    }
  };
  for (int f = 0; f < static_cast<int>(kMost) && status == PullStatus::Ok; ++f) {
    require(run.push("in", stamped(points(f), f)), "held: push");
    pull(2000);
  }
  std::cout << "[held] " << kept.results.size() << " results kept\n";
  require(kept.results.size() < kMost || !sima_test::on_dataflow(), "held: the slots are bounded");
  if (status == PullStatus::Timeout) {
    kept.check("held");
    kept.results.erase(kept.results.begin());
    pull(20000);
  }
  require(status == PullStatus::Ok, "held: a result given back lets the next one come");
  kept.check("held");
  run.close();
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
    return i != 2U || all.size() == 2U ? bytes.size()
                                       : 4U * (1U + 3U * static_cast<std::size_t>(count));
  };
  // With both, the second kernel's output is published in front of the first one's last.
  for (const auto& [detect, error] : {std::pair{false, false}, {true, false}, {true, true}}) {
    TrackKLTOptions options;
    options.width = 128;
    options.height = 96;
    options.num_points = 20;
    options.detect_new_features = detect;
    options.publish_error = error;
    frames(std::string("track_klt") + (detect ? ", new features" : "") + (error ? ", error" : ""),
           nodes::TrackKLT(options), inputs, ref, {}, true, features);
  }
}

// The first image says the size and the format that the Node's options leave open.
void preproc(sima_test::Reference& ref) {
  if (g_target == "CPU") {
    std::cout << "[SKIP] preproc: its kernel runs on the EV74 only\n";
    return;
  }
  PreprocOptions options;
  options.output_shape = {32, 32, 3};
  options.output_dtype = "INT8";
  options.q_scale = 1.0;
  options.q_zp = 0;
  options.tessellate = false;
  const auto image = [](int f) {
    Tensor t = tensor<std::uint8_t>({48, 64, 3}, f,
                                    [](std::uint32_t n) { return static_cast<std::uint8_t>(n); });
    t.layout = TensorLayout::HWC;
    t.semantic.image.emplace().format = ImageSpec::PixelFormat::BGR;
    return TensorList{t};
  };
  frames("preproc", nodes::Preproc(options), image, ref);
  // Without normalize "INT8" names the image's own bytes, 0 to 255, resized or not.
  options.normalize = false;
  frames("preproc, not normalized", nodes::Preproc(options), image, ref);
  options.output_shape = {48, 64, 3};
  frames("preproc, not normalized, the image's size", nodes::Preproc(options), image, ref);
}

// The default data type of PreprocOptions, and one that no pulled tensor has: refused when the
// graph is built, with what to set instead.
void preproc_data_types() {
  if (!sima_test::on_dataflow()) {
    return;
  }
  Tensor image =
      tensor<std::uint8_t>({48, 64, 3}, 0, [](std::uint32_t n) { return std::uint8_t(n); });
  image.layout = TensorLayout::HWC;
  image.semantic.image.emplace().format = ImageSpec::PixelFormat::BGR;
  for (const char* const dtype : {"INT16", "FP16"}) {
    PreprocOptions options;
    options.output_shape = {32, 32, 3};
    options.tessellate = false;
    options.output_dtype = dtype;
    Graph g;
    g.add(nodes::Input());
    g.add(nodes::Preproc(options));
    g.add(nodes::Output());
    require_neat_error([&] { (void)g.build(TensorList{image}); }, error_codes::kPipelineShape,
                       "set PreprocOptions::output_dtype to \"INT8\" or \"BF16\"");
  }
}

void declared_input(sima_test::Reference& ref) {
  const InputOptions in = declared({1, 8, 8, 4});
  frames(
      "declared", dequant(), [&](int f) { return TensorList{int8(in.shape, f)}; }, ref, in,
      /*seeded=*/false);
}

// The first item pushed says what the Node reads.
void first_item(sima_test::Reference& ref) {
  frames(
      "first item", dequant(), [](int f) { return TensorList{int8({1, 8, 8, 4}, f)}; }, ref, {},
      /*seeded=*/false);
  frames("first item, several tensors", voxelizer(), points, ref, {}, /*seeded=*/false);
  // Without a number of its own, with attributes and then without: every item takes the next one of
  // the process, the first item too, and no more than that one.
  Run run = line({dequant()}).build();
  std::int64_t before = 0;
  for (int f = 0; f < 6; ++f) {
    Sample s = make_tensor_sample("in", int8({1, 8, 8, 4}, f));
    if (f < 3) {
      s.attributes["frame"] = std::to_string(f);
    }
    require(run.push("in", s) && run.pull("out", 20000, s) == PullStatus::Ok,
            "first item: numbers");
    require(s.frame_id >= 0 && (f == 0 || s.frame_id == before + 1), "first item: one number each");
    before = s.frame_id;
    // GStreamer returns no attributes behind a Node.
    require(!sima_test::on_dataflow() || f >= 3 || s.attributes["frame"] == std::to_string(f),
            "first item: its attributes");
  }
  // Several items in one call, checked before the first one is queued: the same numbers.
  Sample several;
  several.kind = SampleKind::Bundle;
  for (int f = 0; f < 3; ++f) {
    several.fields.push_back(make_tensor_sample("in", int8({1, 8, 8, 4}, f)));
  }
  require(run.push("in", several) && run.push("in", several) && run.push("in", several.fields[0]),
          "first item: a push of several items");
  for (int f = 0; f < 7; ++f) {
    Sample s;
    require(run.pull("out", 20000, s) == PullStatus::Ok, "first item: a pull of several items");
    require(s.frame_id == before + 1,
            "first item: one number each, of several in one push: " + std::to_string(s.frame_id) +
                " after " + std::to_string(before));
    before = s.frame_id;
  }
  run.close();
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
  // Pushed in Sample::tensor, a frame comes back there, with its own caps text; the Node's result
  // is what it always is.
  Sample one;
  one.kind = SampleKind::Tensor;
  one.tensor = int8({1, 8, 8, 4}, 1);
  one.frame_id = 7;
  for (const char* caps : {"", "other/x-caps"}) {
    one.caps_string = caps;
    require(run.push("in", one), "beside: push of Sample::tensor");
    for (const char* name : {"floats", "raw"}) {
      Sample s;
      require(run.pull(name, 20000, s) == PullStatus::Ok && s.frame_id == 7, "beside: its pull");
      ref.equal("beside.form." + std::string(caps) + name,
                sima_test::text(s.kind) + sima_test::text(s.tensor.has_value()) +
                    sima_test::text(s.tensors.size()));
      ref.equal("beside.caps." + std::string(caps) + name,
                s.caps_string + " " + std::to_string(s.output_index));
    }
  }
  run.close();
  // An Input that declares no shape takes that of the build's first tensor.
  InputOptions open;
  open.payload_type = PayloadType::Tensor;
  Graph undeclared(options);
  Graph source;
  source.add(nodes::Input("in", open));
  undeclared.connect(source, floats);
  undeclared.connect(source, raw);
  Run seeded = undeclared.build(TensorList{int8({1, 8, 8, 4}, 9)});
  require(seeded.push("in", stamped({int8({1, 8, 8, 4}, 2)}, 2)), "beside: push, seeded");
  for (const char* name : {"floats", "raw"}) {
    Sample s;
    require(seeded.pull(name, 20000, s) == PullStatus::Ok, std::string("beside: seeded ") + name);
    ref.equal(std::string("beside.seeded.") + name,
              sima_test::bytes_digest(tensors_from_sample(s, true).at(0).copy_dense_bytes_tight()));
  }
  seeded.close();
}

// A tensor with the preprocess facts of an earlier stage, as a program carries them on.
Tensor from_picture(Tensor t, int width) {
  PreprocessRuntimeMeta& m = t.semantic.preprocess.emplace();
  m.original_width = width;
  m.original_height = 480;
  m.resized_width = m.resized_height = 640;
  m.resize_mode = "stretch";
  m.axis_perm = {0, 1, 2};
  m.affine_m00 = m.affine_scale_x = width / 640.0;
  return t;
}

// The facts of a pushed tensor come out with that frame's results, whatever is in the Run beside
// it; a frame without any gets none. Of several tensors the first that has facts gives them to all.
void pushed_facts(sima_test::Reference& ref) {
  const auto frame = [](std::size_t count, int f) {
    TensorList all;
    while (all.size() < count) { // each with memory of its own: GStreamer takes no buffer twice
      all.push_back(int8({1, 8, 8, 4}, f));
    }
    if (f % 2 == 0) {
      all.back() = from_picture(all.back(), 1000 + f);
    }
    return all;
  };
  for (const bool node : {false, true}) {
    const std::string at = node ? "facts.dequant." : "facts.";
    Run run = line(node ? std::vector<std::shared_ptr<Node>>{dequant()}
                        : std::vector<std::shared_ptr<Node>>{})
                  .build(frame(1, 9));
    for (int f = 0; f < 3; ++f) {
      require(run.push("in", stamped(frame(1, f), f)), at + "push");
    }
    for (int f = 0; f < 3; ++f) {
      Sample s;
      require(run.pull("out", 20000, s) == PullStatus::Ok && s.frame_id == 100 + f, at + "pull");
      ref.equal(at + std::to_string(f), sima_test::facts(tensors_from_sample(s, true).at(0)));
    }
    ref.equal(at + "list", sima_test::facts(run.run(frame(1, 4), 20000).at(0)));
    run.close();
  }
  Graph g;
  g.add(nodes::Input()).add(nodes::Output());
  Run run = g.build(frame(2, 9));
  for (int f = 0; f < 3; ++f) {
    const TensorList all = run.run(frame(2, f), 20000);
    const std::string at = "facts.two." + std::to_string(f);
    ref.equal(at + ".0", sima_test::facts(all.at(0)));
    ref.equal(at + ".1", sima_test::facts(all.at(1)));
  }
  run.close();
}

// What a letterbox of a 1280x720 image, or of one `larger` times that, into 640x640 leaves with a
// frame, `pad_top` rows above it.
void letterboxed(Tensor& t, int pad_top, int larger = 1) {
  PreprocessRuntimeMeta& m = t.semantic.preprocess.emplace();
  m.original_width = 1280 * larger;
  m.original_height = 720 * larger;
  m.resized_width = m.resized_height = m.scaled_width = 640;
  m.scaled_height = 360;
  m.pad_top = pad_top;
  m.pad_bottom = 280 - pad_top;
  m.resize_mode = "letterbox";
  m.affine_m00 = m.affine_scale_x = m.affine_m11 = m.affine_scale_y = 2.0 * larger;
  m.affine_m12 = m.affine_offset_y = -2.0 * larger * pad_top;
}

// The six heads of a YOLOv8 with a few boxes of two classes, from an image letterboxed so.
TensorList yolo_heads(int pad_top, int larger = 1) {
  static const TensorList heads = [] {
    TensorList all;
    for (const std::int64_t grid : {80, 40, 20}) {
      all.push_back(
          tensor<float>({grid, grid, 64}, 0, [](std::uint32_t n) { return n % 13 * 0.2F; }));
    }
    for (const std::uint32_t grid : {80U, 40U, 20U}) {
      const std::uint32_t row = grid * 80U * 7U; // tensor() counts in sevens
      all.push_back(tensor<float>({grid, grid, 80}, 0, [grid, row](std::uint32_t n) {
        return n == grid / 4U * row + grid / 2U * 560U             ? 2.0F
               : n == grid / 2U * row + grid / 4U * 560U + 5U * 7U ? 1.0F
                                                                   : -12.0F;
      }));
    }
    return all;
  }();
  TensorList all = heads;
  for (Tensor& t : all) {
    letterboxed(t, pad_top, larger);
  }
  return all;
}

// The decode as a step of its own; `size`: the Node states the image's.
Graph decode_line(bool size, OutputOptions out = {}) {
  return line({nodes::SimaBoxDecode(BoxDecodeType::YoloV8, 0.4, 0.5, 20, "", size ? 1280 : 0,
                                    size ? 720 : 0, 640, 640)},
              {}, out);
}

std::string pull_boxes(Run& run, std::int64_t* frame_id = nullptr, std::int64_t* number = nullptr) {
  Sample s;
  PullError error;
  require(run.pull("out", 20000, s, &error) == PullStatus::Ok, "decode: " + error.message);
  if (frame_id) {
    *frame_id = s.frame_id;
  }
  if (number) {
    *number = s.orig_input_seq;
  }
  return sima_test::bytes_digest(tensors_from_sample(s, true).at(0).copy_dense_bytes_tight());
}

// The boxes lie where the pushed heads say that their image lay in the canvas, although the Node
// states the image's size, and whatever the build's seed said.
void decode(sima_test::Reference& ref) {
  std::vector<std::string> own;
  for (const int pad_top : {140, 0}) {
    Run seeded = decode_line(true).build(yolo_heads(pad_top));
    require(seeded.push("in", stamped(yolo_heads(pad_top), 0)), "decode: push");
    own.push_back(pull_boxes(seeded));
    ref.equal("decode." + std::to_string(pad_top), own.back());
    seeded.close();
  }
  require(own[0] != own[1], "decode: the image's place in the canvas moves the boxes");
  Run centred = decode_line(true).build(yolo_heads(140));
  for (const int pad_top : {0, 140}) {
    require(centred.push("in", stamped(yolo_heads(pad_top), 0)), "decode: push");
    require(pull_boxes(centred) == own[pad_top == 0],
            "decode: heads of another geometry gave boxes in that of the seed");
  }
  centred.close();
}

// Geometry `g` of 20: another place in the canvas, and, unless the Node states it (`size`), another
// image size.
TensorList geometry_heads(int g, bool size = false) {
  return yolo_heads(14 * g, size ? 1 : 1 + g % 3);
}

// One Run, built without a seed, decodes frames of more geometries than it keeps kernels for, some
// of them waiting at once, and gives each its own boxes and its own number.
void decode_geometries(sima_test::Reference& ref) {
  constexpr int kGeometries = 20;
  constexpr int kWaiting = 3;
  for (const bool size : {true, false}) {
    const std::string at = std::string("decode, ") + (size ? "" : "no ") + "size stated";
    Run run = decode_line(size).build();
    std::vector<std::string> boxes;
    for (int round = 0; round < 3; ++round) {
      std::deque<int> waiting;
      const auto pull = [&] {
        std::int64_t frame = -1, number = -1;
        const std::string got = pull_boxes(run, &frame, &number);
        const int g = waiting.front();
        waiting.pop_front();
        require(frame == 100 + g && number == 7000 + g,
                at + ": frame " + std::to_string(frame) + ", number " + std::to_string(number) +
                    " in the place of " + std::to_string(g));
        if (round == 0) {
          boxes.push_back(got);
          ref.equal(at + "." + std::to_string(g), got);
        }
        require(got == boxes[static_cast<std::size_t>(g)],
                at + ": geometry " + std::to_string(g) + " in the boxes of another one");
      };
      for (int k = 0; k < kGeometries; ++k) {
        const int g = round == 1 ? kGeometries - 1 - k : k;
        Sample s = stamped(geometry_heads(g, size), g);
        s.orig_input_seq = 7000 + g;
        require(run.push("in", s), at + ": push");
        waiting.push_back(g);
        if (waiting.size() > kWaiting) {
          pull();
        }
      }
      while (!waiting.empty()) {
        pull();
      }
    }
    require(std::set<std::string>(boxes.begin(), boxes.end()).size() == boxes.size(),
            at + ": two geometries gave the same boxes");
    run.close();
  }
}

// More frames wait in front of the decode than the Run keeps geometries for, each of a geometry of
// its own.
void decode_waiting() {
  constexpr int kFrames = 28;
  const auto heads = [](int f) { return yolo_heads(14 * (f % 20), 1 + f / 20); };
  Run one = decode_line(false).build();
  std::vector<std::string> boxes;
  for (int f = 0; f < kFrames; ++f) {
    require(one.push("in", stamped(heads(f), f)), "decode waiting: push");
    boxes.push_back(pull_boxes(one));
  }
  one.close();
  // The decode waits for room behind it, and the frames in a queue in front of it.
  OutputOptions few;
  few.max_buffers = 1;
  RunOptions options;
  options.queue_depth = 1;
  QueueOptions queue;
  queue.max_buffers = kFrames;
  Run run = line({nodes::Queue(queue),
                  nodes::SimaBoxDecode(BoxDecodeType::YoloV8, 0.4, 0.5, 20, "", 0, 0, 640, 640)},
                 {}, few)
                .build(options);
  for (int f = 0; f < kFrames; ++f) {
    require(run.push("in", stamped(heads(f), f)), "decode waiting: push");
  }
  for (int f = 0; f < kFrames; ++f) {
    std::int64_t frame = -1;
    require(pull_boxes(run, &frame) == boxes[static_cast<std::size_t>(f)] && frame == 100 + f,
            "decode waiting: frame " + std::to_string(f) + " in the boxes of another geometry");
  }
  run.close();
}

// Heads that do not say what the decode needs, with GStreamer's sentence. Dataflow refuses the
// push, and the Run goes on.
void decode_refused() {
  const auto refused = [](const TensorList& heads, const char* why) {
    Run run = decode_line(false).build();
    std::string said;
    try {
      Sample s;
      PullError error;
      (void)run.push("in", stamped(heads, 0));
      (void)run.pull("out", 20000, s, &error);
      said = error.message;
    } catch (const std::exception& error) {
      said = error.what();
    }
    require_contains(said, why, "decode refused: " + said);
    if (sima_test::on_dataflow()) {
      require(run.push("in", stamped(geometry_heads(1), 1)), "decode refused: push");
      std::int64_t frame = -1;
      (void)pull_boxes(run, &frame);
      require(frame == 101, "decode refused: the Run goes on");
    }
    run.close();
  };
  TensorList silent = yolo_heads(0);
  for (Tensor& t : silent) {
    t.semantic.preprocess.reset();
  }
  refused(silent, "required resize-mode metadata is missing");
  TensorList other = yolo_heads(0);
  for (Tensor& t : other) {
    t.semantic.preprocess->pad_bottom -= 40;
  }
  refused(other, "preprocess destination dimensions differ from the checked model");
}

// Pushes of several threads, each of geometries of its own and of shared ones; and pushes that
// drop, whose dropped frames were the only ones of their geometry.
void decode_threads() {
  constexpr int kThreads = 4;
  constexpr int kEach = 24;
  std::map<int, std::string> boxes;
  {
    Run run = decode_line(false).build();
    for (int g = 0; g < 20; ++g) {
      require(run.push("in", stamped(geometry_heads(g), g)), "decode threads: push");
      boxes[g] = pull_boxes(run);
    }
    run.close();
  }
  for (const OverflowPolicy policy : {OverflowPolicy::Block, OverflowPolicy::KeepLatest}) {
    const bool drops = policy == OverflowPolicy::KeepLatest;
    const std::string at = drops ? "decode threads, dropping" : "decode threads";
    RunOptions options;
    options.overflow_policy = policy;
    options.queue_depth = 2;
    Run run = decode_line(false).build(options);
    std::atomic<int> refused{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        for (int k = 0; k < kEach; ++k) {
          const int g = (k % 3 == 0 ? k : t * 5 + k) % 20;
          const Sample s = stamped(geometry_heads(g), g);
          if (drops) {
            refused += run.try_push("in", s) ? 0 : 1;
          } else {
            require(run.push("in", s), at + ": push");
          }
        }
      });
    }
    const auto check = [&] {
      std::int64_t frame = -1;
      const std::string got = pull_boxes(run, &frame);
      require(got == boxes.at(static_cast<int>(frame - 100)),
              at + ": frame " + std::to_string(frame) + " in the boxes of another geometry");
    };
    if (!drops) {
      for (int n = 0; n < kThreads * kEach; ++n) {
        check();
      }
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    if (drops) {
      run.close_input();
      int pulled = 0;
      for (Sample s; run.pull("out", 20000, s) == PullStatus::Ok; ++pulled) {
        const auto all = tensors_from_sample(s, true).at(0).copy_dense_bytes_tight();
        require(sima_test::bytes_digest(all) == boxes.at(static_cast<int>(s.frame_id - 100)),
                at + ": frame " + std::to_string(s.frame_id) + " in the boxes of another geometry");
      }
      require(pulled > 0 && pulled <= kThreads * kEach - refused, at + ": pulled");
      std::cout << "[" << at << "] " << pulled << " pulled, " << refused << " refused\n";
    }
    run.close();
  }
}

// What a tensor says of itself, `all` of it or what a GStreamer buffer carries behind one Output.
std::string said(const Tensor& t, bool all) {
  const Semantic& s = t.semantic;
  std::ostringstream out;
  out << "layout " << static_cast<int>(t.layout);
  if (s.quant && s.quant->axis < 0) {
    out << " scale " << s.quant->scale << " " << s.quant->zero_point;
  } else if (s.quant) {
    out << " axis " << s.quant->axis;
    for (std::size_t i = 0; i < s.quant->scales.size(); ++i) {
      out << " " << s.quant->scales[i] << " " << s.quant->zero_points.at(i);
    }
  }
  if (s.image) {
    out << " image " << static_cast<int>(s.image->format) << " " << s.image->color_space;
  }
  if (all) {
    for (const TensorAxisSemantic axis : t.axis_semantics) {
      out << " " << static_cast<int>(axis);
    }
    out << " tess " << (s.tess ? s.tess->format : "") << " detection "
        << (s.detection ? s.detection->format : "") << " feature "
        << (s.feature ? s.feature->format : "") << " text " << (s.text ? s.text->encoding : "");
  }
  return out.str();
}

// Every frame comes back with what it said of itself, not with what the seed or the frame before it
// said: alone, of several tensors, from each of two Outputs and as a field of a Combine. Behind a
// Node it is the Node's. `kind` 0: numbers; 1: images; 2: what GStreamer carries only where it
// hands on the pushed Sample.
void own_facts(sima_test::Reference& ref) {
  using Axis = TensorAxisSemantic;
  const auto frame = [](int kind, int f) {
    Tensor t = tensor<std::uint8_t>({8, 8, 3}, f, [](std::uint32_t n) { return n & 0xffU; });
    Semantic& s = t.semantic;
    if (kind == 1) {
      s.image = ImageSpec{ImageSpec::PixelFormat::RGB, f % 3 == 0   ? "bt709"
                                                       : f % 3 == 1 ? ""
                                                                    : "bt601"};
    } else if (kind == 2) {
      t.axis_semantics = f % 2 == 0 ? std::vector{Axis::H, Axis::W, Axis::C} : std::vector<Axis>{};
      s.tess.emplace().format = "T" + std::to_string(f);
      s.detection = DetectionSpec{f % 2 == 0 ? "BBOX" : "BBOX_POSE"};
      s.feature = f % 2 == 0 ? std::nullopt : std::optional(FeatureSpec{"F"});
      s.text = f % 2 == 0 ? std::optional(TextSpec{}) : std::nullopt;
    } else if (f % 4 != 3) { // one scale, two sets of them that differ in the last, none
      s.quant = QuantSpec{0.5F, 1};
      if (f % 4 != 0) {
        *s.quant = {.axis = 2, .scales = {0.5F, 0.25F, 0.125F / f}, .zero_points = {1, 2, 3}};
      }
      t.layout = f % 4 == 1 ? TensorLayout::CHW : TensorLayout::HWC;
    }
    return t;
  };
  const OutputOptions every = OutputOptions::EveryFrame(8);
  for (const int kind : {0, 1, 2}) {
    for (const char* const route : {"one", "declared", "first", "several", "two", "combine"}) {
      const std::string at = "own facts " + std::to_string(kind) + ", " + route + ": ";
      const bool several = route == std::string("several");
      const bool shaped = route == std::string("declared");
      const bool shared = route == std::string("two") || route == std::string("combine");
      if ((kind == 2 && !shared && !sima_test::on_dataflow()) || // refused, or not carried
          (kind == 1 && (several || shaped) && !sima_test::on_dataflow())) {
        continue;
      }
      std::vector<std::string> names{"a"};
      const auto in =
          nodes::Input("in", shaped ? declared({8, 8, 3}, TensorDType::UInt8) : InputOptions{});
      Graph g;
      if (route == std::string("combine")) {
        const auto pair = nodes::Output("a", {.combine_policy = CombinePolicy::ByFrame});
        g.connect(in, pair).connect(nodes::Input("other"), pair);
      } else if (several) { // GStreamer takes them in an unnamed Graph only
        g.add(nodes::Input()).add(nodes::Output(every));
      } else {
        g.connect(in, nodes::Output("a", every));
      }
      if (route == std::string("two")) {
        g.connect(in, nodes::Output("b", every));
        names.push_back("b");
      }
      const auto item = [&](int f) {
        return several ? TensorList{frame(0, 3), frame(kind, f)} : TensorList{frame(kind, f)};
      };
      Run run = route == std::string("one") || shaped || several ? g.build(item(0)) : g.build();
      for (int f = 0; f < 6; ++f) { // all wait before the first is pulled
        const Sample s = stamped(item(f), f);
        require(several ? run.push(s) : run.push("in", s), at + "push");
        if (route == std::string("combine")) {
          require(run.push("other", stamped({frame(kind, f + 1)}, f)), at + "push other");
        }
      }
      for (int f = 0; f < 6; ++f) {
        for (const std::string& name : names) {
          Sample s;
          require((several ? run.pull(20000, s) : run.pull(name, 20000, s)) == PullStatus::Ok,
                  at + "pull");
          const bool all = shared || sima_test::on_dataflow();
          const Sample& mine = s.fields.empty() ? s : s.fields.at(0);
          const Tensor got = tensors_from_sample(mine, true).back();
          require(said(got, all) == said(frame(kind, f), all),
                  at + "frame " + std::to_string(f) + " says " + said(got, all) + ", pushed " +
                      said(frame(kind, f), all));
          require(s.fields.empty() || said(tensors_from_sample(s.fields.at(1), true).at(0), all) ==
                                          said(frame(kind, f + 1), all),
                  at + "the other field's");
          const std::string colour = got.semantic.image ? got.semantic.image->color_space : "";
          require(shared || several ||
                      mine.caps_string.ends_with("colorimetry=(string)" + colour) ==
                          !colour.empty(),
                  at + "caps " + mine.caps_string);
          if (kind == 2 && !shared && !several) {
            require_contains(mine.caps_string,
                             f % 2 == 0 ? "format=(string)BBOX," : "format=(string)BBOX_POSE,", at);
          }
        }
      }
      run.close();
    }
  }
  Run run = line({dequant()}).build(TensorList{int8({1, 8, 8, 4}, 0)});
  Tensor scaled = int8({1, 8, 8, 4}, 1);
  scaled.semantic.quant = QuantSpec{0.25F, 9};
  const TensorList plain = run.run(TensorList{int8({1, 8, 8, 4}, 1)}, 20000);
  require(said(run.run(TensorList{scaled}, 20000).at(0), true) == said(plain.at(0), true),
          "own facts: a Node's result says what the Node made");
  ref.equal("own facts, a Node", said(plain.at(0), false));
  run.close();
}

// What a Node gives combined with what is pushed: into its own Input, then into another one.
void combined(sima_test::Reference& ref) {
  for (const bool two : {false, true}) {
    GraphOptions options;
    options.processcvu_requested_run_target = g_target;
    const auto in = nodes::Input("in", declared({1, 8, 8, 4}));
    const auto other = two ? nodes::Input("other", declared({1, 8, 8, 4})) : in;
    Graph floats;
    floats.add(dequant());
    floats.add(nodes::Output("floats"));
    const auto raw = nodes::Output("raw");
    const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    Graph g(options);
    g.connect(in, floats).connect(other, raw).connect(floats, pair).connect(raw, pair);
    Run run = g.build();
    for (const int f : {0, 1, 3, 2}) { // the numbers go back once
      if (two) {
        require(run.push("other", stamped({int8({1, 8, 8, 4}, f + 7)}, f)), "combined: push other");
      }
      const Tensor t = int8({1, 8, 8, 4}, f);
      require(run.push("in", stamped({f == 1 ? t : from_picture(t, 1000 + f)}, f)),
              "combined: push");
      Sample s;
      require(run.pull("pair", 20000, s) == PullStatus::Ok && s.fields.size() == 2U,
              "combined: pull");
      for (const Sample& field : s.fields) {
        ref.equal((two ? "combined, two inputs." : "combined.") + std::to_string(f) +
                      field.stream_label,
                  std::vector<std::string>{
                      std::to_string(s.frame_id), std::to_string(field.frame_id), field.stream_id,
                      sima_test::facts(tensors_from_sample(field, true).at(0)),
                      sima_test::bytes_digest(
                          tensors_from_sample(field, true).at(0).copy_dense_bytes_tight())});
      }
    }
    run.close();
  }
}

std::shared_ptr<Node> queue(std::optional<int> most,
                            OverflowPolicy policy = OverflowPolicy::Block) {
  QueueOptions options;
  options.max_buffers = most;
  options.overflow_policy = policy;
  return nodes::Queue(options);
}

// What a Queue holds can be pushed ahead of the first pull, and it changes no byte. The Queue of a
// Graph that was saved and loaded holds as much.
void queues(sima_test::Reference& ref) {
  CastOptions cast;
  cast.direction = CastDirection::Fp32ToBf16;
  for (const std::optional<int> most : {std::optional<int>{1}, std::optional<int>{8}, {}}) {
    std::vector<std::pair<std::string, std::vector<std::shared_ptr<Node>>>> lines{
        {"alone", {queue(most)}},
        {"in front", {queue(most), dequant()}},
        {"between", {dequant(), queue(most), nodes::Cast(cast)}}};
    if (sima_test::on_dataflow()) { // behind the last Node GStreamer refuses the push
      lines.push_back({"behind", {dequant(), queue(most)}});
    }
    for (const auto& [name, with] : lines) {
      OutputOptions one;
      one.max_buffers = 1;
      RunOptions options;
      options.queue_depth = 1;
      std::vector<std::shared_ptr<Node>> without = with;
      std::erase_if(without, [](const auto& node) { return node->kind() == "Queue"; });
      Run plain = line(without, declared({1, 8, 8, 4}), one).build(options);
      Graph g = line(with, declared({1, 8, 8, 4}), one);
      if (name == "alone") {
        const std::string file = std::filesystem::temp_directory_path() / "nodes_test_queues.json";
        g.save(file);
        g = Graph::load(file);
        std::filesystem::remove(file);
      }
      Run run = g.build(options);
      const std::string at = "queues " + name + ", " + (most ? std::to_string(*most) : "default");
      // Between two Nodes GStreamer's Queue holds no more than the first one has buffers.
      const int ahead = most.value_or(sima_test::on_dataflow() || name != "between" ? 100 : 8);
      for (int f = 0; f < ahead; ++f) {
        Tensor item = int8({1, 8, 8, 4}, f);
        item.semantic.quant = QuantSpec{.scale = 0.5F + static_cast<float>(f)};
        require(run.push("in", stamped({item}, f)), at + ": push ahead");
      }
      for (int f = 0; f < ahead; ++f) {
        Sample s;
        require(run.pull("out", 20000, s) == PullStatus::Ok && s.frame_id == 100 + f, at);
        const std::string bytes = Kept::digest(tensors_from_sample(s, true));
        require(bytes == Kept::digest(plain.run({int8({1, 8, 8, 4}, f)}, 20000)),
                at + ": other bytes than without the Queue");
        require(name != "alone" || tensors_from_sample(s, true).at(0).semantic.quant->scale ==
                                       0.5F + static_cast<float>(f),
                at + ": an item's own quantization");
        if (f == 0 && name != "behind") {
          ref.equal(at, bytes);
        }
      }
      plain.close();
      run.close();
    }
  }
}

// OutputOptions::placement DSP behind a Node of the program's own: each Output that asks for it
// gets memory that the DSP reaches, with the bytes it gets without, also in a Graph::run and beside
// an Output that does not ask.
void placement(sima_test::Reference& ref) {
  OutputOptions dsp;
  dsp.placement = OutputPlacement::DSP;
  const auto placed = [&](const std::string& at, const TensorList& all, const std::string& bytes) {
    require(all.size() == 1U, at + ": one tensor");
    if (sima_test::on_dataflow()) { // of the slot that the tensor holds
      const auto* slot =
          static_cast<const simaai::dataflow::Message*>(all[0].storage->holder.get());
      require(slot && slot->block().kind == simaai::dataflow::MemoryKind::Ev74,
              at + ": not in memory that the DSP reaches");
    }
    require(Kept::digest(all) == bytes, at + ": other bytes than without the placement");
  };
  const auto item = [](int f) { return TensorList{int8({1, 8, 8, 4}, f)}; };
  const InputOptions in = declared({1, 8, 8, 4});
  Run plain = line({dequant()}, in).build();
  const auto bytes = [&](int f) { return Kept::digest(plain.run(item(f), 20000)); };

  for (const bool queued : {false, true}) {
    const std::string at = queued ? "placement behind a Queue" : "placement";
    std::vector<std::shared_ptr<Node>> nodes{dequant()};
    if (queued) {
      nodes.push_back(queue(2));
    }
    RunOptions options;
    options.output_memory = queued ? OutputMemory::ZeroCopy : OutputMemory::Auto;
    Run run = line(nodes, in, dsp).build(options);
    Kept kept;
    for (int f = 0; f < kFrames; ++f) {
      require(run.push("in", item(f)), at + ": push");
      Sample s;
      require(run.pull("out", 20000, s) == PullStatus::Ok, at + ": " + run.last_error());
      kept.add(tensors_from_sample(s, true));
      placed(at, kept.results.back().first, bytes(f));
    }
    kept.check(at);
    ref.equal(at, kept.results.back().second);
  }
  placed("placement in Graph::run", line({dequant()}, in, dsp).run(item(1)), bytes(1));

  GraphOptions options;
  options.processcvu_requested_run_target = g_target;
  Graph both(options);
  const auto input = nodes::Input("in", in);
  const auto node = dequant();
  both.connect(input, node).connect(node, nodes::Output("dsp", dsp));
  both.connect(node, nodes::Output("any"));
  Run run = both.build();
  require(run.push("in", item(2)), "placement of one Output: push");
  Sample s;
  require(run.pull("dsp", 20000, s) == PullStatus::Ok, run.last_error());
  placed("placement of one Output", tensors_from_sample(s, true), bytes(2));
  require(run.pull("any", 20000, s) == PullStatus::Ok, run.last_error());
  require(Kept::digest(tensors_from_sample(s, true)) == bytes(2), "the Output beside it");

  // No Node behind it, or a copy of the program's own: refused by the build or its first frame.
  RunOptions owned;
  owned.output_memory = OutputMemory::Owned;
  for (const auto& [nodes, with] :
       {std::pair{std::vector<std::shared_ptr<Node>>{}, RunOptions{}},
        std::pair{std::vector<std::shared_ptr<Node>>{dequant()}, owned}}) {
    std::string error;
    try {
      Run refused = line(nodes, in, dsp).build(item(0), with);
      Sample none;
      PullError why;
      if (!refused.push("in", item(0)) ||
          refused.pull("out", 20000, none, &why) != PullStatus::Ok) {
        error = refused.last_error() + why.message;
      }
    } catch (const std::exception& e) {
      error = e.what();
    }
    require_contains(error,
                     sima_test::on_dataflow() && !nodes.empty() ? "OutputOptions::placement"
                                                                : "DSP placement",
                     "a placement that is not given is refused");
  }
}

// How many items a Queue holds: what it states, or 200 of 10 MB together and at least one: the
// pushes taken with it and no pull, less those taken without it.
void queue_limits() {
  RunOptions options;
  options.queue_depth = 1;
  OutputOptions one;
  one.max_buffers = 1;
  const auto taken = [&](const Shape& shape, const std::vector<std::shared_ptr<Node>>& nodes) {
    Run run = line(nodes, declared(shape), one).build(options);
    const TensorList item{int8(shape, 0)};
    int count = 0;
    while (count < 1000 && run.try_push("in", item)) {
      ++count;
    }
    return count;
  };
  struct Case {
    std::optional<int> most;
    Shape shape;
    int holds;
  };
  const Shape small{1, 8, 8, 4};
  for (const auto& [most, shape, holds] :
       {Case{200, small, 200}, Case{1, small, 1}, Case{{}, small, 200},
        Case{{}, {1, 1024, 1024, 2}, 5}, Case{{}, {1, 2048, 2048, 3}, 1}}) {
    const int more = taken(shape, {queue(most)}) - taken(shape, {});
    require(more == holds,
            "a Queue holds " + std::to_string(more) + " items, not " + std::to_string(holds));
  }
}

// More frames than fit and no pull before the end, in front of a stage: the frames come in their
// order, what is missing was refused or counted, and after the last one the Run is closed.
void queue_overflow(sima_test::Reference& ref) {
  constexpr int kPushes = 80; // more than GStreamer's own queues take
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    const std::string at = "queue overflow " + std::to_string(static_cast<int>(policy)) + ": ";
    RunOptions options;
    options.queue_depth = 2;
    options.overflow_policy = policy;
    OutputOptions two;
    two.max_buffers = 2;
    Run run = line({queue(3), dequant()}, declared({1, 8, 8, 4}), two).build(options);
    MeasureScope scope = run.start_measurement();
    std::vector<std::int64_t> taken, pulled;
    for (int f = 0; f < kPushes; ++f) {
      if (run.try_push("in", stamped({int8({1, 8, 8, 4}, f)}, f))) {
        taken.push_back(100 + f);
      }
    }
    run.close_input();
    Sample s;
    while (run.pull("out", 20000, s) == PullStatus::Ok) {
      pulled.push_back(s.frame_id);
    }
    const std::uint64_t dropped = scope.stop().counters.inputs_dropped;
    require(run.pull("out", 20000, s) == PullStatus::Closed, at + "the end");
    require(std::adjacent_find(pulled.begin(), pulled.end(), std::greater_equal<>()) ==
                pulled.end(),
            at + "the order");
    require(pulled.size() >= 3U && pulled.size() < kPushes, at + "frames are missing");
    if (policy == OverflowPolicy::KeepLatest) {
      require(taken.size() == kPushes && pulled.back() == taken.back(), at + "the newest");
      ref.equal(at + "the newest", std::to_string(pulled.back()));
    } else {
      require(pulled == taken, at + "every accepted frame, no other");
    }
    require(policy == OverflowPolicy::Block || dropped == kPushes - pulled.size(),
            at + "counted " + std::to_string(dropped) + " of " +
                std::to_string(kPushes - pulled.size()));
  }
}

// A branch of a Combine that nothing names has the name of the Node it comes from.
void unnamed(sima_test::Reference& ref) {
  GraphOptions options;
  options.processcvu_requested_run_target = g_target;
  const auto in = nodes::Input("in", declared({1, 8, 8, 4}));
  const auto pair = [] {
    return nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
  };
  for (const bool through_queue : {false, true}) {
    Graph g(options);
    const auto both = pair();
    const auto floats = dequant();
    const auto raw = queue(8);
    g.connect(in, floats).connect(floats, both);
    if (through_queue) {
      g.connect(in, raw).connect(raw, both);
    } else {
      g.connect(in, both);
    }
    Run run = g.build();
    require(run.push("in", stamped({int8({1, 8, 8, 4}, 1)}, 1)), "unnamed: push");
    Sample s;
    require(run.pull("pair", 20000, s) == PullStatus::Ok, "unnamed: pull");
    for (const Sample& field : s.fields) {
      ref.equal(
          "unnamed." + std::to_string(through_queue) + "." + field.stream_label,
          sima_test::bytes_digest(tensors_from_sample(field, true).at(0).copy_dense_bytes_tight()));
    }
    run.close();
  }
  Graph twice(options);
  const auto both = pair();
  const std::shared_ptr<Node> nodes[] = {dequant(), dequant()};
  twice.connect(in, nodes[0]).connect(in, nodes[1]);
  twice.connect(nodes[0], both).connect(nodes[1], both);
  std::string error;
  try {
    (void)twice.build();
  } catch (const std::exception& refused) {
    error = refused.what();
  }
  require_contains(error, "duplicate Combine input endpoint 'dequant'", "two of one name");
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

  InputOptions narrow; // a declared width above its own maximum
  narrow.payload_type = PayloadType::Image;
  narrow.format = FormatTag::RGB;
  narrow.width = 100;
  narrow.max_width = 64;
  Tensor image = tensor<std::uint8_t>({48, 64, 3}, 0, [](std::uint32_t) { return 0; });
  image.semantic.image = ImageSpec{ImageSpec::PixelFormat::RGB, ""};
  const std::string wide_input = build_error(line({}, narrow), {image});
  require_contains(wide_input, "input width seed exceeds max_width (100 > 64)", "a narrow Input");
  ref.equal("mistake.width", wide_input);
}

void refused() {
  const TensorList seed{int8({1, 8, 8, 4}, 0)};
  const auto says = [](const std::string& error, const std::string& text) {
    require_contains(error, "is not carried by the Dataflow backend", error);
    require_contains(error, text, error);
    std::cout << "[refused] " << error << "\n";
  };
  says(build_error(line({dequant(), nodes::Custom("identity")}), seed),
       "it is a GStreamer fragment");
  InputOptions caps;
  caps.caps_override = "application/vnd.simaai.tensor";
  says(build_error(line({dequant()}, caps), seed), "option InputOptions::caps_override");

  // Of a Queue validate() says the same.
  const auto both = [&](Graph graph, const std::string& code, const std::string& text) {
    require_contains(sima_test::validated(graph, code, text).repro_note, text, text);
    says(build_error(std::move(graph), {}), text);
  };
  for (const OverflowPolicy policy : {OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    both(line({queue(1, policy), dequant()}), error_codes::kPipelineShape,
         "frames lost there are not counted");
  }
  const auto deep = queue(2'000'000'000);
  const std::string named = "QueueOptions::max_buffers = 2000000000";
  both(line({deep}), error_codes::kOptionOutOfRange, named);
  both(line({deep, dequant()}), error_codes::kOptionOutOfRange, named);
  both(line({dequant(), deep}), error_codes::kOptionOutOfRange, named);
  Graph matched;
  const auto in = nodes::Input("in", declared({1, 8, 8, 4}));
  const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
  matched.connect(in, pair).connect(in, deep).connect(deep, pair);
  both(std::move(matched), error_codes::kOptionOutOfRange, named);
  // A Graph of a file that gives no number.
  const std::string file = std::filesystem::temp_directory_path() / "nodes_test_refused.json";
  line({queue(8)}).save(file);
  std::stringstream text;
  text << std::ifstream(file).rdbuf();
  std::string broken = text.str();
  broken.replace(broken.find("max-size-buffers=8"), 18, "max-size-buffers=x");
  std::ofstream(file) << broken;
  both(Graph::load(file), error_codes::kPipelineShape,
       "QueueOptions::max_buffers in its text is no whole number");
  std::filesystem::remove(file);
  // Memory that does not suffice: 128 GiB.
  const std::string memory = build_error(line({queue(1 << 29)}), seed);
  require_contains(memory, "bytes in all", memory);
  require_contains(memory, "Queue (QueueOptions::max_buffers = 536870912)", memory);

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
    row("argmax", [&] { argmax(ref); });
    row("voxelize", [&] { voxelize(ref); });
    row("track_klt", [&] { track_klt(ref); });
    row("preproc", [&] { preproc(ref); });
    row("preproc data types", preproc_data_types);
    row("held", held);
    row("single_calls", [&] { single_calls(ref); });
    row("first_item", [&] { first_item(ref); });
    row("declared", [&] { declared_input(ref); });
    row("beside", [&] { beside(ref); });
    row("combined", [&] { combined(ref); });
    row("pushed_facts", [&] { pushed_facts(ref); });
    row("own_facts", [&] { own_facts(ref); });
    row("decode", [&] {
      decode(ref);
      decode_geometries(ref);
      decode_waiting();
      decode_refused();
      decode_threads();
    });
    row("queues", [&] { queues(ref); });
    row("queue_overflow", [&] { queue_overflow(ref); });
    row("placement", [&] { placement(ref); });
    row("unnamed", [&] { unnamed(ref); });
    row("mistake", [&] { mistake(ref); });
    if (sima_test::on_dataflow()) {
      row("queue_limits", queue_limits);
      row("refused", refused);
      row("every_node", every_node);
    }
    ref.finish();
  });
}
