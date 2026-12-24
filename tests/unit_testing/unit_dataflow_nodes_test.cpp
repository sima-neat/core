// Processing Nodes that a program puts into a Graph itself, without a Model: the same graph and the
// same frames on both backends, compared with GStreamer's record (support/backend_selection.h).
// The kernels run on the A65; --target=<GraphOptions::processcvu_requested_run_target> runs them
// elsewhere. Rows (--row=<name> runs one): dequant, casts, argmax, voxelize and track_klt (several
// inputs and outputs, kernel constants), preproc (its input's size from the build), held (more
// results kept than a stage has slots), single_calls (Graph::run's memory), declared (a shape and
// no seed), first_item (neither), beside (an Output of the Input's own), combined (what a Node
// gives and what is pushed, by frame_id), pushed_facts (Semantic::preprocess of a pushed tensor),
// own_facts (what else a pushed tensor says of itself), mistake (the same error on both backends),
// refused (what Dataflow does not carry says what to do), every_node (any Node builds or says why).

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
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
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
  run.close();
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
    row("mistake", [&] { mistake(ref); });
    if (sima_test::on_dataflow()) {
      row("refused", refused);
      row("every_node", every_node);
    }
    ref.finish();
  });
}
