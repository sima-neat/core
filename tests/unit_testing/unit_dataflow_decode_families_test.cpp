// BoxDecode of SSD and SuperPoint heads that the test makes, on both backends: every byte of the
// wire and its tags, compared with GStreamer's record (support/backend_selection.h). No device: the
// decodes run on the A65, and the models are packages without a program for the MLA. Rows:
//   nodes   SimaBoxDecode as a step of its own, of FP32 heads, each frame's image of its own size
//   models  stages::Postprocess and stages::BoxDecode of a model whose heads are INT8 in the MLA's
//           channel blocks, given as stages::Infer gives them: views of one buffer
// Both sweep what the scores can be: few above the threshold, none, more than top_k, ties, exactly
// at the threshold, and (nodes) not finite.

#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "neat/nodes.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/FeatureTypes.h"
#include "pipeline/Graph.h"
#include "pipeline/StageRun.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using sima_test::Reference;
using Shape = std::vector<std::int64_t>;
using nlohmann::json;

constexpr int kCases = 36;
constexpr int kTopK = 40;

struct Family {
  std::string name;
  int width = 0, height = 0, channels = 0; ///< of the model's image
  std::vector<Shape> heads;
  std::vector<bool> scores; ///< which heads hold scores
  int classes = 0;          ///< of one anchor or cell
  bool softmax = false;     ///< else a sigmoid of each class
  BoxDecodeOptions decode{BoxDecodeType::Ssd};
  bool none = false; ///< the last class says "nothing here", which the others are weighed against
};

// An SSD of 91 classes: SSD-MobileNet v1 and v2, or TorchVision's SSDlite (`lite`).
Family ssd(bool lite) {
  const int side = lite ? 320 : 300;
  Family family{lite ? "ssdlite320" : "ssd300", side, side, 3, {}, {}, 91, lite};
  for (const bool scores : {false, true}) {
    for (const std::int64_t grid : {lite ? 20 : 19, 10, 5, 3, 2, 1}) {
      const std::int64_t anchors = grid == 19 ? 3 : 6;
      family.heads.push_back({grid, grid, anchors * (scores ? 91 : 4)});
      family.scores.push_back(scores);
    }
  }
  family.decode.nms_iou_threshold = 0.45;
  return family;
}

// SuperPoint, profile A65V1: 64 pixels and "none" per cell, and a descriptor of 256 values.
Family superpoint(const char* name, TensorDType descriptors, SuperPointOutputFormat wire) {
  Family family{name,
                160,
                120,
                1,
                {{15, 20, 65}, {15, 20, 256}},
                {true, false},
                65,
                true,
                BoxDecodeOptions{BoxDecodeType::SuperPoint},
                true};
  family.decode.superpoint.profile = SuperPointProfile::A65V1;
  family.decode.superpoint.descriptor_output_dtype = descriptors;
  family.decode.superpoint.output_format = wire;
  return family;
}

std::vector<Family> families() {
  using Wire = SuperPointOutputFormat;
  std::vector<Family> all{
      ssd(false),
      ssd(true),
      superpoint("superpoint fp32", TensorDType::Float32, Wire::FeaturePointsV1),
      superpoint("superpoint bf16", TensorDType::BFloat16, Wire::FeaturePointsV1),
      superpoint("superpoint int8", TensorDType::Int8, Wire::FeaturePointsV1),
      superpoint("superpoint legacy", TensorDType::Int8, Wire::LegacyA65InterleavedV0)};
  for (Family& family : all) {
    family.decode.detection_threshold = 0.5;
    family.decode.top_k = kTopK;
  }
  return all;
}

// The head values of case `c`. A score of 0 is 0.5 after a sigmoid, and against a "nothing here" of
// 0; two equal ones far above the rest are 0.5 each after a softmax: the threshold.
struct Values {
  enum Kind { Few, None, Many, Ties, AtThreshold, NotFinite, kKinds };

  explicit Values(int c)
      : random(static_cast<std::uint32_t>(c) + 1U), kind(static_cast<Kind>(c % kKinds)) {}
  std::mt19937 random;
  Kind kind;

  bool one_in(std::uint32_t n) {
    return random() % n == 0U;
  }
  float any(float spread) {
    return (static_cast<float>(random() % 20001U) / 10000.0F - 1.0F) * spread;
  }
  void scores(float* at, std::size_t n, bool softmax) {
    const std::size_t a = random() % n;
    for (std::size_t i = 0; i < n; ++i) {
      at[i] = kind == Ties ? -8.0F : any(2.0F) - 10.0F;
    }
    if (kind == Many || ((kind == Few || kind == NotFinite) && one_in(150))) {
      at[a] = 2.0F + any(3.0F);
    } else if (kind == Ties && one_in(3)) {
      at[a] = one_in(2) ? 3.0F : 1.0F;
    } else if (kind == AtThreshold && one_in(10)) {
      std::fill(at, at + n, softmax ? -200.0F : -10.0F);
      at[a] = at[(a + 1U) % n] = 0.0F;
    }
    if (kind == NotFinite && one_in(30)) {
      using Limits = std::numeric_limits<float>;
      at[a] =
          std::array{Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity()}[random() % 3];
    }
  }
};

// What the image preproc says of a picture of the case's own size stretched onto the model's.
PreprocessRuntimeMeta stretched(const Family& family, int c) {
  PreprocessRuntimeMeta m;
  m.original_width = 640 + 32 * (c % 7);
  m.original_height = 360 + 24 * (c % 5);
  m.resized_width = m.scaled_width = family.width;
  m.resized_height = m.scaled_height = family.height;
  m.resize_mode = "stretch";
  m.affine_m00 = m.affine_scale_x = static_cast<double>(m.original_width) / family.width;
  m.affine_m11 = m.affine_scale_y = static_cast<double>(m.original_height) / family.height;
  return m;
}

TensorList float_heads(const Family& family, int c) {
  Values make(c);
  TensorList all;
  for (std::size_t h = 0; h < family.heads.size(); ++h) {
    const Shape& shape = family.heads[h];
    std::vector<float> values(static_cast<std::size_t>(shape[0] * shape[1] * shape[2]));
    const auto classes = static_cast<std::size_t>(family.classes);
    for (std::size_t i = 0; family.scores[h] && i < values.size(); i += classes) {
      make.scores(&values[i], classes, family.softmax);
      if (family.none) {
        values[i + classes - 1U] = 0.0F;
      }
    }
    for (std::size_t i = 0; !family.scores[h] && i < values.size(); ++i) {
      values[i] = make.any(make.one_in(50) ? 40.0F : 3.0F);
    }
    all.push_back(Tensor::from_vector(values, shape, TensorMemory::CPU));
    all.back().layout = TensorLayout::HWC;
    all.back().semantic.preprocess = stretched(family, c);
  }
  return all;
}

// The wire, its tags and what the frame says of itself. Returns how many results it holds.
std::uint32_t compare(const std::string& at, const Tensor& t, Reference& ref) {
  const std::vector<std::uint8_t> wire = t.copy_dense_bytes_tight();
  ref.equal(at + ".tensor",
            sima_test::text(t.dtype) + sima_test::text(t.shape) +
                (t.semantic.detection ? " detection " + t.semantic.detection->format : "") +
                (t.semantic.feature ? " feature " + t.semantic.feature->format : ""));
  ref.equal(at + ".facts", sima_test::facts(t));
  ref.equal(at + ".wire", sima_test::bytes_digest(wire));
  if (t.semantic.feature) {
    return static_cast<std::uint32_t>(decode_superpoint_tensor(t).scores.shape.at(0));
  }
  std::uint32_t n = 0;
  std::memcpy(&n, wire.data(), sizeof n);
  return n;
}

// None, some and more than fit: the sweep reached what it is for.
void require_reached(const Family& family, const std::vector<std::uint32_t>& counts) {
  require(std::ranges::count(counts, 0U) > 0 && std::ranges::count(counts, kTopK) > 0 &&
              std::ranges::any_of(counts, [](std::uint32_t n) { return n > 0U && n < kTopK; }),
          family.name + ": the sweep gave " + sima_test::text(counts));
}

void nodes_row(Reference& ref) {
  for (const Family& family : families()) {
    const auto build = [&family] {
      Graph g;
      g.add(nodes::Input("in"));
      g.add(nodes::SimaBoxDecode(family.decode, "", 0, 0, family.width, family.height));
      g.add(nodes::Output("out"));
      return g.build();
    };
    Run run = build();
    std::vector<std::uint32_t> counts;
    for (int c = 0; c < kCases; ++c) {
      const std::string at = family.name + "." + std::to_string(c);
      Sample s = sample_from_tensors(float_heads(family, c));
      s.frame_id = 100 + c;
      require(run.push("in", s), at + ": push");
      PullError error;
      const bool decoded = run.pull("out", 20000, s, &error) == PullStatus::Ok;
      ref.equal(at + ".decoded", decoded);
      if (!decoded) { // the kernel refuses values that are not finite, and the Run ends
        require(c % Values::kKinds == Values::NotFinite, at + ": " + error.message);
        run = build();
        continue;
      }
      require(s.frame_id == 100 + c, at + ": another frame's boxes");
      ref.equal(at + ".tag", s.payload_tag);
      tag_feature_format_in_sample(s); // as a strict pull does
      counts.push_back(compare(at, tensors_from_sample(s, true).at(0), ref));
    }
    run.close();
    require_reached(family, counts);
  }
}

std::int64_t in_blocks(const Shape& head) { // INT8 in blocks of 16 channels
  return head[0] * head[1] * ((head[2] + 15) / 16 * 16);
}

// The package that the compiler makes of such a model, with nothing for the MLA to run.
sima_test::ModelArchiveFixture package(const Family& family) {
  json plugins = json::array();
  const auto tensor = [](const std::string& name, std::int64_t bytes) {
    return json{{"name", name}, {"type", "buffer"}, {"size", bytes}};
  };
  const auto add = [&plugins](const std::string& name, const char* kernel, json params, json in,
                              json out) {
    json config{{"desired_batch_size", 1}, {"actual_batch_size", 1}};
    if (*kernel) {
      config["kernel"] = kernel;
      config["params"] = std::move(params);
    } else {
      config["number_of_quads_to_user"] = 4;
    }
    plugins.push_back({{"name", name},
                       {"sequence", plugins.size() + 1U},
                       {"processor", *kernel ? "EV74" : "MLA"},
                       {"type", "sgpProcess"},
                       {"config_params", std::move(config)},
                       {"input_nodes", std::move(in)},
                       {"output_nodes", std::move(out)},
                       {"resources", {{"executable", *kernel ? "none" : "model.elf"}}}});
  };
  const Shape image{1, family.height, family.width, family.channels};
  const std::int64_t bytes = image[1] * image[2] * image[3];
  const json input = tensor("input", bytes * 4);
  add("quantize_0", "quantization_transform",
      {{"channel_params", {{127.0, 0}}},
       {"num_bits", 8},
       {"rounding", "TONEAREST"},
       {"output_data_type", "int8"},
       {"input_shapes", {image}},
       {"output_shapes", {image}}},
      {input}, {tensor("quantize_0", bytes)});
  add("tessellate_0", "tessellation_transform",
      {{"slice_shape", Shape(image.begin() + 1, image.end())},
       {"align_c16", false},
       {"cblock", false},
       {"frame_type", "int8"},
       {"input_shapes", {image}},
       {"output_shapes", {{1, bytes}}}},
      {tensor("quantize_0", bytes)}, {tensor("tessellate_0", bytes)});
  std::int64_t all = 0;
  json blocks = json::array(), tiled = json::array(), dense = json::array();
  for (const Shape& head : family.heads) {
    tiled.push_back(
        tensor("MLA_0_ofm_unpack_transform_" + std::to_string(tiled.size()), in_blocks(head)));
    blocks.push_back(Shape{1, in_blocks(head)});
    all += in_blocks(head);
  }
  add("MLA_0", "", {}, {tensor("tessellate_0", bytes)}, {tensor("MLA_0", all)});
  add("MLA_0_ofm_unpack_transform", "unpack_transform",
      {{"tensor_types", std::vector<std::string>(family.heads.size(), "int8")},
       {"tensor_shapes", blocks},
       {"input_shapes", {{1, all}}},
       {"output_shapes", blocks}},
      {tensor("MLA_0", all)}, tiled);
  for (std::size_t h = 0; h < family.heads.size(); ++h) {
    const Shape& head = family.heads[h];
    const Shape batch{1, head[0], head[1], head[2]};
    const std::int64_t count = head[0] * head[1] * head[2];
    const std::string at = std::to_string(h);
    add("detessellate_" + at, "detessellation_transform",
        {{"slice_shape", Shape{1, head[1], head[2]}},
         {"align_c16", true},
         {"cblock", true},
         {"frame_type", "int8"},
         {"frame_shape", batch},
         {"input_shapes", {blocks[h]}},
         {"output_shapes", {batch}}},
        {tiled[h]}, {tensor("detessellate_" + at, count)});
    dense.push_back(tensor("dequantize_" + at, count * 4));
    add("dequantize_" + at, "dequantization_transform",
        {{"channel_params", json::array({family.scores[h] ? json{8.0, 60} : json{32.0, -3}})},
         {"input_data_type", "int8"},
         {"input_shapes", {batch}},
         {"output_shapes", {batch}}},
        {tensor("detessellate_" + at, count)}, {dense.back()});
  }
  json published = dense;
  for (std::size_t h = 0; h < published.size(); ++h) {
    published[h]["name"] = "pass_through_out_" + std::to_string(h);
  }
  add("PassThrough", "pass_through", json::object(), dense, published);
  const std::string mpk =
      json{{"name", family.name},          {"model_path", ""},       {"sequence", 1},
           {"model_sdk_version", "2.1.0"}, {"input_nodes", {input}}, {"plugins", plugins}}
          .dump();
  auto fixture = sima_test::make_model_archive_fixture(family.name,
                                                       {{"etc/" + family.name + "_mpk.json", mpk}});
  sima_test::write_mpk_topology_elfs(fixture.root_dir, mpk);
  const std::string archive = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                              " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) +
                              " .";
  require(std::system(archive.c_str()) == 0, family.name + ": the package was not written");
  return fixture;
}

// The heads of case `c` as the MLA leaves them, the padding of the channel blocks as loud as the
// rest: views of its one output buffer.
TensorList mla_heads(const Family& family, int c) {
  Values make(c);
  const auto kind = make.kind;
  std::vector<std::int8_t> bytes;
  for (std::size_t h = 0; h < family.heads.size(); ++h) {
    const std::int64_t row = in_blocks(family.heads[h]) / family.heads[h][0];
    for (std::int64_t i = 0; i < in_blocks(family.heads[h]); ++i) {
      const auto any = static_cast<int>(make.random() % 256U) - 128;
      const bool high = kind != Values::None && make.one_in(kind == Values::Many ? 50 : 8000);
      const bool none = family.none && i % row >= row / 80 * 64; // its channel's block, the last
      const int score = none                          ? 60
                        : !high                       ? any / 4 - 90
                        : kind == Values::AtThreshold ? 60 // 0: this scale's zero point
                        : kind == Values::Ties        ? 80
                                                      : 60 + (any + 128) / 4;
      bytes.push_back(static_cast<std::int8_t>(family.scores[h] ? score : any));
    }
  }
  const auto count = static_cast<std::int64_t>(bytes.size());
  const Tensor whole = Tensor::from_vector(bytes, {1, count}, TensorMemory::CPU);
  TensorList all;
  std::int64_t at = 0;
  for (std::size_t h = 0; h < family.heads.size(); ++h) {
    Tensor head = whole;
    head.shape = {1, in_blocks(family.heads[h])};
    head.strides_bytes = {head.shape[1], 1};
    head.byte_offset = at;
    at += head.shape[1];
    head.semantic.preprocess = stretched(family, c);
    head.route.logical_index = head.route.route_slot = static_cast<int>(h);
    head.route.name = head.route.segment_name = "MLA_0_ofm_unpack_transform_" + std::to_string(h);
    all.push_back(std::move(head));
  }
  return all;
}

void models_row(Reference& ref) {
  for (const Family& family : families()) {
    Model::Options options;
    options.preprocess.kind = InputKind::Image;
    options.preprocess.enable = AutoFlag::On;
    options.preprocess.input_max_width = 1280;
    options.preprocess.input_max_height = 720;
    options.preprocess.resize.enable = AutoFlag::On;
    options.preprocess.resize.mode = ResizeMode::Stretch;
    options.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
    options.decode_type = family.decode.decode_type;
    options.superpoint = family.decode.superpoint;
    if (family.channels == 1) {
      options.preprocess.color_convert.output_format = PreprocessColorFormat::GRAY8;
    } else {
      options.num_classes = family.classes;
    }
    options.score_threshold = static_cast<float>(family.decode.detection_threshold);
    options.nms_iou_threshold = static_cast<float>(family.decode.nms_iou_threshold);
    options.top_k = kTopK;
    const Model model(package(family).tar_path, options);
    stages::BoxDecodeOptions decode(family.decode.decode_type);
    static_cast<BoxDecodeOptions&>(decode) = family.decode;
    std::vector<std::uint32_t> counts;
    for (int c = 0; c < kCases; ++c) {
      const std::string at = family.name + " model." + std::to_string(c);
      const TensorList heads = mla_heads(family, c);
      const Tensor wire = stages::Postprocess(heads, model).at(0);
      counts.push_back(compare(at, wire, ref));
      if (sima_test::on_dataflow()) { // GStreamer takes a stage's own heads only
        const Sample own = stages::BoxDecode(sample_from_tensors(heads), model, decode);
        require(tensors_from_sample(own, true).at(0).copy_dense_bytes_tight() ==
                    wire.copy_dense_bytes_tight(),
                at + ": stages::BoxDecode gave another wire than stages::Postprocess");
      }
    }
    require_reached(family, counts);
    TensorList dense = mla_heads(family, 0); // the heads' values without the blocks' padding
    for (std::size_t h = 0; h < dense.size(); ++h) {
      const Shape& shape = family.heads[h];
      const auto count = static_cast<std::size_t>(shape[0] * shape[1] * shape[2]);
      Tensor head = Tensor::from_vector(std::vector<std::int8_t>(count), shape, TensorMemory::CPU);
      head.semantic = dense[h].semantic;
      head.route = dense[h].route;
      dense[h] = std::move(head);
    }
    bool refused = false;
    try {
      (void)stages::Postprocess(dense, model);
    } catch (const std::exception&) {
      refused = true;
    }
    require(refused, family.name + " model: heads in another layout gave a result");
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
  return sima_test::run_test("unit_dataflow_decode_families_test", [&] {
    Reference ref = Reference::from_args(argc, argv);
    const std::string only = sima_test::arg_value(argc, argv, "row");
    for (const auto& [name, row] :
         {std::pair{"nodes", &nodes_row}, std::pair{"models", &models_row}}) {
      if (only.empty() || only == name) {
        row(ref);
        std::cout << "[row] " << name << " ok\n";
      }
    }
    ref.finish();
  });
}
