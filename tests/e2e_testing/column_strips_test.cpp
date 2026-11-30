// ColumnStrips and ColumnUnstrips hardware suite: the public Graph/Node/Run API on the EV74,
// compared byte for byte with the independent oracles. Covers every implemented strip count,
// halos up to the EV74 bound, both strip types under several quantizations, every unstrips type
// pair, full-HD and 720p frames, batches, frame sequences on one Run, the round trip through both
// Nodes in one graph, and admission failures.
#include "../support/column_strips_reference.h"
#include "../support/image_kernel_test_utils.h"

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace cs = column_strips_test::reference;
namespace ik = image_kernel_test;

namespace {
using ik::Image;
using ik::make_image;
using S = neat::ColumnStripsOptions;
using U = neat::ColumnUnstripsOptions;

struct Geometry {
  std::size_t images, height, width;
};
Geometry geometry(const std::vector<std::int64_t>& shape) {
  const auto rank = shape.size();
  return {ik::image_count(shape), static_cast<std::size_t>(shape[rank - 3]),
          static_cast<std::size_t>(shape[rank - 2])};
}

cs::Quantization oracle_quantization(const neat::SimaKernelQuantization& q) {
  using R = neat::SimaQuantRounding;
  const auto rounding = q.rounding == R::TowardZero       ? cs::Rounding::TowardZero
                        : q.rounding == R::TowardPositive ? cs::Rounding::TowardPositive
                        : q.rounding == R::TowardNegative ? cs::Rounding::TowardNegative
                                                          : cs::Rounding::NearestEven;
  return {q.multiplier, q.zero_point, rounding};
}

std::vector<std::int64_t> strips_shape(const std::vector<std::int64_t>& image, const S& o) {
  auto shape = image;
  const auto rank = shape.size();
  shape[rank - 3] += 2 * o.halo;
  shape[rank - 2] = shape[rank - 2] / o.strips + 2 * o.halo;
  shape[rank - 1] = o.strips;
  return shape;
}

std::string describe(const std::vector<std::int64_t>& shape, const S& o) {
  return "n" + std::to_string(o.strips) + " r" + std::to_string(o.halo) +
         (o.output_dtype == neat::TensorDType::Int8 ? " INT8 " : " BF16 ") +
         std::to_string(shape[shape.size() - 3]) + "x" + std::to_string(shape[shape.size() - 2]);
}

void check_strips(const neat::TensorList& output, const Image& image, const S& o,
                  const std::string& what) {
  bt::require(output.size() == 1, what + ": one strip tensor");
  const auto g = geometry(image.shape);
  const auto shape = strips_shape(image.shape, o);
  const auto n = static_cast<std::size_t>(o.strips), r = static_cast<std::size_t>(o.halo);
  if (o.output_dtype == neat::TensorDType::Int8)
    bt::expect_bytes(bt::values<std::int8_t>(output[0], neat::TensorDType::Int8, shape, what),
                     cs::column_strips_int8(image.values, g.images, g.height, g.width, n, r,
                                            oracle_quantization(o.quantization)),
                     what + " strips");
  else
    bt::expect_bytes(bt::values<std::uint16_t>(output[0], neat::TensorDType::BFloat16, shape, what),
                     cs::column_strips_bf16(image.values, g.images, g.height, g.width, n, r),
                     what + " strips");
}

void strips(const Image& image, const S& o) {
  const auto what = describe(image.shape, o);
  const auto outputs = bt::execute(neat::nodes::ColumnStrips(o), {{image.tensor("image")}});
  bt::require(outputs.size() == 1, what + ": one output per push");
  check_strips(outputs.front(), image, o, what);
}

// The image ColumnUnstrips writes from INT8 codes or BF16 bits of shape [outer...,H,w,n].
template <class In>
void unstrips(const ik::Pixels<In>& input, const U& o, const std::string& what) {
  const auto rank = input.shape.size();
  const auto images = ik::image_count(input.shape);
  const auto h = static_cast<std::size_t>(input.shape[rank - 3]);
  const auto w = static_cast<std::size_t>(input.shape[rank - 2]);
  const auto n = static_cast<std::size_t>(input.shape[rank - 1]);
  auto shape = input.shape;
  shape[rank - 2] *= shape[rank - 1];
  shape[rank - 1] = 1;
  constexpr bool int8 = std::is_same_v<In, std::int8_t>;
  auto tensor = input.tensor("strips");
  if constexpr (!int8)
    tensor.dtype = neat::TensorDType::BFloat16;
  const auto outputs = bt::execute(neat::nodes::ColumnUnstrips(o), {{tensor}});
  bt::require(outputs.size() == 1 && outputs[0].size() == 1, what + ": one image per push");
  const auto expected = [&]<class Out>() {
    if constexpr (int8)
      return cs::column_unstrips_int8<Out>(input.values, images, h, w, n, o.scale, o.zero_point);
    else
      return cs::column_unstrips_bf16<Out>(input.values, images, h, w, n);
  };
  if (o.output_dtype == neat::TensorDType::UInt8)
    bt::expect_bytes(bt::values<std::uint8_t>(outputs[0][0], neat::TensorDType::UInt8, shape, what),
                     expected.template operator()<std::uint8_t>(), what + " image");
  else
    bt::expect_bytes(bt::values<float>(outputs[0][0], neat::TensorDType::Float32, shape, what),
                     expected.template operator()<float>(), what + " image");
}

// Random BF16 bits with magnitudes in [2^-7, 2^9): fractions, ties, negatives and values above 255,
// but no NaN payloads to compare.
ik::Pixels<std::uint16_t> bf16_strips(std::vector<std::int64_t> shape, std::uint32_t seed) {
  auto codes = ik::make_pixels<std::uint16_t>(std::move(shape), seed);
  for (auto& bits : codes.values) {
    const unsigned exponent = 120U + (bits >> 7U) % 16U; // biased: 2^-7 .. 2^8
    bits = static_cast<std::uint16_t>((bits & 0x8000U) | (exponent << 7U) | (bits & 0x7fU));
  }
  return codes;
}

void int8_strip_counts_and_halos() {
  const auto image = make_image({37, 192, 1}, 1);
  for (const int n : {16, 32, 48, 64})
    for (const int r : {0, 2, 8})
      strips(image,
             {.strips = n, .halo = r, .quantization = {.multiplier = 1.0f, .zero_point = -128}});
}
void int8_quantizations() {
  const auto image = make_image({24, 64, 1}, 2);
  using R = neat::SimaQuantRounding;
  for (const auto& q :
       std::vector<neat::SimaKernelQuantization>{{0.5f, 3, R::NearestEven},
                                                 {0.5f, 3, R::TowardZero},
                                                 {0.5f, 3, R::TowardPositive},
                                                 {0.5f, 3, R::TowardNegative},
                                                 {0.1f, -7, R::NearestEven},
                                                 {1.0004885f, -128, R::NearestEven}})
    strips(image, {.strips = 16, .halo = 3, .quantization = q});
}
void bf16_strips_and_halos() {
  const auto image = make_image({30, 128, 1}, 3);
  for (const int n : {16, 64})
    for (const int r : {0, 1, 5, 8})
      strips(image, {.strips = n, .halo = r, .output_dtype = neat::TensorDType::BFloat16});
}
void full_hd_and_720p() {
  strips(make_image({1080, 1920, 1}, 4),
         {.strips = 16, .halo = 3, .quantization = {.multiplier = 1.0f, .zero_point = -128}});
  strips(make_image({720, 1280, 1}, 5),
         {.strips = 16, .halo = 2, .output_dtype = neat::TensorDType::BFloat16});
  unstrips(ik::make_pixels<std::int8_t>({1080, 120, 16}, 6), {.scale = 1.0f, .zero_point = -128},
           "unstrips 1080p INT8 -> UINT8");
  unstrips(bf16_strips({720, 80, 16}, 7), {.output_dtype = neat::TensorDType::Float32},
           "unstrips 720p BF16 -> FP32");
}
void unstrips_type_pairs() {
  for (const int n : {16, 32, 48, 64}) {
    const auto label = " n" + std::to_string(n);
    const auto codes = ik::make_pixels<std::int8_t>({19, 5, n}, 8 + n);
    unstrips(codes, {.scale = 1.0f, .zero_point = -128}, "INT8 -> UINT8" + label);
    unstrips(codes, {.scale = 0.37f, .zero_point = 5}, "INT8 -> UINT8 scaled" + label);
    unstrips(codes, {.scale = 0.37f, .zero_point = 5, .output_dtype = neat::TensorDType::Float32},
             "INT8 -> FP32" + label);
    const auto bits = bf16_strips({19, 5, n}, 9 + n);
    unstrips(bits, {}, "BF16 -> UINT8" + label);
    unstrips(bits, {.output_dtype = neat::TensorDType::Float32}, "BF16 -> FP32" + label);
  }
}
void batch() {
  strips(make_image({2, 24, 64, 1}, 10), {.strips = 16, .halo = 1});
  strips(make_image({2, 3, 9, 32, 1}, 11),
         {.strips = 32, .halo = 2, .output_dtype = neat::TensorDType::BFloat16});
  unstrips(ik::make_pixels<std::int8_t>({2, 3, 7, 4, 16}, 12), {.scale = 2.0f},
           "unstrips batch 2x3");
}
void frame_sequence() {
  const S o{.strips = 16, .halo = 2, .quantization = {.multiplier = 1.0f, .zero_point = -128}};
  std::vector<Image> frames;
  std::vector<neat::TensorList> tensors;
  for (std::uint32_t f = 0; f < 3; ++f) {
    frames.push_back(make_image({90, 160, 1}, 20 + f));
    tensors.push_back({frames.back().tensor("image")});
  }
  const auto outputs = bt::execute(neat::nodes::ColumnStrips(o), tensors);
  bt::require(outputs.size() == frames.size(), "frame sequence: one output per push");
  for (std::size_t f = 0; f < frames.size(); ++f)
    check_strips(outputs[f], frames[f], o, "frame " + std::to_string(f));
}
// Without a halo, unstrips inverts strips exactly: zero point -128 maps 0..255 onto -128..127.
void round_trip() {
  neat::Graph pipeline;
  pipeline.add(neat::nodes::Input(bt::input_options()));
  pipeline.add(neat::nodes::ColumnStrips(
      {.strips = 16, .quantization = {.multiplier = 1.0f, .zero_point = -128}}));
  pipeline.add(neat::nodes::ColumnUnstrips({.scale = 1.0f, .zero_point = -128}));
  pipeline.add(neat::nodes::Output());
  const auto image = make_image({72, 256, 1}, 30);
  const auto outputs = bt::execute(pipeline, {{image.tensor("image")}});
  bt::require(outputs.size() == 1 && outputs[0].size() == 1, "round trip: one image");
  bt::expect_bytes(
      bt::values<std::uint8_t>(outputs[0][0], neat::TensorDType::UInt8, image.shape, "round trip"),
      image.values, "round trip image");
}
void admission_failures() {
  const auto image = make_image({16, 64, 1}, 40);
  bt::expect_rejected(neat::nodes::ColumnStrips({.strips = 8}), {image.tensor("image")},
                      "column_strips admission", "8 strips");
  bt::expect_rejected(neat::nodes::ColumnStrips({.halo = 9}), {image.tensor("image")},
                      "column_strips admission", "halo 9");
  bt::expect_rejected(neat::nodes::ColumnStrips({.strips = 48}), {image.tensor("image")},
                      "must be a multiple of strips", "64 columns in 48 strips");
  const auto gray = make_image({16, 64}, 41);
  bt::expect_rejected(neat::nodes::ColumnStrips(), {gray.tensor("image")},
                      "add a trailing channel axis", "[H,W] frame");
  bt::expect_rejected(neat::nodes::ColumnUnstrips(), {make_image({16, 4, 16}, 42).tensor("strips")},
                      "strips must be INT8 or BF16", "UINT8 strips");
  bt::expect_rejected(neat::nodes::ColumnUnstrips(),
                      {ik::make_pixels<std::int8_t>({16, 8, 8}, 43).tensor("strips")},
                      "column_unstrips admission", "8 strips back");
  bt::expect_invalid_options([] { neat::nodes::ColumnStrips({.strips = 0}); },
                             "ColumnStrips: strips", "zero strips");
  bt::expect_invalid_options(
      [] { neat::nodes::ColumnUnstrips({.output_dtype = neat::TensorDType::Int8}); },
      "ColumnUnstrips: output_dtype", "INT8 image");
}
} // namespace

int main(int argc, char** argv) {
  (void)argv;
  return bt::main_test(argc, [] {
    bt::Suite suite("column_strips",
                    {"int8_strip_counts_and_halos", "int8_quantizations", "bf16_strips_and_halos",
                     "full_hd_and_720p", "unstrips_type_pairs", "batch", "frame_sequence",
                     "round_trip", "admission_failures"});
    suite.run("int8_strip_counts_and_halos", int8_strip_counts_and_halos);
    suite.run("int8_quantizations", int8_quantizations);
    suite.run("bf16_strips_and_halos", bf16_strips_and_halos);
    suite.run("full_hd_and_720p", full_hd_and_720p);
    suite.run("unstrips_type_pairs", unstrips_type_pairs);
    suite.run("batch", batch);
    suite.run("frame_sequence", frame_sequence);
    suite.run("round_trip", round_trip);
    suite.run("admission_failures", admission_failures);
    suite.finish();
  });
}
