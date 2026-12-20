// Contract checks for single-component Model Browser packages. Each CTest runs one entry of the
// table below on a real DevKit: the declared outputs, finite values, sync and async agreement,
// output lifetime across runs, a known answer on the reference input, and on the second input
// where the row defines one.
// CI prepares the packages into SIMA_MODEL_BROWSER_DIR (tools/ci/partition_devkit_e2e.py).
#include "asset_utils.h"
#include "cli_utils.h"
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ResizeArgMax.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/DetectionTypes.h"
#include "test_utils.h"

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using simaai::neat::AutoFlag;
using simaai::neat::Model;
using simaai::neat::Tensor;
using simaai::neat::TensorList;

namespace {

int failures = 0;

void check(bool ok, const std::string& name, const std::string& detail = {}) {
  if (!ok)
    ++failures;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << name;
  if (!detail.empty())
    std::cout << ": " << detail;
  std::cout << "\n";
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::ostringstream out;
  out << "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    out << (i ? "," : "") << shape[i];
  out << "]";
  return out.str();
}

const char* dtype_name(simaai::neat::TensorDType dtype) {
  switch (dtype) {
  case simaai::neat::TensorDType::Float32:
    return "Float32";
  case simaai::neat::TensorDType::BFloat16:
    return "BFloat16";
  case simaai::neat::TensorDType::UInt8:
    return "UInt8";
  case simaai::neat::TensorDType::Int8:
    return "Int8";
  default:
    return "other";
  }
}

// Exactly the tensor's elements. map() may also expose trailing bytes of the backing buffer,
// which for a multi-output model hold other data.
std::vector<std::uint8_t> bytes_of(const Tensor& tensor) {
  return tensor.copy_dense_bytes_tight();
}

float bf16_to_fp32(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Float outputs as doubles; empty for integer dtypes, which are always finite.
std::vector<double> float_values(const Tensor& tensor) {
  const std::vector<std::uint8_t> raw = bytes_of(tensor);
  std::vector<double> out;
  if (tensor.dtype == simaai::neat::TensorDType::Float32) {
    out.resize(raw.size() / sizeof(float));
    for (std::size_t i = 0; i < out.size(); ++i) {
      float v = 0.0f;
      std::memcpy(&v, raw.data() + i * sizeof(float), sizeof(float));
      out[i] = v;
    }
  } else if (tensor.dtype == simaai::neat::TensorDType::BFloat16) {
    out.resize(raw.size() / sizeof(std::uint16_t));
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t v = 0;
      std::memcpy(&v, raw.data() + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
      out[i] = bf16_to_fp32(v);
    }
  }
  return out;
}

std::vector<std::vector<std::uint8_t>> all_bytes(const TensorList& outputs) {
  std::vector<std::vector<std::uint8_t>> out;
  out.reserve(outputs.size());
  for (const Tensor& t : outputs)
    out.push_back(bytes_of(t));
  return out;
}

// One declared output: its exact shape and the dtypes it may arrive in.
struct OutputSpec {
  std::vector<std::int64_t> shape;
  std::vector<simaai::neat::TensorDType> dtypes;
};

struct Contract {
  // Every output of the package. Order-independent: the package decides the output order, so
  // each output must match a distinct entry on shape and dtype.
  std::vector<OutputSpec> outputs;
  std::function<void(Model::Options&)> configure;
  // Installed test images relative to the shared asset root; the first is the reference input.
  std::vector<std::string> images;
  // Application-level answer on images[0], checked on the first sync run.
  std::function<void(const TensorList&, const std::string&)> known_answer;
  // Answer on images[1], checked on the second run; empty when the row checks no answer there.
  std::function<void(const TensorList&, const std::string&)> second_answer;
  // BoxDecode settings for a raw-head package, added to `configure`; empty when the row decodes
  // nothing. With them the package decodes a person on images[0], and a class count one above or
  // below the class heads is refused.
  std::function<void(Model::Options&)> decoder;
};

bool matches(const Tensor& t, const OutputSpec& spec) {
  return t.shape == spec.shape &&
         std::find(spec.dtypes.begin(), spec.dtypes.end(), t.dtype) != spec.dtypes.end();
}

// Called on every result path (sync, async, second input): each output must match a distinct
// declared shape and dtype, hold data, and be finite when it is a float.
void check_outputs(const TensorList& outputs, const Contract& contract, const std::string& run) {
  check(outputs.size() == contract.outputs.size(), run + " output count",
        std::to_string(outputs.size()) + " outputs, expected " +
            std::to_string(contract.outputs.size()));
  std::vector<bool> used(contract.outputs.size(), false);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const Tensor& t = outputs[i];
    const std::string label = run + " output " + std::to_string(i);
    const std::string desc = shape_text(t.shape) + " " + dtype_name(t.dtype);
    std::cout << "[OUTPUT] " << label << " " << desc << "\n";
    bool found = false;
    for (std::size_t k = 0; k < contract.outputs.size() && !found; ++k) {
      if (!used[k] && matches(t, contract.outputs[k])) {
        used[k] = true;
        found = true;
      }
    }
    check(found, label + " shape and dtype are declared", desc);
    const std::vector<std::uint8_t> raw = bytes_of(t);
    check(!raw.empty(), label + " has data");
    const bool is_float = t.dtype == simaai::neat::TensorDType::Float32 ||
                          t.dtype == simaai::neat::TensorDType::BFloat16;
    const std::vector<double> values = float_values(t);
    const bool finite =
        std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
    if (is_float)
      check(!values.empty() && finite, label + " is finite");
  }
}

int top1(const Tensor& logits) {
  const std::vector<double> values = float_values(logits);
  if (values.empty())
    return -1;
  return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

void check_top1(const TensorList& outputs, const std::string& image, int expected) {
  const int got = outputs.empty() ? -1 : top1(outputs.front());
  check(got == expected, "top-1 class on " + image,
        std::to_string(got) + ", expected " + std::to_string(expected));
}

// The one output whose last three dimensions are {h, w, c}; null if none or several match.
const Tensor* output_with_hwc(const TensorList& outputs, std::int64_t h, std::int64_t w,
                              std::int64_t c) {
  const Tensor* found = nullptr;
  for (const Tensor& t : outputs) {
    const std::vector<std::int64_t>& s = t.shape;
    if (s.size() < 3 || s[s.size() - 3] != h || s[s.size() - 2] != w || s.back() != c)
      continue;
    if (found)
      return nullptr;
    found = &t;
  }
  return found;
}

// On one YOLOX head (NHWC logits) every cell tied for the strongest objectness must score
// `expected` above every other class; 80x80 is skipped: its 80x80x80 class tensor hides the layout.
void check_strongest_cell_class(const TensorList& outputs, const std::string& image,
                                std::int64_t grid, std::size_t expected) {
  const auto side = static_cast<std::size_t>(grid);
  const std::size_t cells = side * side;
  constexpr std::size_t classes = 80;
  const std::string head = std::to_string(grid) + "x" + std::to_string(grid);
  const std::string name = "strongest " + head + " objectness cell on " + image + " is class " +
                           std::to_string(expected);
  const Tensor* objectness = output_with_hwc(outputs, grid, grid, 1);
  const Tensor* class_logits = output_with_hwc(outputs, grid, grid, classes);
  if (!objectness || !class_logits) {
    check(false, name, "no single objectness and class output on the " + head + " head");
    return;
  }
  const std::vector<double> obj = float_values(*objectness);
  const std::vector<double> cls = float_values(*class_logits);
  if (obj.size() != cells || cls.size() != cells * classes) {
    check(false, name, "objectness or class output is not float");
    return;
  }
  const double best = *std::max_element(obj.begin(), obj.end());
  std::ostringstream detail;
  std::size_t strongest = 0;
  bool all_expected = true;
  for (std::size_t cell = 0; cell < cells; ++cell) {
    if (obj[cell] != best)
      continue;
    const auto row = cls.begin() + static_cast<std::ptrdiff_t>(cell * classes);
    const double score = row[static_cast<std::ptrdiff_t>(expected)];
    // Strictly greater: with an empty class signal every class would tie.
    double other = -std::numeric_limits<double>::infinity();
    for (std::size_t c = 0; c < classes; ++c)
      if (c != expected)
        other = std::max(other, row[static_cast<std::ptrdiff_t>(c)]);
    ++strongest;
    all_expected = all_expected && score > other;
    detail << "cell (" << cell / side << "," << cell % side << ") objectness " << best << " class "
           << expected << " " << score << " best other " << other << "; ";
  }
  check(strongest > 0 && all_expected, name, detail.str());
}

// One region of a class map, as fractions of the source image (a stretch resize keeps them), and
// the share of its pixels that must carry `class_index`.
struct ClassRegion {
  const char* name;
  double x0, x1, y0, y1;
  int class_index;
  double min_fraction;
};

// A class map is one UInt8 output of shape [1, H, W] with one class index per pixel.
void check_class_regions(const TensorList& outputs, const std::string& image,
                         const std::vector<ClassRegion>& regions) {
  const Tensor* map = outputs.size() == 1 ? &outputs.front() : nullptr;
  if (!map || map->dtype != simaai::neat::TensorDType::UInt8 || map->shape.size() != 3) {
    check(false, "class map on " + image, "no single [1,H,W] UInt8 output");
    return;
  }
  const auto h = static_cast<std::size_t>(map->shape[1]);
  const auto w = static_cast<std::size_t>(map->shape[2]);
  const std::vector<std::uint8_t> raw = bytes_of(*map);
  if (raw.size() != h * w) {
    check(false, "class map on " + image,
          std::to_string(raw.size()) + " bytes for " + shape_text(map->shape));
    return;
  }
  for (const ClassRegion& r : regions) {
    const auto x0 = static_cast<std::size_t>(r.x0 * static_cast<double>(w));
    const auto x1 = static_cast<std::size_t>(r.x1 * static_cast<double>(w));
    const auto y0 = static_cast<std::size_t>(r.y0 * static_cast<double>(h));
    const auto y1 = static_cast<std::size_t>(r.y1 * static_cast<double>(h));
    std::size_t hits = 0;
    for (std::size_t y = y0; y < y1; ++y)
      for (std::size_t x = x0; x < x1; ++x)
        hits += raw[y * w + x] == r.class_index ? 1 : 0;
    const std::size_t total = (x1 - x0) * (y1 - y0);
    const double fraction = total ? static_cast<double>(hits) / static_cast<double>(total) : 0.0;
    std::ostringstream detail;
    detail << "class " << r.class_index << " on " << fraction << " of the region, minimum "
           << r.min_fraction;
    check(total > 0 && fraction >= r.min_fraction, std::string(r.name) + " on " + image,
          detail.str());
  }
}

// Mean cosine similarity over pairs of rows of a [rows, dim] embedding, one row from `a` and one
// from `b`; a row is never paired with itself.
double mean_cosine(const std::vector<double>& rows, std::size_t dim,
                   const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
  const auto norm = [&](std::size_t r) {
    double sum = 0.0;
    for (std::size_t k = 0; k < dim; ++k)
      sum += rows[r * dim + k] * rows[r * dim + k];
    return std::sqrt(sum);
  };
  double total = 0.0;
  std::size_t pairs = 0;
  for (std::size_t i : a) {
    for (std::size_t j : b) {
      if (i == j)
        continue;
      double dot = 0.0;
      for (std::size_t k = 0; k < dim; ++k)
        dot += rows[i * dim + k] * rows[j * dim + k];
      total += dot / (norm(i) * norm(j));
      ++pairs;
    }
  }
  return pairs ? total / static_cast<double>(pairs) : 0.0;
}

// DINOv3 patch embeddings [1,196,384], row i = grid cell (i / 14, i % 14). On labrador.jpg the
// dog patches and the grass patches must each be closer to their own group than to the other.
void check_dog_patches_group(const TensorList& outputs, const std::string& image) {
  constexpr std::size_t grid = 14;
  constexpr std::size_t dim = 384;
  const std::string name = "dog and grass patches group apart on " + image;
  const Tensor* patches = nullptr;
  for (const Tensor& t : outputs)
    if (t.shape == std::vector<std::int64_t>{1, grid * grid, dim})
      patches = &t;
  const std::vector<double> rows = patches ? float_values(*patches) : std::vector<double>{};
  if (rows.size() != grid * grid * dim) {
    check(false, name, "no float [1,196,384] output");
    return;
  }
  // Two patch blocks on the dog's back and body, and grass at the bottom and at the right edge.
  // A mirrored or transposed grid, a flipped image and people.jpg all fail the dog margin.
  const std::vector<std::size_t> dog = {2 * grid + 8, 2 * grid + 9, 3 * grid + 8, 3 * grid + 9,
                                        6 * grid + 6, 6 * grid + 7, 7 * grid + 6, 7 * grid + 7};
  const std::vector<std::size_t> grass = {13 * grid + 8, 13 * grid + 9, 13 * grid + 10,
                                          8 * grid + 13, 9 * grid + 13};
  const double dog_dog = mean_cosine(rows, dim, dog, dog);
  const double grass_grass = mean_cosine(rows, dim, grass, grass);
  const double dog_grass = mean_cosine(rows, dim, dog, grass);
  std::ostringstream detail;
  detail << "mean cosine dog-dog " << dog_dog << ", grass-grass " << grass_grass << ", dog-grass "
         << dog_grass;
  // Measured 0.48 and 0.51; the dog margin is at most 0.29 for each of the failing cases above.
  check(dog_dog - dog_grass >= 0.38 && grass_grass - dog_grass >= 0.38, name, detail.str());
}

// YOLO26n-seg boxes are in source pixels; each 160x160 mask covers the 640x640 letterboxed
// canvas, cropped to its box. Every person's mask covers part of its box, but not its corners.
void check_person_masks(const TensorList& outputs, const std::string& image, int width,
                        int height) {
  constexpr std::size_t cells = 160;
  const std::string name = "person masks cover their boxes on " + image;
  if (outputs.size() != 1) {
    check(false, name, "no single BBOX_SEGMENTATION output");
    return;
  }
  const auto seg = simaai::neat::decode_segmentation_tensor(outputs.front(), width, height);
  const std::vector<double> boxes = float_values(seg.boxes);
  const std::vector<std::uint8_t> masks = bytes_of(seg.masks);
  const std::size_t count = boxes.size() / 6;
  if (masks.size() != count * cells * cells) {
    check(false, name, std::to_string(count) + " boxes and " + shape_text(seg.masks.shape));
    return;
  }
  const double scale = std::min(640.0 / width, 640.0 / height);
  // Core's letterbox: rounded scaled size, integer padding on the left and top.
  const double pad_x = static_cast<double>((640 - std::lround(width * scale)) / 2);
  const double pad_y = static_cast<double>((640 - std::lround(height * scale)) / 2);
  std::size_t people = 0;
  bool all_inside = true;
  std::ostringstream detail;
  for (std::size_t i = 0; i < count; ++i) {
    const double* box = &boxes[i * 6];
    if (box[5] != 0)
      continue;
    ++people;
    // The box on the canvas. Boxes come in whole source pixels, so each edge is known to half a
    // pixel; a mask cell is in the box when its center is within that.
    const double slack = 0.5 * scale;
    const double x0 = box[0] * scale + pad_x - slack, x1 = box[2] * scale + pad_x + slack;
    const double y0 = box[1] * scale + pad_y - slack, y1 = box[3] * scale + pad_y + slack;
    std::size_t box_cells = 0, covered = 0, on = 0, outside = 0, corner_cells = 0, corner_on = 0;
    for (std::size_t y = 0; y < cells; ++y) {
      for (std::size_t x = 0; x < cells; ++x) {
        const double cx = (static_cast<double>(x) + 0.5) * 4.0;
        const double cy = (static_cast<double>(y) + 0.5) * 4.0;
        const bool in_box = cx >= x0 && cx < x1 && cy >= y0 && cy < y1;
        const bool in_mask = masks[(i * cells + y) * cells + x] >= 128;
        // The four corners of the box, each a quarter of its width and height, are background.
        const bool in_corner = in_box && std::min(cx - x0, x1 - cx) < (x1 - x0) / 4 &&
                               std::min(cy - y0, y1 - cy) < (y1 - y0) / 4;
        box_cells += in_box ? 1 : 0;
        covered += in_box && in_mask ? 1 : 0;
        on += in_mask ? 1 : 0;
        outside += in_mask && !in_box ? 1 : 0;
        corner_cells += in_corner ? 1 : 0;
        corner_on += in_corner && in_mask ? 1 : 0;
      }
    }
    const auto share = [](std::size_t part, std::size_t whole) {
      return whole ? static_cast<double>(part) / static_cast<double>(whole) : 1.0;
    };
    const double cover = box_cells ? share(covered, box_cells) : 0.0;
    const double out = share(outside, on);
    const double corners = share(corner_on, corner_cells);
    // Measured: covered 0.31 to 0.65, outside 0, corners 0.2 at most. The limits reject a filled,
    // inverted, shifted or transposed mask.
    all_inside = all_inside && cover >= 0.2 && cover <= 0.9 && out <= 0.02 && corners <= 0.5;
    detail << "score " << box[4] << " covered " << cover << " outside " << out << " corners "
           << corners << "; ";
  }
  check(people >= 3 && all_inside, name, std::to_string(people) + " people: " + detail.str());
}

// The test images come from cv::imread, so the source is always BGR; `model_format` is the
// channel order the model was trained on.
void image_input(Model::Options& opt, simaai::neat::PreprocessColorFormat model_format) {
  opt.preprocess.kind = simaai::neat::InputKind::Image;
  opt.preprocess.enable = AutoFlag::On;
  opt.preprocess.color_convert.enable = AutoFlag::On;
  opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
  opt.preprocess.color_convert.output_format = model_format;
}

std::vector<simaai::neat::TensorDType> float_dtypes() {
  return {simaai::neat::TensorDType::Float32, simaai::neat::TensorDType::BFloat16};
}

const std::map<std::string, Contract>& contracts() {
  static const std::map<std::string, Contract> table = {
      // README: bicubic resize of the shorter side to 341, center crop 299x299, RGB normalized
      // to -1..1; one `logits` output with 1000 classes.
      {"inception_v3",
       {{{{1, 1000}, float_dtypes()}},
        [](Model::Options& opt) {
          image_input(opt, simaai::neat::PreprocessColorFormat::RGB);
          opt.preprocess.resize.enable = AutoFlag::On;
          opt.preprocess.resize.width = 299;
          opt.preprocess.resize.height = 299;
          opt.preprocess.resize.mode = simaai::neat::ResizeMode::Crop;
          opt.preprocess.resize.shorter_side = 341;
          // The README resizes with bicubic sampling, but EV74 preproc refuses Bicubic when a crop
          // sets a resize window; it accepts Identity, Nearest, Bilinear and BilinearAntialiased
          // there. Antialiased bilinear is the closest of those for a downscale.
          opt.preprocess.resize.interpolation =
              simaai::neat::ResizeInterpolation::BilinearAntialiased;
          opt.preprocess.normalize.enable = AutoFlag::On;
          opt.preprocess.normalize.mean = {0.5f, 0.5f, 0.5f};
          opt.preprocess.normalize.stddev = {0.5f, 0.5f, 0.5f};
          opt.preprocess.normalize.has_explicit_stats = true;
        },
        {"pcie_host/tutorials/assets/labrador.jpg", "tests/images/people.jpg"},
        [](const TensorList& out, const std::string& image) { check_top1(out, image, 208); },
        [](const TensorList& out, const std::string& image) { check_top1(out, image, 795); }}},
      // README: bilinear stretch to 512x512, RGB with ImageNet mean and std, 150 ADE20K scores on
      // a 128x128 grid. semantic_segmentation turns them into Core's class map at 512x512.
      {"segformer_b0_ade_512",
       {{{{1, 512, 512}, {simaai::neat::TensorDType::UInt8}}},
        [](Model::Options& opt) {
          image_input(opt, simaai::neat::PreprocessColorFormat::RGB);
          opt.preprocess.resize.enable = AutoFlag::On;
          opt.preprocess.resize.width = 512;
          opt.preprocess.resize.height = 512;
          opt.preprocess.resize.mode = simaai::neat::ResizeMode::Stretch;
          opt.preprocess.resize.interpolation = simaai::neat::ResizeInterpolation::Bilinear;
          opt.preprocess.normalize.enable = AutoFlag::On;
          opt.preprocess.normalize.mean = {0.485f, 0.456f, 0.406f};
          opt.preprocess.normalize.stddev = {0.229f, 0.224f, 0.225f};
          opt.preprocess.normalize.has_explicit_stats = true;
          opt.semantic_segmentation.enable = true;
        },
        {"tests/images/people.jpg", "pcie_host/tutorials/assets/labrador.jpg"},
        [](const TensorList& out, const std::string& image) {
          // ADE20K classes 2 sky, 4 tree, 12 person. Trailing values: fraction measured on a
          // Modalix DevKit.
          check_class_regions(
              out, image,
              {{"the top fifth is sky", 0.0, 1.0, 0.0, 0.2, 2, 0.95},                     // 1.00
               {"the jumping skier is a person", 0.45, 0.52, 0.26, 0.55, 12, 0.6},        // 0.80
               {"the trees at the left edge are trees", 0.0, 0.08, 0.45, 0.78, 4, 0.7}}); // 0.89
        }}},
      // README: antialiased bilinear stretch to 224x224, RGB with ImageNet mean and std; outputs
      // `class_embedding` (384 values) and `patch_embeddings` (196 rows of 384).
      {"dinov3_vit_s_16",
       {{{{1, 384}, float_dtypes()}, {{1, 196, 384}, float_dtypes()}},
        [](Model::Options& opt) {
          image_input(opt, simaai::neat::PreprocessColorFormat::RGB);
          opt.preprocess.resize.enable = AutoFlag::On;
          opt.preprocess.resize.width = 224;
          opt.preprocess.resize.height = 224;
          opt.preprocess.resize.mode = simaai::neat::ResizeMode::Stretch;
          opt.preprocess.resize.interpolation =
              simaai::neat::ResizeInterpolation::BilinearAntialiased;
          opt.preprocess.normalize.enable = AutoFlag::On;
          opt.preprocess.normalize.mean = {0.485f, 0.456f, 0.406f};
          opt.preprocess.normalize.stddev = {0.229f, 0.224f, 0.225f};
          opt.preprocess.normalize.has_explicit_stats = true;
        },
        {"pcie_host/tutorials/assets/labrador.jpg", "tests/images/people.jpg"},
        check_dog_patches_group}},
      // README: bilinear letterbox to 640x640, centered on gray 114, RGB divided by 255. YoloV26Seg
      // decodes the heads into a 4-byte count, then top_k (10) boxes of 24 bytes and 160x160 masks.
      {"yolo26n_seg",
       {{{{4 + 10 * 24 + 10 * 160 * 160}, {simaai::neat::TensorDType::UInt8}}},
        [](Model::Options& opt) {
          image_input(opt, simaai::neat::PreprocessColorFormat::RGB);
          opt.preprocess.resize.enable = AutoFlag::On;
          opt.preprocess.resize.width = 640;
          opt.preprocess.resize.height = 640;
          opt.preprocess.resize.mode = simaai::neat::ResizeMode::Letterbox;
          opt.preprocess.resize.placement = simaai::neat::LetterboxPlacement::Center;
          opt.preprocess.resize.pad_value = 114;
          opt.preprocess.resize.interpolation = simaai::neat::ResizeInterpolation::Bilinear;
          opt.preprocess.normalize.enable = AutoFlag::On;
          opt.preprocess.normalize.mean = {0.0f, 0.0f, 0.0f};
          opt.preprocess.normalize.stddev = {1.0f, 1.0f, 1.0f};
          opt.preprocess.normalize.has_explicit_stats = true;
          opt.decode_type = simaai::neat::BoxDecodeType::YoloV26Seg;
          opt.score_threshold = 0.25f;
          opt.top_k = 10;
        },
        {"tests/images/people.jpg", "pcie_host/tutorials/assets/labrador.jpg"},
        [](const TensorList& out, const std::string& image) {
          check_person_masks(out, image, 640, 427); // people.jpg is 640x427
        }}},
      // README: 640x640 BGR 0..255 without normalization. The package ends at the raw heads:
      // bbox (4), objectness logit (1) and class logits (80) per cell of the 80x80, 40x40 and
      // 20x20 grids, NHWC float.
      {"yolox_s",
       {{{{1, 80, 80, 4}, float_dtypes()},
         {{1, 40, 40, 4}, float_dtypes()},
         {{1, 20, 20, 4}, float_dtypes()},
         {{1, 80, 80, 1}, float_dtypes()},
         {{1, 40, 40, 1}, float_dtypes()},
         {{1, 20, 20, 1}, float_dtypes()},
         {{1, 80, 80, 80}, float_dtypes()},
         {{1, 40, 40, 80}, float_dtypes()},
         {{1, 20, 20, 80}, float_dtypes()}},
        [](Model::Options& opt) {
          // Keep BGR into the model: with Auto, Core would pick RGB and swap the channels.
          image_input(opt, simaai::neat::PreprocessColorFormat::BGR);
          opt.preprocess.normalize.enable = AutoFlag::Off;
        },
        {"tests/images/people.jpg", "pcie_host/tutorials/assets/labrador.jpg"},
        // COCO classes 0 person and 16 dog. The dog fills labrador.jpg and peaks on the 20x20
        // head.
        [](const TensorList& out, const std::string& image) {
          check_strongest_cell_class(out, image, 40, 0);
        },
        [](const TensorList& out, const std::string& image) {
          check_strongest_cell_class(out, image, 20, 16);
        },
        // README step 6: YOLOX decode with the Auto layout and NMS IoU 0.65. BoxDecode reads the
        // heads interleaved per grid (box, objectness, classes), so the first class head is
        // input 2.
        [](Model::Options& opt) {
          opt.decode_type = simaai::neat::BoxDecodeType::YoloX;
          opt.nms_iou_threshold = 0.65f;
          opt.score_threshold = 0.25f;
          opt.top_k = 100;
        }}},
  };
  return table;
}

#if defined(SIMA_WITH_OPENCV)
void check_letterbox(const std::string& archive, Model::Options opt, const cv::Mat& image) {
  using namespace simaai::neat;
  opt.preprocess.resize.mode = ResizeMode::Letterbox;
  opt.semantic_segmentation.output_width = 640;
  opt.semantic_segmentation.output_height = 427;
  Model model(archive, opt);
  const std::vector<cv::Mat> inputs{image};
  constexpr int timeout_ms = 30000;
  const auto first = model.run(inputs, timeout_ms);
  const std::vector<std::int64_t> shape{1, 427, 640};
  check(model.output_specs().at(0).shape == shape && first.at(0).shape == shape &&
            first.front().is_contiguous(),
        "Letterbox returns contiguous frame rows");
  const auto bytes = bytes_of(first.front());

  // 512x342 content at y=85 on the canvas becomes 640x427 at y=106 on a 640x639 grid.
  Graph reference;
  reference.add(nodes::Input(model.input_appsrc_options(false)));
  reference.add(model.preprocess());
  reference.add(model.inference());
  reference.add(nodes::ResizeArgMax({.output_width = 640, .output_height = 639}));
  reference.add(nodes::Output());
  const auto grid = bytes_of(reference.build(inputs).run(inputs, timeout_ms).at(0));
  check(grid.size() == 640 * 639 && bytes.size() == 640 * 427 &&
            std::equal(bytes.begin(), bytes.end(), grid.begin() + 640 * 106),
        "Letterbox returns rows 106..532 of the full decode");

  auto runner = model.build(inputs);
  check(runner.push(inputs), "Letterbox async push");
  const auto output = tensors_from_sample(runner.pull(timeout_ms));
  runner.close();
  check(output.at(0).shape == shape && bytes_of(output.front()) == bytes,
        "Letterbox async output matches sync");
  Graph queued;
  queued.add(nodes::Input(model.input_appsrc_options(false)));
  queued.add(model.graph());
  queued.add(nodes::Queue());
  Graph sink;
  sink.add(nodes::Output("labels"));
  Graph connected;
  connected.connect(queued, sink);
  auto run = connected.build(inputs);
  check(run.push(inputs), "connected Letterbox push");
  const auto labels = run.pull_tensors("labels", timeout_ms);
  run.close();
  check(labels.at(0).shape == shape && bytes_of(labels.front()) == bytes,
        "Queue and injected segment Output preserve the Letterbox window");
  check(bytes_of(first.front()) == bytes, "first Letterbox output survives another run");

  Graph incompatible;
  incompatible.add(nodes::Input(model.input_appsrc_options(false)));
  incompatible.add(model.graph());
  incompatible.custom("identity");
  incompatible.add(nodes::Output());
  const auto report = incompatible.validate({}, image);
  check(report.error_code == error_codes::kPipelineShape &&
            report.repro_note.find("Stretch") != std::string::npos,
        "refuse an opaque consumer before Output", report.repro_note);

  // Cropping the 512x342 content of the canvas map and resizing it to the frame by hand gives
  // the same classes at 99.4% of the pixels on a Modalix DevKit; edges differ by interpolation.
  auto canvas_opt = opt;
  canvas_opt.semantic_segmentation.output_width = canvas_opt.semantic_segmentation.output_height =
      0;
  auto canvas_map = bytes_of(Model(archive, canvas_opt).run(inputs, timeout_ms).at(0));
  canvas_map.resize(512 * 512);
  cv::Mat by_hand;
  cv::resize(cv::Mat(512, 512, CV_8UC1, canvas_map.data()).rowRange(85, 85 + 342), by_hand,
             cv::Size(640, 427), 0, 0, cv::INTER_NEAREST);
  const bool comparable = by_hand.isContinuous() && by_hand.total() == bytes.size();
  const auto agree = comparable
                         ? std::inner_product(bytes.begin(), bytes.end(), by_hand.data,
                                              std::size_t{0}, std::plus<>(), std::equal_to<>())
                         : 0;
  check(comparable && agree >= 0.98 * bytes.size(),
        "frame map agrees with the hand-cropped canvas on at least 98% of pixels",
        std::to_string(double(agree) / double(bytes.size())));

  // align_corners reaches the enlarged decode.
  auto corners_opt = opt;
  corners_opt.semantic_segmentation.align_corners = true;
  Model corners(archive, corners_opt);
  const auto corner_bytes = bytes_of(corners.run(inputs, timeout_ms).at(0));
  Graph corner_reference;
  corner_reference.add(nodes::Input(model.input_appsrc_options(false)));
  corner_reference.add(model.preprocess());
  corner_reference.add(model.inference());
  corner_reference.add(
      nodes::ResizeArgMax({.output_width = 640, .output_height = 639, .align_corners = true}));
  corner_reference.add(nodes::Output());
  const auto corner_grid = bytes_of(corner_reference.build(inputs).run(inputs, timeout_ms).at(0));
  check(corner_bytes.size() == bytes.size() && corner_bytes != bytes &&
            corner_grid.size() == 640 * 639 &&
            std::equal(corner_bytes.begin(), corner_bytes.end(), corner_grid.begin() + 640 * 106),
        "align_corners selects rows 106..532 of the corner-aligned decode");

  // The window assumes the whole 640x427 frame. A frame of another size is refused, not cut.
  cv::Mat taller;
  cv::resize(image, taller, cv::Size(640, 480));
  std::string refusal;
  std::string code;
  try {
    (void)model.run(std::vector<cv::Mat>{taller}, timeout_ms);
  } catch (const simaai::neat::NeatError& e) {
    refusal = e.what();
    code = e.report().error_code;
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  check(refusal.find("output_width and output_height at 0") != std::string::npos,
        "a 640x480 frame on a 640x427 model is refused with the canvas fix", refusal);
  check(code == simaai::neat::error_codes::kInputShape,
        "the frame-size refusal is a NeatError with the input-shape code", code);
  check(bytes_of(model.run(inputs, timeout_ms).at(0)) == bytes,
        "the model still serves frames of its size after a refusal");
}
#endif

} // namespace

int main(int argc, char** argv) {
#if !defined(SIMA_WITH_OPENCV)
  (void)argc;
  (void)argv;
  std::cerr << "[FAIL] OpenCV required\n";
  return 1;
#else
  try {
    std::string id;
    std::string variant;
    if (!sima_test::get_arg(argc, argv, "--id", id) ||
        !sima_test::get_arg(argc, argv, "--variant", variant))
      throw std::runtime_error("usage: model_browser_contract_suite_test --id <id> --variant <v>");
    const auto entry = contracts().find(id);
    if (entry == contracts().end())
      throw std::runtime_error("no contract for model id " + id);
    const Contract& contract = entry->second;

    const std::string archive_name = id + "_" + variant + "_mpk.tar.gz";
    const char* dir = std::getenv("SIMA_MODEL_BROWSER_DIR");
    const fs::path archive = (dir && *dir) ? fs::path(dir) / archive_name : fs::path(archive_name);
    std::error_code ec;
    if (!dir || !*dir || !fs::is_regular_file(archive, ec) || fs::file_size(archive, ec) == 0) {
      throw std::runtime_error(
          "Model Browser package missing or empty: " + archive.string() +
          ". Set SIMA_MODEL_BROWSER_DIR to a directory holding it, prepared with "
          "'python3 scripts/ci/prepare_model_browser_fixture.py --id " +
          id + " --variant " + variant + " --output <dir>'");
    }
    std::cout << "[MODEL] " << id << " " << variant << " " << archive << "\n";

    simaai::neat::gst_init_once();
    if (!simaai::neat::element_exists("neatkernelrunner") ||
        !simaai::neat::element_exists("neatprocessmla"))
      throw std::runtime_error("missing SimaAI plugins");

    std::vector<cv::Mat> images;
    for (const std::string& rel : contract.images) {
      const fs::path path = sima_test::test_shared_asset_path(rel);
      cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
      if (img.empty())
        throw std::runtime_error("cannot read test image " + path.string());
      images.push_back(img);
    }

    Model::Options opt;
    contract.configure(opt);
    Model model(archive.string(), opt);

    for (const auto& spec : model.input_specs())
      std::cout << "[INPUT] spec shape=" << shape_text(spec.shape) << "\n";
    check(model.compiled_batch_size() == 1, "compiled batch size is 1",
          std::to_string(model.compiled_batch_size()));
    check(model.output_specs().size() == contract.outputs.size(),
          "output_specs() count matches the README", std::to_string(model.output_specs().size()));

    constexpr int timeout_ms = 30000;
    const TensorList first = model.run(std::vector<cv::Mat>{images[0]}, timeout_ms);
    check_outputs(first, contract, "sync");
    const auto first_bytes = all_bytes(first);

    contract.known_answer(first, contract.images[0]);

    // Async: the same input through a built runner gives the same bytes as the sync run.
    {
      auto runner = model.build(std::vector<cv::Mat>{images[0]});
      check(runner.push(std::vector<cv::Mat>{images[0]}), "async push");
      simaai::neat::Sample sample = runner.pull(timeout_ms);
      const TensorList async_out = simaai::neat::tensors_from_sample(sample);
      runner.close();
      check_outputs(async_out, contract, "async");
      check(all_bytes(async_out) == first_bytes, "async output is byte-identical to sync");
    }

    // A second input changes the output, and the first output stays as it was.
    const TensorList second = model.run(std::vector<cv::Mat>{images[1]}, timeout_ms);
    check_outputs(second, contract, "second");
    check(all_bytes(second) != first_bytes, "a different input gives a different output");
    if (contract.second_answer)
      contract.second_answer(second, contract.images[1]);
    check(all_bytes(first) == first_bytes, "the first output is unchanged after a second run");

    if (contract.decoder) {
      Model::Options decoded;
      contract.configure(decoded);
      contract.decoder(decoded);
      const TensorList boxes =
          Model(archive.string(), decoded).run(std::vector<cv::Mat>{images[0]}, timeout_ms);
      check(boxes.size() == 1, "decoder returns one BBOX tensor", std::to_string(boxes.size()));
      if (boxes.size() == 1) {
        const auto result = simaai::neat::decode_bbox_tensor(boxes.front(), images[0].cols,
                                                             images[0].rows, decoded.top_k, false);
        const auto people = std::count_if(result.boxes.begin(), result.boxes.end(),
                                          [](const auto& box) { return box.class_id == 0; });
        check(people > 0, "decoder finds a person", std::to_string(people) + " person boxes");
      }
      // The class count is the class-head depth, never a selection of the first classes.
      for (int classes : {81, 79}) {
        decoded.num_classes = classes;
        const std::string name = "num_classes=" + std::to_string(classes) + " is refused";
        try {
          require_neat_error(
              [&] {
                Model wrong(archive.string(), decoded);
                (void)wrong.run(std::vector<cv::Mat>{images[0]}, timeout_ms);
              },
              "misconfig.pipeline_shape",
              "input 2 requires " + std::to_string(classes) + " channels for num_classes=" +
                  std::to_string(classes) + ". Input 2 has 80 channels");
          check(true, name);
        } catch (const std::exception& e) {
          check(false, name, e.what());
        }
      }
    }

    if (id == "segformer_b0_ade_512")
      check_letterbox(archive.string(), opt, images[0]);

    if (failures > 0) {
      std::cerr << "[FAIL] " << id << ": " << failures << " check(s) failed\n";
      return 1;
    }
    std::cout << "[OK] model_browser_contract_" << id << " passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
#endif
}
