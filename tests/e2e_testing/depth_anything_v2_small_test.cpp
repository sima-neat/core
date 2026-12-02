// Depth Anything V2 Small from the Model Browser: one image in, one 518x686 map of relative
// inverse depth out, where larger is closer. The test follows the models repository's own flow
// (README, accuracy.py for the host-preprocessed tensor route, performance.py for the image
// route), checks the output contract and its dense storage, checks a near-versus-far ordering on
// regions read from two images, and compares the image route, async runs and a retained output
// with the tensor route.
#include "asset_utils.h"
#include "cli_utils.h"
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "model/Model.h"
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
#include <filesystem>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kHeight = 518;
constexpr int kWidth = 686;
constexpr std::size_t kPixels = static_cast<std::size_t>(kHeight) * kWidth;
constexpr int kTimeoutMs = 120000;
// Results of the same input must agree to this tolerance.
constexpr double kTolerance = 1e-3;
// The image route resizes and normalizes on the device, the tensor route on the host with bicubic
// resampling; their maps must still agree in shape. Measured: people 0.9990, labrador 0.9996.
constexpr double kMinRouteCorrelation = 0.99;

struct Box {
  double x0, x1, y0, y1; // fractions of the source image; a stretch resize keeps them
};

// Regions read from the images, not a reference run. Margin = (mean near - mean far) /
// (p95 - p5 of the map), free of relative depth's scale and offset; [minimum measured].
struct Ordering {
  const char* name;
  Box near_box;
  Box far_box;
  double min_margin;
};
const Ordering kPeople[] = {
    {"foreground snow is closer than the sky",
     {0.0, 1.0, 0.93, 1.0},
     {0.66, 0.98, 0.02, 0.20},
     0.5}, // [1.07]
    {"the skier is closer than the sky on the same rows",
     {0.45, 0.52, 0.26, 0.55},
     {0.72, 0.97, 0.26, 0.45},
     0.2}, // [0.41]
};
const Ordering kLabrador[] = {
    {"the dog is closer than the grass at the top",
     {0.43, 0.71, 0.21, 0.43},
     {0.0, 1.0, 0.0, 0.05},
     0.4}, // [0.87]
    {"the grass at the bottom is closer than at the top",
     {0.0, 1.0, 0.96, 1.0},
     {0.0, 1.0, 0.0, 0.05},
     0.5}, // [0.99]
};

int failures = 0;

void check(bool ok, const std::string& name, const std::string& detail = {}) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << name;
  if (!detail.empty())
    std::cout << ": " << detail;
  std::cout << "\n";
  if (!ok)
    ++failures;
}

std::string shape_string(const std::vector<int64_t>& shape) {
  std::ostringstream os;
  os << "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    os << (i ? "," : "") << shape[i];
  os << "]";
  return os.str();
}

// The part of a route name after the last '/': the compiler's stage prefix, such as cast_1/,
// follows its node numbering and may change.
std::string leaf_name(const std::string& name) {
  const std::size_t slash = name.rfind('/');
  return slash == std::string::npos ? name : name.substr(slash + 1);
}

// Every sync and async result goes through here: one `predicted_depth` [1,518,686] from
// output_specs(), read through its dense logical bytes so stored padding is never read as depth.
std::vector<double> read_depth(const simaai::neat::TensorList& outs,
                               const std::vector<simaai::neat::TensorSpec>& specs) {
  if (outs.size() != 1 || specs.size() != 1)
    throw std::runtime_error("output contract: " + std::to_string(outs.size()) + " outputs and " +
                             std::to_string(specs.size()) + " output specs, expected 1 and 1");
  const simaai::neat::Tensor& t = outs[0];
  const auto& dtypes = specs[0].dtypes;
  const std::vector<int64_t> shape = {1, kHeight, kWidth};
  if (leaf_name(t.route.name) != "predicted_depth" || t.shape != shape ||
      t.dtype != simaai::neat::TensorDType::Float32 ||
      std::find(dtypes.begin(), dtypes.end(), t.dtype) == dtypes.end())
    throw std::runtime_error("output contract: '" + t.route.name + "' " + shape_string(t.shape) +
                             " dtype " + std::to_string(static_cast<int>(t.dtype)) +
                             ", expected 'predicted_depth' [1,518,686] Float32 from "
                             "output_specs()");
  if (t.dense_bytes_tight() != kPixels * sizeof(float))
    throw std::runtime_error("dense size is " + std::to_string(t.dense_bytes_tight()) +
                             " bytes, expected " + std::to_string(kPixels * sizeof(float)));
  std::vector<float> values(kPixels);
  if (!t.copy_dense_bytes_tight_to(reinterpret_cast<uint8_t*>(values.data()),
                                   kPixels * sizeof(float)))
    throw std::runtime_error("cannot copy the dense depth bytes");
  return {values.begin(), values.end()};
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double diff = a.size() == b.size() ? 0.0 : INFINITY;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!std::isfinite(d))
      return INFINITY;
    diff = std::max(diff, d);
  }
  return diff;
}

double percentile(std::vector<double> values, double p) {
  const auto k = static_cast<std::size_t>(p * static_cast<double>(values.size() - 1));
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(k), values.end());
  return values[k];
}

double region_mean(const std::vector<double>& depth, const Box& box) {
  const int y0 = static_cast<int>(box.y0 * kHeight), x0 = static_cast<int>(box.x0 * kWidth);
  const int y1 = std::max(static_cast<int>(box.y1 * kHeight), y0 + 1);
  const int x1 = std::max(static_cast<int>(box.x1 * kWidth), x0 + 1);
  double sum = 0.0;
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x)
      sum += depth[static_cast<std::size_t>(y) * kWidth + x];
  return sum / (static_cast<double>(y1 - y0) * (x1 - x0));
}

void check_orderings(const std::string& route, const std::string& image,
                     const std::vector<double>& depth, const Ordering* orderings,
                     std::size_t count) {
  const double span = percentile(depth, 0.95) - percentile(depth, 0.05);
  for (std::size_t i = 0; i < count; ++i) {
    const Ordering& o = orderings[i];
    const double margin =
        span > 0.0 ? (region_mean(depth, o.near_box) - region_mean(depth, o.far_box)) / span : 0.0;
    check(margin >= o.min_margin, route + " " + image + ": " + o.name,
          "margin " + std::to_string(margin) + ", minimum " + std::to_string(o.min_margin));
  }
}

double correlation(const std::vector<double>& a, const std::vector<double>& b) {
  const double n = static_cast<double>(a.size());
  const double ma = std::accumulate(a.begin(), a.end(), 0.0) / n;
  const double mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
  double sab = 0.0, saa = 0.0, sbb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) * (a[i] - ma);
    sbb += (b[i] - mb) * (b[i] - mb);
  }
  return saa > 0.0 && sbb > 0.0 ? sab / std::sqrt(saa * sbb) : 0.0;
}

#if defined(SIMA_WITH_OPENCV)
cv::Mat read_bgr(const fs::path& path) {
  cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  if (bgr.empty())
    throw std::runtime_error("cannot read image " + path.string());
  return bgr;
}

// calibration.preprocess_image in the models repository: RGB divided by 255, a bicubic resize of
// the float image to 518x686 without keeping the aspect ratio, then ImageNet mean and std, HWC.
simaai::neat::Tensor tensor_input(const cv::Mat& bgr) {
  cv::Mat rgb, scaled, resized;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(scaled, CV_32FC3, 1.0 / 255.0);
  cv::resize(scaled, resized, cv::Size(kWidth, kHeight), 0, 0, cv::INTER_CUBIC);
  static const float mean[3] = {0.485f, 0.456f, 0.406f};
  static const float std_dev[3] = {0.229f, 0.224f, 0.225f};
  std::vector<float> data(kPixels * 3);
  for (int y = 0; y < kHeight; ++y) {
    const auto* px = resized.ptr<cv::Vec3f>(y);
    for (int x = 0; x < kWidth; ++x)
      for (int c = 0; c < 3; ++c)
        data[(static_cast<std::size_t>(y) * kWidth + x) * 3 + c] =
            (px[x][c] - mean[c]) / std_dev[c];
  }
  return simaai::neat::Tensor::from_vector(data, {1, kHeight, kWidth, 3},
                                           simaai::neat::TensorMemory::EV74);
}
#endif

} // namespace

int main(int argc, char** argv) {
#if !defined(SIMA_WITH_OPENCV)
  (void)argc;
  (void)argv;
  return fail_test("OpenCV required");
#else
  try {
    simaai::neat::gst_init_once();
    if (!simaai::neat::element_exists("neatkernelrunner") ||
        !simaai::neat::element_exists("neatprocessmla")) {
      return fail_test("missing SimaAI plugins");
    }

    std::string model_path;
    if (const char* env = std::getenv("SIMA_DEPTH_ANYTHING_V2_TAR"); env && *env)
      model_path = env;
    std::string arg;
    if (sima_test::get_arg(argc, argv, "--model", arg))
      model_path = arg;
    std::error_code ec;
    if (model_path.empty() || !fs::is_regular_file(model_path, ec) ||
        fs::file_size(model_path, ec) == 0) {
      return fail_test("Depth Anything V2 Small MPK is missing or empty: '" + model_path +
                       "'. Set SIMA_DEPTH_ANYTHING_V2_TAR (or pass --model) to the "
                       "depth_anything_v2_small_w8a16_mpk.tar.gz from 'sima-cli models download "
                       "--id depth_anything_v2_small --variant w8a16', or run "
                       "scripts/ci/prepare_model_browser_fixture.py --id depth_anything_v2_small "
                       "--variant w8a16 --output <dir>");
    }
    std::cout << "[MODEL] depth_anything_v2_small w8a16 " << model_path << "\n";

    const cv::Mat people_bgr =
        read_bgr(sima_test::test_shared_asset_path("tests/images/people.jpg"));
    const cv::Mat labrador_bgr =
        read_bgr(sima_test::test_shared_asset_path("pcie_host/tutorials/assets/labrador.jpg"));
    const simaai::neat::Tensor people = tensor_input(people_bgr);
    const simaai::neat::Tensor labrador = tensor_input(labrador_bgr);

    // Tensor route, as accuracy.py builds it: the host has already resized and normalized.
    simaai::neat::Model::Options tensor_opt;
    tensor_opt.preprocess.kind = simaai::neat::InputKind::Tensor;
    tensor_opt.preprocess.resize.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.color_convert.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::Off;
    simaai::neat::Model model(model_path, tensor_opt);
    const auto specs = model.output_specs();
    for (const auto& s : model.input_specs())
      std::cout << "[SPEC] input shape=" << shape_string(s.shape) << "\n";
    for (const auto& s : specs)
      std::cout << "[SPEC] output shape=" << shape_string(s.shape) << "\n";
    check(model.input_specs().size() == 1 && specs.size() == 1,
          "one input spec and one output spec");
    check(model.compiled_batch_size() == 1, "compiled batch size is 1",
          std::to_string(model.compiled_batch_size()));

    auto runner = model.build(simaai::neat::TensorList{people});
    simaai::neat::TensorList people_outs = runner.run({people}, kTimeoutMs);
    for (const auto& t : people_outs)
      std::cout << "[OUTPUT] name='" << t.route.name << "' shape=" << shape_string(t.shape)
                << " dense_bytes=" << t.dense_bytes_tight() << "\n";
    const std::vector<double> people_ref = read_depth(people_outs, specs);
    const std::vector<double> labrador_ref = read_depth(runner.run({labrador}, kTimeoutMs), specs);
    const auto finite = [](const std::vector<double>& v) {
      return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    check(finite(people_ref) && finite(labrador_ref), "depth maps are finite");
    check_orderings("tensor route", "people.jpg", people_ref, kPeople, std::size(kPeople));
    check_orderings("tensor route", "labrador.jpg", labrador_ref, kLabrador, std::size(kLabrador));

    // The first output must stay unchanged while later runs reuse buffers.
    simaai::neat::Tensor kept = people_outs[0];
    people_outs.clear();
    (void)read_depth(runner.run({labrador}, kTimeoutMs), specs);
    (void)read_depth(runner.run({labrador}, kTimeoutMs), specs);
    check(max_abs_diff(read_depth({kept}, specs), people_ref) == 0.0,
          "retained depth map unchanged after later runs");
    kept = simaai::neat::Tensor{};

    // Async on alternating images must match the sync result of the same image.
    {
      const std::vector<std::pair<const simaai::neat::Tensor*, const std::vector<double>*>> order =
          {{&people, &people_ref},
           {&labrador, &labrador_ref},
           {&people, &people_ref},
           {&labrador, &labrador_ref}};
      for (const auto& [input, want] : order)
        if (!runner.push(simaai::neat::TensorList{*input}))
          throw std::runtime_error("async push failed");
      bool ok = true;
      std::string detail;
      for (std::size_t i = 0; i < order.size(); ++i) {
        const auto got =
            read_depth(simaai::neat::tensors_from_sample(runner.pull(kTimeoutMs)), specs);
        const double diff = max_abs_diff(got, *order[i].second);
        if (diff > kTolerance) {
          ok = false;
          detail += "#" + std::to_string(i) + " diff=" + std::to_string(diff) + " ";
        }
      }
      check(ok, "async results match sync results on alternating images", detail);
    }
    runner.close();

    // Image route with performance.py's options (Stretch, ImageNet preset) on the source image,
    // not its 720p letterbox frame, and from cv::imread's BGR, which Neat converts to RGB.
    simaai::neat::Model::Options image_opt;
    image_opt.preprocess.kind = simaai::neat::InputKind::Image;
    image_opt.preprocess.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.color_convert.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
    image_opt.preprocess.color_convert.output_format = simaai::neat::PreprocessColorFormat::RGB;
    image_opt.preprocess.resize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.resize.mode = simaai::neat::ResizeMode::Stretch;
    image_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
    simaai::neat::Model image_model(model_path, image_opt);
    const auto image_specs = image_model.output_specs();
    const struct {
      const char* label;
      const cv::Mat* bgr;
      const std::vector<double>* tensor_ref;
      const Ordering* orderings;
      std::size_t count;
    } images[] = {{"people.jpg", &people_bgr, &people_ref, kPeople, std::size(kPeople)},
                  {"labrador.jpg", &labrador_bgr, &labrador_ref, kLabrador, std::size(kLabrador)}};
    for (const auto& img : images) {
      const simaai::neat::Tensor frame = simaai::neat::Tensor::from_cv_mat(
          *img.bgr, simaai::neat::ImageSpec::PixelFormat::BGR, simaai::neat::TensorMemory::EV74);
      auto image_runner = image_model.build(simaai::neat::TensorList{frame});
      const auto depth = read_depth(image_runner.run({frame}, kTimeoutMs), image_specs);
      image_runner.close();
      check_orderings("image route", img.label, depth, img.orderings, img.count);
      const double r = correlation(depth, *img.tensor_ref);
      check(r >= kMinRouteCorrelation,
            std::string("image route and tensor route agree on ") + img.label,
            "Pearson " + std::to_string(r) + ", minimum " + std::to_string(kMinRouteCorrelation));
    }

    if (failures > 0) {
      std::cerr << "[FAIL] depth_anything_v2_small_test: " << failures << " check(s) failed\n";
      return 1;
    }
    std::cout << "[OK] depth_anything_v2_small_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
#endif
}
