// CLIP ViT-B/16 zero-shot classification on the Model Browser clip_vit_b_16 w16a16 package:
// the text encoder embeds eight prompts, the image encoder embeds six test images on the models
// repository's tensor route and on its image route, and each image must match its own prompt.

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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using simaai::neat::Model;
using simaai::neat::Tensor;
using simaai::neat::TensorList;

namespace {

constexpr int kImageSize = 224;
constexpr int kEmbedDim = 512;
constexpr int kTextLength = 77;
constexpr int kVocabulary = 49408;
// CLIP's end-of-text token, also its padding token and the highest ID in its vocabulary.
constexpr int32_t kEndOfText = 49407;
constexpr int kTimeoutMs = 120000;
// Cosine margin of the right prompt over the next one. Measured on a DevKit: 0.039 to 0.104 on
// the tensor route and 0.037 to 0.099 on the image route.
constexpr double kMinMargin = 0.02;
// Stretch on the image route and crop on the tensor route see different pixels. Measured: 0.934 to
// 0.996 cosine between the two embeddings of one image.
constexpr double kMinRouteCosine = 0.9;
constexpr double kTolerance = 1e-3;

// The models repository's tokenizer.json from the package, run once offline (tokenizers 0.23.3):
// the IDs of each prompt up to and including its end-of-text token.
struct Prompt {
  const char* text;
  std::vector<int32_t> ids;
};
const Prompt kPrompts[] = {
    {"a photo of a dog.", {49406, 320, 1125, 539, 320, 1929, 269, 49407}},
    {"a photo of people skiing.", {49406, 320, 1125, 539, 1047, 14400, 269, 49407}},
    {"a photo of a mountain.", {49406, 320, 1125, 539, 320, 3965, 269, 49407}},
    {"a photo of a woman wearing a hat.",
     {49406, 320, 1125, 539, 320, 2308, 3309, 320, 3801, 269, 49407}},
    {"a photo of a castle.", {49406, 320, 1125, 539, 320, 3540, 269, 49407}},
    {"a photo of a city street.", {49406, 320, 1125, 539, 320, 1305, 2012, 269, 49407}},
    {"a photo of a cat.", {49406, 320, 1125, 539, 320, 2368, 269, 49407}},
    {"a photo of a car.", {49406, 320, 1125, 539, 320, 1615, 269, 49407}},
};

struct Image {
  const char* path;
  std::size_t prompt;
};
const Image kImages[] = {
    {"pcie_host/tutorials/assets/labrador.jpg", 0},
    {"tests/images/people.jpg", 1},
    {"tests/assets/preproc_dynamic/fronalpstock_1330.jpg", 2},
    {"tests/assets/preproc_dynamic/ilena_488.jpg", 3},
    {"tests/assets/preproc_dynamic/lichtenstein_512.png", 4},
    {"pcie_host/tutorials/assets/street-scene.png", 5},
};

const float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
const float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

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

// The part of a route name after the last '/': the compiler's stage prefix may change.
std::string leaf_name(const std::string& name) {
  const std::size_t slash = name.rfind('/');
  return slash == std::string::npos ? name : name.substr(slash + 1);
}

// Checks the returned name and shape, and the dtype against output_specs().
std::vector<double> read_output(const TensorList& outs,
                                const std::vector<simaai::neat::TensorSpec>& specs,
                                const std::string& name, const std::vector<int64_t>& shape) {
  if (outs.size() != 1 || specs.size() != 1)
    throw std::runtime_error("output contract: " + std::to_string(outs.size()) + " outputs and " +
                             std::to_string(specs.size()) + " output specs, expected 1 and 1");
  const Tensor& t = outs[0];
  const auto& dtypes = specs[0].dtypes;
  if (leaf_name(t.route.name) != name || t.shape != shape ||
      t.dtype != simaai::neat::TensorDType::Float32 ||
      std::find(dtypes.begin(), dtypes.end(), t.dtype) == dtypes.end())
    throw std::runtime_error("output contract: '" + t.route.name + "' " + shape_string(t.shape) +
                             ", expected '" + name + "' " + shape_string(shape) +
                             " Float32 from output_specs()");
  std::size_t count = 1;
  for (const int64_t d : shape)
    count *= static_cast<std::size_t>(d);
  std::vector<float> values(count);
  if (!t.copy_dense_bytes_tight_to(reinterpret_cast<uint8_t*>(values.data()),
                                   count * sizeof(float)))
    throw std::runtime_error("cannot copy '" + t.route.name + "'");
  return {values.begin(), values.end()};
}

std::vector<double> unit(std::vector<double> v) {
  double norm = 0.0;
  for (const double x : v)
    norm += x * x;
  norm = std::sqrt(norm);
  if (!std::isfinite(norm) || norm == 0.0)
    throw std::runtime_error("embedding norm is " + std::to_string(norm) +
                             ", expected finite and non-zero");
  for (double& x : v)
    x /= norm;
  return v;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    sum += a[i] * b[i];
  return sum;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double diff = a.size() == b.size() ? 0.0 : INFINITY;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    diff = std::isnan(d) ? INFINITY : std::max(diff, d);
  }
  return diff;
}

// The package's text_encoder/token_embeddings.npy: a little-endian float32 [49408,512] table.
// Only the rows the prompts use are read.
class TokenTable {
public:
  explicit TokenTable(const std::string& path) : file_(path, std::ios::binary) {
    char magic[8] = {};
    file_.read(magic, sizeof(magic));
    if (!file_ || std::string(magic, 6) != "\x93NUMPY")
      throw std::runtime_error(path + " is not a .npy file");
    uint32_t header_size = 0;
    if (magic[6] == 1) {
      uint16_t size = 0;
      file_.read(reinterpret_cast<char*>(&size), sizeof(size));
      header_size = size;
    } else {
      file_.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    }
    std::string header(header_size, '\0');
    file_.read(header.data(), header_size);
    const std::string shape = "(" + std::to_string(kVocabulary) + ", " + std::to_string(kEmbedDim);
    if (!file_ || header.find("'<f4'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos ||
        header.find(shape) == std::string::npos)
      throw std::runtime_error(path + " is not a float32 [49408,512] table: " + header);
    data_offset_ = file_.tellg();
  }

  // The prompt's IDs padded with end-of-text to 77, each replaced by its row: [1,77,512] HWC.
  Tensor prompt_tensor(const std::vector<int32_t>& ids) {
    std::vector<float> data(static_cast<std::size_t>(kTextLength) * kEmbedDim);
    for (int i = 0; i < kTextLength; ++i) {
      const int32_t id = i < static_cast<int>(ids.size()) ? ids[i] : kEndOfText;
      file_.seekg(data_offset_ + static_cast<std::streamoff>(id) * kEmbedDim * sizeof(float));
      file_.read(reinterpret_cast<char*>(data.data() + static_cast<std::size_t>(i) * kEmbedDim),
                 kEmbedDim * sizeof(float));
      if (!file_)
        throw std::runtime_error("cannot read token row " + std::to_string(id));
    }
    Tensor t =
        Tensor::from_vector(data, {1, kTextLength, kEmbedDim}, simaai::neat::TensorMemory::EV74);
    // The models repository's scripts tag it HWC: height 1, width 77, depth 512.
    t.layout = simaai::neat::TensorLayout::HWC;
    return t;
  }

private:
  std::ifstream file_;
  std::streamoff data_offset_ = 0;
};

// The text_embeds row at the prompt's first end-of-text token, L2-normalized.
std::vector<double> end_of_text_row(const std::vector<double>& text_embeds,
                                    const std::vector<int32_t>& ids) {
  const std::size_t row =
      static_cast<std::size_t>(std::find(ids.begin(), ids.end(), kEndOfText) - ids.begin());
  return unit({text_embeds.begin() + static_cast<std::ptrdiff_t>(row * kEmbedDim),
               text_embeds.begin() + static_cast<std::ptrdiff_t>((row + 1) * kEmbedDim)});
}

// calibration.preprocess_image in the models repository: RGB, a bicubic resize of the shorter side
// to 224 that truncates the longer side, a centered 224x224 crop, then CLIP's mean and std, HWC.
Tensor tensor_input(const cv::Mat& bgr) {
  cv::Mat rgb, resized;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  const double scale = static_cast<double>(kImageSize) / std::min(rgb.cols, rgb.rows);
  const cv::Size size = rgb.cols <= rgb.rows
                            ? cv::Size(kImageSize, static_cast<int>(rgb.rows * scale))
                            : cv::Size(static_cast<int>(rgb.cols * scale), kImageSize);
  cv::resize(rgb, resized, size, 0, 0, cv::INTER_CUBIC);
  const cv::Mat crop = resized(cv::Rect((resized.cols - kImageSize) / 2,
                                        (resized.rows - kImageSize) / 2, kImageSize, kImageSize));
  std::vector<float> data(static_cast<std::size_t>(kImageSize) * kImageSize * 3);
  for (int y = 0; y < kImageSize; ++y) {
    const auto* px = crop.ptr<cv::Vec3b>(y);
    for (int x = 0; x < kImageSize; ++x)
      for (int c = 0; c < 3; ++c)
        data[(static_cast<std::size_t>(y) * kImageSize + x) * 3 + c] =
            (px[x][c] / 255.0f - kMean[c]) / kStd[c];
  }
  return Tensor::from_vector(data, {1, kImageSize, kImageSize, 3},
                             simaai::neat::TensorMemory::EV74);
}

// The cosine of each prompt with the image; the best must be the image's own prompt, ahead of the
// next one by at least kMinMargin.
void check_zero_shot(const std::string& route, const Image& image,
                     const std::vector<std::vector<double>>& texts,
                     const std::vector<double>& embedding) {
  std::size_t best = 0;
  std::vector<double> cosines;
  for (const auto& text : texts)
    cosines.push_back(dot(text, embedding));
  for (std::size_t i = 0; i < cosines.size(); ++i)
    if (cosines[i] > cosines[best])
      best = i;
  std::size_t second = best == 0 ? 1 : 0;
  for (std::size_t i = 0; i < cosines.size(); ++i)
    if (i != best && cosines[i] > cosines[second])
      second = i;
  const double margin = cosines[best] - cosines[second];
  const std::string label = fs::path(image.path).filename().string();
  check(best == image.prompt && margin >= kMinMargin,
        route + " " + label + ": '" + kPrompts[image.prompt].text + "' ranks first",
        std::string("best '") + kPrompts[best].text + "' " + std::to_string(cosines[best]) +
            ", next '" + kPrompts[second].text + "' " + std::to_string(cosines[second]) +
            ", margin " + std::to_string(margin) + " (min " + std::to_string(kMinMargin) + ")");
}

std::string required_file(const char* var, const char* arg_name, const char* what, int argc,
                          char** argv) {
  std::string path;
  if (const char* env = std::getenv(var); env && *env)
    path = env;
  std::string arg;
  if (sima_test::get_arg(argc, argv, std::string("--") + arg_name, arg))
    path = arg;
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec) || fs::file_size(path, ec) == 0)
    throw std::runtime_error(
        std::string("CLIP ") + what + " is missing or empty: '" + path + "'. Set " + var +
        " (or pass --" + arg_name +
        ") to the file from 'sima-cli models download --id clip_vit_b_16 --variant w16a16', or "
        "run scripts/ci/prepare_model_browser_fixture.py --id clip_vit_b_16 --variant w16a16 "
        "--component image_encoder --component text_encoder --component "
        "text_encoder/token_embeddings.npy --output <dir>");
  return path;
}

cv::Mat read_bgr(const std::string& rel) {
  const fs::path path = sima_test::test_shared_asset_path(rel);
  cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  if (bgr.empty())
    throw std::runtime_error("cannot read image " + path.string());
  return bgr;
}

} // namespace
#endif

int main(int argc, char** argv) {
#if !defined(SIMA_WITH_OPENCV)
  (void)argc;
  (void)argv;
  return fail_test("OpenCV required");
#else
  try {
    simaai::neat::gst_init_once();
    if (!simaai::neat::element_exists("neatprocessmla"))
      return fail_test("missing SimaAI plugins");
    const std::string image_path = required_file("SIMA_CLIP_IMAGE_ENCODER_TAR", "image_encoder",
                                                 "image_encoder MPK", argc, argv);
    const std::string text_path =
        required_file("SIMA_CLIP_TEXT_ENCODER_TAR", "text_encoder", "text_encoder MPK", argc, argv);
    TokenTable table(required_file("SIMA_CLIP_TOKEN_EMBEDDINGS", "token_embeddings",
                                   "token embedding table", argc, argv));

    // Tensor route for both encoders, as accuracy.py builds it.
    Model::Options tensor_opt;
    tensor_opt.preprocess.kind = simaai::neat::InputKind::Tensor;
    tensor_opt.preprocess.resize.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.color_convert.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::Off;

    Model text_model(text_path, tensor_opt);
    Model image_model(image_path, tensor_opt);
    const auto text_specs = text_model.output_specs();
    const auto image_specs = image_model.output_specs();
    check(text_model.input_specs().size() == 1 && text_specs.size() == 1 &&
              image_model.input_specs().size() == 1 && image_specs.size() == 1 &&
              text_model.compiled_batch_size() == 1 && image_model.compiled_batch_size() == 1,
          "each encoder has one input, one output and batch 1");

    // Text: the end-of-text row of each prompt.
    std::vector<Tensor> prompt_inputs;
    for (const Prompt& p : kPrompts)
      prompt_inputs.push_back(table.prompt_tensor(p.ids));
    auto text_runner = text_model.build(TensorList{prompt_inputs[0]});
    std::vector<std::vector<double>> texts;
    std::vector<std::vector<double>> text_embeds;
    for (std::size_t i = 0; i < std::size(kPrompts); ++i) {
      text_embeds.push_back(read_output(text_runner.run({prompt_inputs[i]}, kTimeoutMs), text_specs,
                                        "text_embeds", {1, kTextLength, kEmbedDim}));
      texts.push_back(end_of_text_row(text_embeds.back(), kPrompts[i].ids));
    }

    // A token tensor without a layout, as from_vector() makes it, is read as [1,77,512] HWC. One
    // tagged CHW is read as width 512 and refused; the runner then embeds a valid prompt as before.
    {
      Tensor untagged = prompt_inputs[0];
      untagged.layout = simaai::neat::TensorLayout::Unknown;
      const double diff =
          max_abs_diff(read_output(text_runner.run({untagged}, kTimeoutMs), text_specs,
                                   "text_embeds", {1, kTextLength, kEmbedDim}),
                       text_embeds[0]);
      check(diff <= kTolerance, "a token tensor without a layout gives the HWC result",
            "max diff " + std::to_string(diff));
      Tensor chw = prompt_inputs[0];
      chw.layout = simaai::neat::TensorLayout::CHW;
      std::string what;
      try {
        (void)text_runner.run({chw}, kTimeoutMs);
      } catch (const std::exception& e) {
        what = e.what();
      }
      check(what.find("input width 512 exceeds configured capacity 77") != std::string::npos,
            "a token tensor tagged CHW is refused for its width", what);
      const double after =
          max_abs_diff(read_output(text_runner.run({prompt_inputs[0]}, kTimeoutMs), text_specs,
                                   "text_embeds", {1, kTextLength, kEmbedDim}),
                       text_embeds[0]);
      check(after <= kTolerance, "the text encoder runs a valid prompt after the refusal",
            "max diff " + std::to_string(after));
    }

    // Async on all prompts must match the sync results.
    {
      for (const Tensor& input : prompt_inputs)
        if (!text_runner.push(TensorList{input}))
          throw std::runtime_error("async push failed");
      double diff = 0.0;
      for (std::size_t i = 0; i < prompt_inputs.size(); ++i)
        diff = std::max(
            diff, max_abs_diff(
                      read_output(simaai::neat::tensors_from_sample(text_runner.pull(kTimeoutMs)),
                                  text_specs, "text_embeds", {1, kTextLength, kEmbedDim}),
                      text_embeds[i]));
      check(diff <= kTolerance, "async text results match sync results",
            "max diff " + std::to_string(diff));
    }
    text_runner.close();

    // Images on the tensor route.
    std::vector<cv::Mat> bgr;
    std::vector<std::vector<double>> tensor_embeddings;
    std::vector<Tensor> image_inputs;
    for (const Image& image : kImages) {
      bgr.push_back(read_bgr(image.path));
      image_inputs.push_back(tensor_input(bgr.back()));
    }
    auto image_runner = image_model.build(TensorList{image_inputs[0]});
    for (std::size_t i = 0; i < std::size(kImages); ++i) {
      tensor_embeddings.push_back(unit(read_output(image_runner.run({image_inputs[i]}, kTimeoutMs),
                                                   image_specs, "image_embeds", {1, kEmbedDim})));
      check_zero_shot("tensor route", kImages[i], texts, tensor_embeddings.back());
    }
    image_runner.close();

    // Image route with performance.py's options (Stretch and CLIP's mean and std) on the source
    // image instead of its 720p letterbox frame, from cv::imread's BGR, which Neat converts to RGB.
    Model::Options image_opt;
    image_opt.preprocess.kind = simaai::neat::InputKind::Image;
    image_opt.preprocess.color_convert.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
    image_opt.preprocess.color_convert.output_format = simaai::neat::PreprocessColorFormat::RGB;
    image_opt.preprocess.resize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.resize.mode = simaai::neat::ResizeMode::Stretch;
    image_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.normalize.mean = {kMean[0], kMean[1], kMean[2]};
    image_opt.preprocess.normalize.stddev = {kStd[0], kStd[1], kStd[2]};
    image_opt.preprocess.normalize.has_explicit_stats = true;
    Model image_route_model(image_path, image_opt);
    const auto image_route_specs = image_route_model.output_specs();
    std::vector<Tensor> frames;
    for (const cv::Mat& image : bgr)
      frames.push_back(Tensor::from_cv_mat(image, simaai::neat::ImageSpec::PixelFormat::BGR,
                                           simaai::neat::TensorMemory::EV74));
    // One runner takes all six source sizes, up to 1330x1002.
    auto image_route_runner = image_route_model.build(TensorList{frames[0]});
    for (std::size_t i = 0; i < std::size(kImages); ++i) {
      const auto embedding = unit(read_output(image_route_runner.run({frames[i]}, kTimeoutMs),
                                              image_route_specs, "image_embeds", {1, kEmbedDim}));
      check_zero_shot("image route", kImages[i], texts, embedding);
      const double cosine = dot(embedding, tensor_embeddings[i]);
      check(cosine >= kMinRouteCosine,
            std::string("image route and tensor route agree on ") +
                fs::path(kImages[i].path).filename().string(),
            "cosine " + std::to_string(cosine) + " (min " + std::to_string(kMinRouteCosine) + ")");
    }
    image_route_runner.close();

    if (failures > 0) {
      std::cerr << "[FAIL] clip_zero_shot_test: " << failures << " check(s) failed\n";
      return 1;
    }
    std::cout << "[OK] clip_zero_shot_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
#endif
}
