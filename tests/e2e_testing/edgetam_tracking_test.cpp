// EdgeTAM from the Model Browser: four components and CPU steps between them track one clicked
// object through a sequence of frames. The test follows the models repository's performance.py
// (component options, prompt encoding, mask choice, memory bank) on frames made from two installed
// images. It checks every component's output contract, the clicked object's mask against a
// hand-labelled box, tracking through shifted frames, that two interleaved streams sharing the
// downstream runners keep their own results, and a refused decoder input.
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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#if defined(SIMA_WITH_OPENCV)
namespace {

using simaai::neat::Model;
using simaai::neat::Tensor;
using simaai::neat::TensorList;

constexpr int kImageSize = 1024;
constexpr int kMaskSize = 256;
constexpr int kMasks = 4;
constexpr int kHidden = 256;
constexpr int kMemoryTokens = 512;
constexpr int kMemoryDim = 64;
constexpr int kMemorySlots = 7;
constexpr int kObjectPointers = 16;
constexpr int kPromptPoints = 3;
constexpr int kPointTypes = 5; // padding, background, foreground, box top-left, box bottom-right
constexpr int kForeground = 2;
constexpr float kNoObjectLogit = -1024.0f;
constexpr int kTimeoutMs = 120000;
// Results of the same input must agree to this tolerance.
constexpr double kTolerance = 1e-3;
// Each tracked frame is the image shifted right by this many pixels. Sixteen frames fill the
// six-slot memory and the fifteen-slot pointer bank and evict from both.
constexpr std::array<int, 16> kShifts = {0, 8, 16, 24, 32, 24, 16, 8, 0, 8, 16, 24, 32, 24, 16, 8};

struct OutputContract {
  const char* name;
  std::vector<int64_t> shape;
};
const std::vector<OutputContract> kEncoderContract = {{"image_embeddings", {1, 64, 64, 256}},
                                                      {"high_res_features_0", {1, 256, 256, 32}},
                                                      {"high_res_features_1", {1, 128, 128, 64}}};
const std::vector<OutputContract> kAttentionContract = {
    {"conditioned_embeddings", {1, 64, 64, 256}}};
const std::vector<OutputContract> kDecoderContract = {{"mask_logits", {1, 256, 256, 4}},
                                                      {"iou_scores", {1, 4}},
                                                      {"object_score_logits", {1, 1}},
                                                      {"object_pointers", {1, 4, 256}}};
const std::vector<OutputContract> kMemoryEncoderContract = {{"memory", {1, 512, 64}}};

// A click and a hand-labelled box around the object, (x0, y0, x1, y1) in source pixels; the mask
// must lie inside the box (precision) and fill part of it. Measured values in brackets.
struct Stream {
  const char* label;
  const char* image;
  float click_x, click_y;
  int box[4];
  double min_precision, min_fill;
};
const Stream kStreams[] = {
    {"dog",
     "pcie_host/tutorials/assets/labrador.jpg",
     400,
     200,
     {55, 38, 650, 552},
     0.95,
     0.3}, // [1.00, 0.49]
    // The box from rf_detr_small_pipeline_test covers skis and poles; the mask covers the body.
    {"skier", "tests/images/people.jpg", 312, 160, {245, 92, 375, 265}, 0.95, 0.05}, // [1.00, 0.11]
};
// Tracked masks against the prompted mask shifted by the same offset. [dog 0.989, skier 0.940]
constexpr double kMinTrackedIou = 0.75;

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

// The part of a route name after the last '/': the compiler's stage prefix, such as cast_9/,
// follows its node numbering and may change.
std::string leaf_name(const std::string& name) {
  const std::size_t slash = name.rfind('/');
  return slash == std::string::npos ? name : name.substr(slash + 1);
}

// Every component result goes through here: the declared names, shapes and a Float32 from
// output_specs(), in any order. Outputs are then read by name, never by position.
std::map<std::string, Tensor> by_name(const TensorList& outs,
                                      const std::vector<simaai::neat::TensorSpec>& specs,
                                      const std::vector<OutputContract>& contract,
                                      const std::string& component) {
  if (outs.size() != contract.size() || specs.size() != contract.size())
    throw std::runtime_error(component + ": " + std::to_string(outs.size()) + " outputs and " +
                             std::to_string(specs.size()) + " output specs, expected " +
                             std::to_string(contract.size()));
  std::map<std::string, Tensor> named;
  for (std::size_t i = 0; i < outs.size(); ++i) {
    const auto& dtypes = specs[i].dtypes;
    if (outs[i].dtype != simaai::neat::TensorDType::Float32 ||
        std::find(dtypes.begin(), dtypes.end(), outs[i].dtype) == dtypes.end())
      throw std::runtime_error(component + ": output '" + outs[i].route.name +
                               "' is not Float32 from output_specs()");
    named[leaf_name(outs[i].route.name)] = outs[i];
  }
  for (const auto& c : contract) {
    const auto it = named.find(c.name);
    if (it == named.end() || it->second.shape != c.shape)
      throw std::runtime_error(
          component + ": expected output '" + c.name + "' " + shape_string(c.shape) +
          (it == named.end() ? ", not found" : ", got " + shape_string(it->second.shape)));
  }
  return named;
}

std::vector<float> values(const Tensor& t) {
  std::size_t count = 1;
  for (const int64_t d : t.shape)
    count *= static_cast<std::size_t>(d);
  std::vector<float> out(count);
  if (!t.copy_dense_bytes_tight_to(reinterpret_cast<uint8_t*>(out.data()), count * sizeof(float)))
    throw std::runtime_error("cannot copy '" + t.route.name + "'");
  return out;
}

// A float32 array the CPU made, in the memory the next component's input stage reads.
Tensor cpu_tensor(const std::vector<float>& data, std::vector<int64_t> shape) {
  return Tensor::from_vector(data, std::move(shape), simaai::neat::TensorMemory::EV74);
}

// performance.py's prompt_arrays: (x, y) source pixels scaled to the 1024x1024 input, shifted to
// pixel centres and normalized to [-1, 1]; unused slots are padding.
TensorList prompt(const std::optional<cv::Point2f>& click, int width, int height) {
  std::vector<float> coords(kPromptPoints * 2, 0.0f);
  std::vector<float> types(kPromptPoints * kPointTypes, 0.0f);
  for (int slot = 0; slot < kPromptPoints; ++slot)
    types[static_cast<std::size_t>(slot) * kPointTypes] = 1.0f;
  if (click) {
    coords[0] = (click->x * kImageSize / width + 0.5f) / kImageSize * 2 - 1;
    coords[1] = (click->y * kImageSize / height + 0.5f) / kImageSize * 2 - 1;
    types[0] = 0.0f;
    types[kForeground] = 1.0f;
  }
  return {cpu_tensor(coords, {1, 1, kPromptPoints, 2}),
          cpu_tensor(types, {1, 1, kPromptPoints, kPointTypes})};
}

// The prompted frame's memory and pointer, then the latest six memories and fifteen pointers,
// newest first.
struct MemoryBank {
  std::vector<float> prompted_memory, prompted_pointer;
  std::deque<std::vector<float>> memories, pointers;

  void add(std::vector<float> memory, std::vector<float> pointer) {
    if (prompted_memory.empty()) {
      prompted_memory = std::move(memory);
      prompted_pointer = std::move(pointer);
      return;
    }
    memories.push_front(std::move(memory));
    pointers.push_front(std::move(pointer));
    if (memories.size() > kMemorySlots - 1)
      memories.pop_back();
    if (pointers.size() > kObjectPointers - 1)
      pointers.pop_back();
  }

  // The memory attention's memories, memory_mask, object_pointers and object_pointer_mask; an
  // unused slot stays zero with a mask of 0.
  TensorList inputs() const {
    std::vector<float> mem(static_cast<std::size_t>(kMemorySlots) * kMemoryTokens * kMemoryDim, 0);
    std::vector<float> mem_mask(kMemorySlots, 0), ptr(kObjectPointers * kHidden, 0),
        ptr_mask(kObjectPointers, 0);
    std::vector<const std::vector<float>*> slots = {&prompted_memory};
    for (const auto& m : memories)
      slots.push_back(&m);
    for (std::size_t i = 0; i < slots.size(); ++i) {
      std::copy(slots[i]->begin(), slots[i]->end(), mem.begin() + i * kMemoryTokens * kMemoryDim);
      mem_mask[i] = 1;
    }
    std::vector<const std::vector<float>*> kept = {&prompted_pointer};
    for (const auto& p : pointers)
      kept.push_back(&p);
    for (std::size_t i = 0; i < kept.size(); ++i) {
      std::copy(kept[i]->begin(), kept[i]->end(), ptr.begin() + i * kHidden);
      ptr_mask[i] = 1;
    }
    return {cpu_tensor(mem, {1, kMemorySlots * kMemoryTokens, kMemoryDim}),
            cpu_tensor(mem_mask, {1, kMemorySlots}), cpu_tensor(ptr, {1, kObjectPointers, kHidden}),
            cpu_tensor(ptr_mask, {1, kObjectPointers})};
  }
};

struct Components {
  Model *encoder, *attention, *decoder, *memory_encoder;
};

struct Runners {
  Model::Runner *attention, *decoder, *memory_encoder;
};

struct Frame {
  std::vector<float> mask; // [256,256] chosen mask logits
  float object_score = 0.0f;
};

// One frame of performance.py's Tracker.track: memory attention after the prompted frame, the
// decoder, the mask choice and object gate, then the memory encoder on the upsampled mask.
Frame track(const Components& models, Model::Runner& encoder, const Runners& runners,
            MemoryBank& bank, const cv::Mat& rgb, const std::optional<cv::Point2f>& click) {
  const Tensor frame = Tensor::from_cv_mat(rgb, simaai::neat::ImageSpec::PixelFormat::RGB,
                                           simaai::neat::TensorMemory::EV74);
  auto encoded = by_name(encoder.run({frame}, kTimeoutMs), models.encoder->output_specs(),
                         kEncoderContract, "image_encoder");
  Tensor embeddings = encoded["image_embeddings"];
  Tensor conditioned = embeddings;
  if (!click) {
    TensorList in = {embeddings};
    for (const Tensor& t : bank.inputs())
      in.push_back(t);
    conditioned = by_name(runners.attention->run(in, kTimeoutMs), models.attention->output_specs(),
                          kAttentionContract, "memory_attention")["conditioned_embeddings"];
  }
  TensorList decoder_in = {conditioned, encoded["high_res_features_0"],
                           encoded["high_res_features_1"]};
  for (const Tensor& t : prompt(click, rgb.cols, rgb.rows))
    decoder_in.push_back(t);
  Frame out;
  std::vector<float> pointer;
  {
    auto decoded = by_name(runners.decoder->run(decoder_in, kTimeoutMs),
                           models.decoder->output_specs(), kDecoderContract, "mask_decoder");
    const auto masks = values(decoded["mask_logits"]);
    const auto iou = values(decoded["iou_scores"]);
    const auto pointers = values(decoded["object_pointers"]);
    out.object_score = values(decoded["object_score_logits"])[0];
    const int best =
        1 + static_cast<int>(std::max_element(iou.begin() + 1, iou.end()) - (iou.begin() + 1));
    out.mask.resize(static_cast<std::size_t>(kMaskSize) * kMaskSize);
    for (std::size_t p = 0; p < out.mask.size(); ++p)
      out.mask[p] = out.object_score > 0 ? masks[p * kMasks + best] : kNoObjectLogit;
    pointer.assign(pointers.begin() + best * kHidden, pointers.begin() + (best + 1) * kHidden);
  } // the decoder's output buffers go back before the memory encoder runs
  cv::Mat up;
  cv::resize(cv::Mat(kMaskSize, kMaskSize, CV_32F, out.mask.data()), up,
             cv::Size(kImageSize, kImageSize), 0, 0, cv::INTER_LINEAR);
  if (click) {
    cv::threshold(up, up, 0.0, 1.0, cv::THRESH_BINARY);
  } else {
    cv::exp(-up, up);
    up = 1.0 / (1.0 + up);
  }
  std::vector<float> remembered(up.begin<float>(), up.end<float>());
  const auto memory =
      by_name(runners.memory_encoder->run(
                  {embeddings, cpu_tensor(remembered, {1, kImageSize, kImageSize, 1})}, kTimeoutMs),
              models.memory_encoder->output_specs(), kMemoryEncoderContract, "memory_encoder");
  bank.add(values(memory.at("memory")), std::move(pointer));
  return out;
}

// The README's postprocessing: the 256x256 logits resized bilinearly to the image, above 0.
cv::Mat image_mask(const std::vector<float>& logits, int width, int height) {
  cv::Mat up;
  cv::resize(cv::Mat(kMaskSize, kMaskSize, CV_32F, const_cast<float*>(logits.data())), up,
             cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
  return up > 0;
}

double mask_iou(const cv::Mat& a, const cv::Mat& b) {
  const double inter = cv::countNonZero(a & b), uni = cv::countNonZero(a | b);
  return uni > 0 ? inter / uni : 0.0;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double diff = a.size() == b.size() ? 0.0 : INFINITY;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double d = std::abs(static_cast<double>(a[i]) - b[i]);
    diff = std::isnan(d) ? INFINITY : std::max(diff, d);
  }
  return diff;
}

cv::Mat shifted(const cv::Mat& image, int dx, int border) {
  cv::Mat out;
  const cv::Mat m = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, 0);
  cv::warpAffine(image, out, m, image.size(), cv::INTER_NEAREST, border);
  return out;
}

std::string component_path(const char* var, const char* component, int argc, char** argv) {
  std::string path;
  if (const char* env = std::getenv(var); env && *env)
    path = env;
  std::string arg;
  if (sima_test::get_arg(argc, argv, std::string("--") + component, arg))
    path = arg;
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec) || fs::file_size(path, ec) == 0)
    throw std::runtime_error(
        std::string("EdgeTAM ") + component + " MPK is missing or empty: '" + path + "'. Set " +
        var + " (or pass --" + component + ") to the edgetam_w16a16_w8a16_w16a16_w8a8_" +
        component +
        "_mpk.tar.gz from 'sima-cli models download --id edgetam --variant "
        "w16a16_w8a16_w16a16_w8a8', or run scripts/ci/prepare_model_browser_fixture.py --id "
        "edgetam --variant w16a16_w8a16_w16a16_w8a8 --component image_encoder --component "
        "memory_attention --component mask_decoder --component memory_encoder --output <dir>");
  return path;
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
    if (!simaai::neat::element_exists("neatkernelrunner") ||
        !simaai::neat::element_exists("neatprocessmla")) {
      return fail_test("missing SimaAI plugins");
    }
    std::map<std::string, std::string> paths;
    try {
      paths["image_encoder"] =
          component_path("SIMA_EDGETAM_IMAGE_ENCODER_TAR", "image_encoder", argc, argv);
      paths["memory_attention"] =
          component_path("SIMA_EDGETAM_MEMORY_ATTENTION_TAR", "memory_attention", argc, argv);
      paths["mask_decoder"] =
          component_path("SIMA_EDGETAM_MASK_DECODER_TAR", "mask_decoder", argc, argv);
      paths["memory_encoder"] =
          component_path("SIMA_EDGETAM_MEMORY_ENCODER_TAR", "memory_encoder", argc, argv);
    } catch (const std::exception& e) {
      return fail_test(e.what());
    }
    for (const auto& [component, path] : paths)
      std::cout << "[MODEL] edgetam " << component << " " << path << "\n";

    // performance.py's options: the image encoder's EV74 output stage writes memory the others
    // read; the decoder's A65 input stage reads the memory attention's CPU-written output.
    Model::Options image_opt;
    image_opt.preprocess.kind = simaai::neat::InputKind::Image;
    image_opt.preprocess.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.resize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.resize.mode = simaai::neat::ResizeMode::Stretch;
    image_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
    image_opt.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
    image_opt.processcvu.post_run_target = "EV74";
    Model::Options tensor_opt;
    tensor_opt.preprocess.kind = simaai::neat::InputKind::Tensor;
    tensor_opt.preprocess.resize.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.color_convert.enable = simaai::neat::AutoFlag::Off;
    tensor_opt.preprocess.normalize.enable = simaai::neat::AutoFlag::Off;
    Model::Options decoder_opt = tensor_opt;
    decoder_opt.processcvu.pre_run_target = "A65";

    Model encoder(paths["image_encoder"], image_opt);
    Model attention(paths["memory_attention"], tensor_opt);
    Model decoder(paths["mask_decoder"], decoder_opt);
    Model memory_encoder(paths["memory_encoder"], tensor_opt);
    const Components models{&encoder, &attention, &decoder, &memory_encoder};
    check(encoder.input_specs().size() == 1 && attention.input_specs().size() == 5 &&
              decoder.input_specs().size() == 5 && memory_encoder.input_specs().size() == 2,
          "input counts are 1, 5, 5 and 2");

    // Downstream runners are built from zero inputs of their shapes and shared by both streams.
    const std::vector<float> zero_embeddings(64 * 64 * 256, 0.0f);
    MemoryBank seed;
    seed.add(std::vector<float>(kMemoryTokens * kMemoryDim, 0.0f), std::vector<float>(kHidden, 0));
    TensorList attention_in = {cpu_tensor(zero_embeddings, {1, 64, 64, 256})};
    for (const Tensor& t : seed.inputs())
      attention_in.push_back(t);
    TensorList decoder_in = {cpu_tensor(zero_embeddings, {1, 64, 64, 256}),
                             cpu_tensor(std::vector<float>(256 * 256 * 32, 0), {1, 256, 256, 32}),
                             cpu_tensor(std::vector<float>(128 * 128 * 64, 0), {1, 128, 128, 64})};
    for (const Tensor& t : prompt(std::nullopt, 1, 1))
      decoder_in.push_back(t);
    auto attention_runner = attention.build(attention_in);
    auto decoder_runner = decoder.build(decoder_in);
    auto memory_runner =
        memory_encoder.build(TensorList{cpu_tensor(zero_embeddings, {1, 64, 64, 256}),
                                        cpu_tensor(std::vector<float>(kImageSize * kImageSize, 0),
                                                   {1, kImageSize, kImageSize, 1})});
    const Runners runners{&attention_runner, &decoder_runner, &memory_runner};

    std::vector<cv::Mat> images;
    for (const Stream& s : kStreams) {
      const fs::path path = sima_test::test_shared_asset_path(s.image);
      cv::Mat rgb = cv::imread(path.string(), cv::IMREAD_COLOR);
      if (rgb.empty())
        throw std::runtime_error("cannot read image " + path.string());
      cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
      images.push_back(std::move(rgb));
    }
    // The two images differ in size and share one image encoder runner.
    auto encoder_runner = encoder.build(TensorList{Tensor::from_cv_mat(
        images[0], simaai::neat::ImageSpec::PixelFormat::RGB, simaai::neat::TensorMemory::EV74)});

    // Each stream alone: the click, then the shifted frames.
    std::vector<std::vector<std::vector<float>>> solo(std::size(kStreams));
    for (std::size_t i = 0; i < std::size(kStreams); ++i) {
      const Stream& s = kStreams[i];
      const cv::Mat& rgb = images[i];
      MemoryBank bank;
      const Frame first =
          track(models, encoder_runner, runners, bank, rgb, cv::Point2f(s.click_x, s.click_y));
      const cv::Mat mask = image_mask(first.mask, rgb.cols, rgb.rows);
      const cv::Rect box(s.box[0], s.box[1], s.box[2] - s.box[0], s.box[3] - s.box[1]);
      const double inside = cv::countNonZero(mask(box));
      const double precision = inside / std::max(1, cv::countNonZero(mask));
      const double fill = inside / box.area();
      check(first.object_score > 0, std::string(s.label) + ": the clicked object is present",
            "object score " + std::to_string(first.object_score));
      check(precision >= s.min_precision && fill >= s.min_fill,
            std::string(s.label) + ": the mask lies inside the labelled box and fills part of it",
            "precision " + std::to_string(precision) + " (min " + std::to_string(s.min_precision) +
                "), fill " + std::to_string(fill) + " (min " + std::to_string(s.min_fill) + ")");
      solo[i].push_back(first.mask);
      double worst_iou = 1.0;
      float worst_score = INFINITY;
      for (const int dx : kShifts) {
        const Frame f = track(models, encoder_runner, runners, bank,
                              shifted(rgb, dx, cv::BORDER_REPLICATE), std::nullopt);
        worst_iou = std::min(worst_iou, mask_iou(image_mask(f.mask, rgb.cols, rgb.rows),
                                                 shifted(mask, dx, cv::BORDER_CONSTANT)));
        worst_score = std::min(worst_score, f.object_score);
        solo[i].push_back(f.mask);
      }
      check(worst_score > 0 && worst_iou >= kMinTrackedIou,
            std::string(s.label) + ": the mask follows the object through " +
                std::to_string(kShifts.size()) + " shifted frames",
            "lowest IoU " + std::to_string(worst_iou) + " (min " + std::to_string(kMinTrackedIou) +
                "), lowest object score " + std::to_string(worst_score));
    }

    // Both streams interleaved frame by frame on the same downstream runners, one bank each:
    // every result must match the stream's result alone.
    {
      std::vector<MemoryBank> banks(std::size(kStreams));
      std::vector<double> diff(std::size(kStreams), 0.0);
      for (std::size_t frame = 0; frame <= kShifts.size(); ++frame)
        for (std::size_t i = 0; i < std::size(kStreams); ++i) {
          const Stream& s = kStreams[i];
          const Frame f = frame == 0
                              ? track(models, encoder_runner, runners, banks[i], images[i],
                                      cv::Point2f(s.click_x, s.click_y))
                              : track(models, encoder_runner, runners, banks[i],
                                      shifted(images[i], kShifts[frame - 1], cv::BORDER_REPLICATE),
                                      std::nullopt);
          diff[i] = std::max(diff[i], max_abs_diff(f.mask, solo[i][frame]));
        }
      check(diff[0] <= kTolerance && diff[1] <= kTolerance,
            "interleaved streams match each stream alone",
            "max diff " + std::to_string(diff[0]) + " and " + std::to_string(diff[1]));
    }

    // The two high-resolution feature maps swapped on the five-input decoder are refused for
    // their size, and the decoder runs a valid input afterwards.
    {
      auto encoded =
          by_name(encoder_runner.run(
                      {Tensor::from_cv_mat(images[0], simaai::neat::ImageSpec::PixelFormat::RGB,
                                           simaai::neat::TensorMemory::EV74)},
                      kTimeoutMs),
                  encoder.output_specs(), kEncoderContract, "image_encoder");
      TensorList swapped = {encoded["image_embeddings"], encoded["high_res_features_1"],
                            encoded["high_res_features_0"]};
      for (const Tensor& t : prompt(std::nullopt, 1, 1))
        swapped.push_back(t);
      std::string what;
      try {
        (void)decoder_runner.run(swapped, kTimeoutMs);
      } catch (const std::exception& e) {
        what = e.what();
      }
      const char* reason = "input depth 64 exceeds configured capacity 32";
      check(what.find(reason) != std::string::npos,
            std::string("swapped high-resolution features are refused for '") + reason + "'",
            what.empty() ? "accepted" : what);
      bool valid = false;
      try {
        (void)by_name(decoder_runner.run(decoder_in, kTimeoutMs), decoder.output_specs(),
                      kDecoderContract, "mask_decoder");
        valid = true;
      } catch (const std::exception& e) {
        what = e.what();
      }
      check(valid, "the decoder runs a valid input after the refusal", valid ? "" : what);
    }

    encoder_runner.close();
    memory_runner.close();
    decoder_runner.close();
    attention_runner.close();

    if (failures > 0) {
      std::cerr << "[FAIL] edgetam_tracking_test: " << failures << " check(s) failed\n";
      return 1;
    }
    std::cout << "[OK] edgetam_tracking_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
#endif
}
