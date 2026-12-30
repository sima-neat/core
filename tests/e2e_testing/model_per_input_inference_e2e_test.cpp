// preprocess_by_input on a compiled model with an image input and a tensor input: frames pushed as
// images give the outputs of the same frames letterboxed and scaled on the CPU.
#include "cli_utils.h"
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "model/Model.h"
#include "pipeline/Graph.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace simaai::neat;

namespace {

constexpr int kFrames = 12;
constexpr int kQueueDepth = 2;
// More than an input branch has output buffers.
constexpr int kPushedBeforeFirstPull = 4;
constexpr int kTimeoutMs = 60000;
constexpr int kPadValue = 114;
// Relative L2 distance between the outputs of the two routes, and between two different frames.
constexpr double kMaxDifference = 0.02;

using Output = std::vector<float>;

Output output_values(const TensorList& tensors) {
  Output out;
  for (const auto& tensor : tensors) {
    require(tensor.dtype == TensorDType::Float32, "the test needs a model with FP32 outputs");
    const auto bytes = tensor.copy_dense_bytes_tight();
    const auto* values = reinterpret_cast<const float*>(bytes.data());
    out.insert(out.end(), values, values + bytes.size() / sizeof(float));
  }
  return out;
}

double difference(const Output& actual, const Output& expected) {
  require(actual.size() == expected.size() && !expected.empty(), "the output sizes differ");
  double error = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    error += std::pow(static_cast<double>(actual[i]) - expected[i], 2);
    norm += std::pow(static_cast<double>(expected[i]), 2);
  }
  require(std::isfinite(error) && norm > 0.0, "an output is not finite or is all zero");
  return std::sqrt(error / norm);
}

// Two frame sizes with the width of the model input, so letterboxing adds bars and does not scale.
cv::Mat frame_pixels(int index, int width, int height, int channels) {
  cv::Mat pixels(index % 2 ? height * 3 / 4 : height * 9 / 16, width, CV_8UC(channels));
  for (int y = 0; y < pixels.rows; ++y) {
    for (int x = 0; x < width * channels; ++x)
      pixels.ptr(y)[x] =
          static_cast<std::uint8_t>(((x / (8 + index % 3)) ^ (y / 8)) * (17 + index % 4));
  }
  return pixels;
}

Tensor letterboxed_on_the_cpu(const cv::Mat& pixels, const std::vector<std::int64_t>& shape) {
  const auto height = static_cast<int>(shape[shape.size() - 3U]);
  const std::size_t row = static_cast<std::size_t>(pixels.cols * pixels.channels());
  std::vector<float> values(row * static_cast<std::size_t>(height), kPadValue / 255.0F);
  const int top = (height - pixels.rows) / 2;
  for (int y = 0; y < pixels.rows; ++y)
    std::transform(pixels.ptr(y), pixels.ptr(y) + row,
                   values.begin() + static_cast<std::ptrdiff_t>(row) * (top + y),
                   [](std::uint8_t value) { return value / 255.0F; });
  return Tensor::from_vector(values, shape);
}

Tensor tensor_input(const std::vector<std::int64_t>& shape, int frame) {
  std::size_t count = 1;
  for (const auto dim : shape)
    count *= static_cast<std::size_t>(dim);
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>((i + static_cast<std::size_t>(frame)) % 17U) / 32.0F;
  return Tensor::from_vector(values, shape);
}

void run_test(const std::string& path, const std::string& image_name) {
  Model::Options tensors_only;
  tensors_only.preprocess.kind = InputKind::Tensor;
  Model manual(path, tensors_only);
  const auto names = manual.graph().inputs();
  const auto image =
      static_cast<std::size_t>(std::find(names.begin(), names.end(), image_name) - names.begin());
  require(names.size() > 1U && image < names.size(),
          "the model needs several inputs, one of them '" + image_name + "'");
  const auto specs = manual.input_specs();
  const auto shape = specs[image].shape;
  require(shape.size() >= 3U, "the image input needs a height, a width and channels");
  const int channels = static_cast<int>(shape.back());
  const int width = static_cast<int>(shape[shape.size() - 2U]);
  const int height = static_cast<int>(shape[shape.size() - 3U]);

  Model::Options options;
  auto& entry = options.preprocess_by_input[image_name];
  entry.resize.enable = AutoFlag::On;
  entry.resize.mode = ResizeMode::Letterbox;
  entry.resize.pad_value = kPadValue;
  entry.color_convert.input_format =
      channels == 1 ? PreprocessColorFormat::GRAY8 : PreprocessColorFormat::RGB;
  Model model(path, options);

  std::vector<TensorList> images, prepared;
  for (int index = 0; index < kFrames; ++index) {
    const auto pixels = frame_pixels(index, width, height, channels);
    TensorList inputs;
    for (const auto& spec : specs)
      inputs.push_back(tensor_input(spec.shape, index));
    inputs[image] = letterboxed_on_the_cpu(pixels, shape);
    prepared.push_back(inputs);
    inputs[image] = Tensor::from_cv_mat(pixels, channels == 1 ? ImageSpec::PixelFormat::GRAY8
                                                              : ImageSpec::PixelFormat::RGB);
    images.push_back(inputs);
  }

  std::vector<Output> expected;
  {
    auto runner = manual.build(prepared.front());
    for (const auto& inputs : prepared)
      expected.push_back(output_values(runner.run(inputs, kTimeoutMs)));
    runner.close();
  }
  for (int index = 1; index < kFrames; ++index)
    require(difference(expected[index], expected[index - 1]) > kMaxDifference,
            "the frames are too similar to show a wrong output order");

  RunOptions run;
  run.preset = RunPreset::Reliable;
  run.queue_depth = kQueueDepth;
  run.overflow_policy = OverflowPolicy::Block;
  auto runner = model.build(images.front(), {}, run);
  std::atomic<int> pushed = 0;
  auto pushes = std::async(std::launch::async, [&] {
    for (int index = 0; index < kFrames; ++index) {
      Sample sample = sample_from_tensors(images[index]);
      sample.frame_id = index;
      Sample inputs;
      inputs.push_back(std::move(sample));
      require(runner.push(inputs), "push() refused frame " + std::to_string(index));
      ++pushed;
    }
  });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
  while (pushed < kPushedBeforeFirstPull && std::chrono::steady_clock::now() < deadline &&
         pushes.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready) {
  }
  std::cout << "pushed " << pushed << " frames before the first pull\n";
  double largest = 0.0;
  try {
    if (pushes.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
      pushes.get();
    require(pushed >= kPushedBeforeFirstPull,
            "push() waits for a pull after " + std::to_string(pushed) + " frames");
    for (int index = 0; index < kFrames; ++index) {
      const Sample output = runner.pull(kTimeoutMs);
      require(output.frame_id == index, "output " + std::to_string(index) + " has frame_id " +
                                            std::to_string(output.frame_id));
      const double error = difference(output_values(tensors_from_sample(output)), expected[index]);
      std::cout << "frame " << index << ": difference " << error << "\n";
      largest = std::max(largest, error);
    }
  } catch (...) {
    // Unblocks push(), which the future waits for.
    runner.close();
    throw;
  }
  if (pushes.valid())
    pushes.get();
  runner.close();
  require(largest <= kMaxDifference,
          "an image input gives another output than the same frame prepared on the CPU");
}

} // namespace

int main(int argc, char** argv) {
  try {
    gst_init_once();
    if (!element_exists("neatkernelrunner") || !element_exists("neatprocessmla"))
      return fail_test("missing SimaAI plugins");
    const char* fixture = std::getenv("SIMA_EDGETAM_MEMORY_ENCODER_TAR");
    std::string model = fixture ? fixture : "", input = "mask";
    (void)sima_test::get_arg(argc, argv, "--model", model);
    (void)sima_test::get_arg(argc, argv, "--input", input);
    if (!std::filesystem::is_regular_file(model))
      return fail_test(
          "set SIMA_EDGETAM_MEMORY_ENCODER_TAR to the memory_encoder MPK from "
          "scripts/ci/prepare_model_browser_fixture.py --id edgetam --variant "
          "w16a16_w8a16_w16a16_w8a8 --component memory_encoder --output <dir>, or pass "
          "--model <mpk.tar.gz> --input <image input name>");
    run_test(model, input);
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
  std::cout << "[OK] model_per_input_inference_e2e_test passed\n";
  return 0;
}
