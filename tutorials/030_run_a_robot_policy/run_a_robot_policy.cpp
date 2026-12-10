#include "neat/genai.h"

#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace genai = simaai::neat::genai;
namespace neat = simaai::neat;

struct Args {
  std::filesystem::path model;
  std::vector<std::filesystem::path> images;
  std::string instruction = "pick up the cube";
};

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      args.model = argv[++i];
    } else if (arg == "--image" && i + 1 < argc) {
      args.images.emplace_back(argv[++i]);
    } else if (arg == "--instruction" && i + 1 < argc) {
      args.instruction = argv[++i];
    } else {
      throw std::runtime_error(
          "usage: run_a_robot_policy --model <vla_model_dir> --image <image> [--image <image> ...] "
          "[--instruction <text>]");
    }
  }
  if (args.model.empty() || args.images.empty()) {
    throw std::runtime_error("missing required --model <vla_model_dir> or --image <image>");
  }
  return args;
}

struct Camera {
  int order = 0;
  int height = 0;
  int width = 0;
};

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);

    // STEP load-policy
    genai::VisionLanguageActionModel policy(args.model);

    // The policy contract names the cameras, their image size and the state size.
    cv::FileStorage contract((args.model / "devkit" / "policy_contract.json").string(),
                             cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!contract.isOpened()) {
      throw std::runtime_error("the model directory has no devkit/policy_contract.json");
    }
    std::vector<Camera> cameras;
    for (const auto& node : contract["cameras"]) {
      cameras.push_back({static_cast<int>(node["order"]), static_cast<int>(node["height"]),
                         static_cast<int>(node["width"])});
    }
    std::sort(cameras.begin(), cameras.end(),
              [](const Camera& a, const Camera& b) { return a.order < b.order; });
    const int state_size = static_cast<int>(contract["state"]["size"]);
    std::cout << "cameras=" << cameras.size() << " state_size=" << state_size << "\n";
    // END STEP

    // STEP build-request
    if (args.images.size() != cameras.size()) {
      throw std::runtime_error("pass one --image per camera: the policy reads " +
                               std::to_string(cameras.size()));
    }
    std::vector<cv::Mat> frames;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
      cv::Mat bgr = cv::imread(args.images[i].string(), cv::IMREAD_COLOR);
      if (bgr.empty()) {
        throw std::runtime_error("failed to read image: " + args.images[i].string());
      }
      cv::Mat rgb;
      cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
      cv::resize(rgb, rgb, cv::Size(cameras[i].width, cameras[i].height));
      frames.push_back(rgb);
    }

    // A robot sends its joint positions here; this tutorial holds every joint at zero.
    const std::vector<float> joints(static_cast<std::size_t>(state_size), 0.0F);

    genai::ActionRequest request;
    std::vector<neat::Tensor> images;
    for (const auto& frame : frames) {
      images.push_back(neat::Tensor::from_cv_mat_view(frame, neat::ImageSpec::PixelFormat::RGB));
    }
    request.images = genai::ImageList(std::move(images));
    request.state = {neat::Tensor::from_vector(joints, {static_cast<std::int64_t>(joints.size())},
                                               neat::TensorMemory::CPU)};
    request.instruction = args.instruction;
    // END STEP

    // STEP read-actions
    const genai::ActionResult result = policy.run(request);
    const neat::Tensor& actions = result.actions.front();
    std::cout << "actions=[" << actions.shape.at(0) << ", " << actions.shape.at(1) << "]\n";
    const float* first = actions.data_ptr<float>();
    std::cout << "first action:";
    for (std::int64_t j = 0; j < actions.shape.at(1); ++j) {
      std::cout << " " << first[j];
    }
    std::cout << "\n";
    // END STEP

    // STEP time-requests
    std::vector<double> times_ms;
    for (int i = 0; i < 10; ++i) {
      const auto start = std::chrono::steady_clock::now();
      (void)policy.run(request);
      times_ms.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    std::cout << "median_ms=" << times_ms[times_ms.size() / 2] << "\n";
    // END STEP

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
