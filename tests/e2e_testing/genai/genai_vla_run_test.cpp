#include "genai/GraphFragments.h"
#include "genai/VisionLanguageActionModel.h"
#include "genai_test_utils.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/TensorCore.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// Runs a compiled vision-language-action model through the public C++ API and the Graph
// fragment, with images in CPU memory (copied once to the EV74) and in EV74 memory. Fixed noise
// makes the direct runs comparable: CPU and EV74 images must return the same actions. The
// fragment has no noise input, so the model samples its own noise there and only the action shape
// is compared.
// Model fixture (a deployed VLA model directory):
//   export LLIMA_MODELS_PATH=/media/nvme/llima/models
//   export SIMA_TEST_LLIMA_VLA_MODEL=<model directory name>
namespace fs = std::filesystem;
using namespace simaai::neat;
using namespace simaai::neat::genai;

namespace {

constexpr const char* kModelEnv = "SIMA_TEST_LLIMA_VLA_MODEL";
constexpr const char* kInstruction = "pick up the cube";

nlohmann::json read_json(const fs::path& path) {
  std::ifstream in(path);
  require(static_cast<bool>(in), "missing " + path.string());
  return nlohmann::json::parse(in);
}

struct Inputs {
  std::vector<cv::Mat> cameras;
  std::vector<float> state;
  std::vector<float> noise;
  std::int64_t head_horizon = 0; // Action tokens the head computes: the noise rows.
  std::int64_t horizon = 0;      // Actions returned to the caller.
  std::int64_t action_size = 0;  // Real action width returned to the caller.
};

// Synthetic inputs sized from the model's policy contract.
Inputs make_inputs(const fs::path& model_dir) {
  const auto contract = read_json(model_dir / "devkit" / "policy_contract.json");
  const auto config = read_json(model_dir / "devkit" / "vla_config.json");
  Inputs inputs;
  auto cameras = contract.at("cameras");
  std::sort(cameras.begin(), cameras.end(), [](const auto& a, const auto& b) {
    return a.at("order").template get<int>() < b.at("order").template get<int>();
  });
  for (std::size_t i = 0; i < cameras.size(); ++i) {
    cv::Mat image(cameras[i].at("height").get<int>(), cameras[i].at("width").get<int>(), CV_8UC3);
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(255));
    inputs.cameras.push_back(image);
  }
  inputs.state.assign(contract.at("state").at("size").get<std::size_t>(), 0.1F);
  inputs.horizon = contract.at("actions").at("horizon").get<std::int64_t>();
  inputs.action_size = contract.at("actions").at("size").get<std::int64_t>();
  inputs.head_horizon = config.at("head").at("horizon").get<std::int64_t>();
  // Noise spans the head's padded action lanes, not the real action width.
  const auto lanes = config.at("head").at("action_lanes").get<std::size_t>();
  for (std::size_t i = 0; i < static_cast<std::size_t>(inputs.head_horizon) * lanes; ++i)
    inputs.noise.push_back(std::sin(static_cast<float>(i)));
  return inputs;
}

ActionRequest make_request(const Inputs& inputs, TensorMemory memory) {
  ActionRequest request;
  std::vector<Tensor> images;
  for (const auto& camera : inputs.cameras) {
    images.push_back(memory == TensorMemory::CPU
                         ? Tensor::from_cv_mat_view(camera, ImageSpec::PixelFormat::RGB)
                         : Tensor::from_cv_mat(camera, ImageSpec::PixelFormat::RGB, memory));
  }
  request.images = ImageList(std::move(images));
  request.state = {Tensor::from_vector(
      inputs.state, {static_cast<std::int64_t>(inputs.state.size())}, TensorMemory::CPU)};
  request.instruction = kInstruction;
  request.noise = {Tensor::from_vector(
      inputs.noise,
      {inputs.head_horizon, static_cast<std::int64_t>(inputs.noise.size()) / inputs.head_horizon},
      TensorMemory::CPU)};
  return request;
}

std::vector<float> values(const Tensor& actions) {
  const auto count = static_cast<std::size_t>(actions.shape.at(0) * actions.shape.at(1));
  const float* data = actions.data_ptr<float>();
  return {data, data + count};
}

// Run outputs arrive as one Tensor or as a one-tensor TensorSet.
const Tensor& only_tensor(const Sample& sample) {
  if (sample.kind == SampleKind::Tensor && sample.tensor.has_value())
    return *sample.tensor;
  require(sample.kind == SampleKind::TensorSet && sample.tensors.size() == 1U,
          "expected one tensor in the output sample");
  return sample.tensors.front();
}

std::vector<float> run_graph(std::shared_ptr<VisionLanguageActionModel> model,
                             const ActionRequest& request) {
  Graph graph;
  graph.add(graphs::VisionLanguageAction(std::move(model)));
  Run run = graph.build();
  Sample images;
  images.kind = SampleKind::TensorSet;
  images.tensors = request.images.tensors();
  require(run.push("images", images), "Run::push images failed");
  require(run.push("instruction",
                   make_tensor_sample("instruction", Tensor::from_text(request.instruction))),
          "Run::push instruction failed");
  Sample state = make_tensor_sample("state", request.state.front());
  state.frame_id = 7;
  require(run.push("state", state), "Run::push state failed");
  for (int i = 0; i < 120; ++i) {
    if (auto actions = run.pull("actions", 500)) {
      require(actions->frame_id == 7, "actions must carry the state frame");
      return values(only_tensor(*actions));
    }
    if (auto error = run.pull("error", 10))
      throw std::runtime_error("VisionLanguageAction fragment error: " +
                               only_tensor(*error).to_text());
  }
  throw std::runtime_error("VisionLanguageAction fragment emitted no actions");
}

} // namespace

int main() {
  try {
    const fs::path model_dir =
        test::resolve_genai_model_dir(kModelEnv, "", "LLiMa VLA", "devkit/vla_config.json");
    auto model = std::make_shared<VisionLanguageActionModel>(model_dir);
    const Inputs inputs = make_inputs(model_dir);

    const ActionRequest cpu_request = make_request(inputs, TensorMemory::CPU);
    const ActionResult cpu = model->run(cpu_request);
    require(cpu.actions.size() == 1U, "actions must be one tensor");
    require(cpu.actions.front().shape ==
                std::vector<std::int64_t>({inputs.horizon, inputs.action_size}),
            "actions must be [contract actions.horizon, contract actions.size]");
    const auto expected = values(cpu.actions.front());
    require(std::all_of(expected.begin(), expected.end(), [](float v) { return std::isfinite(v); }),
            "actions must be finite");

    const ActionResult ev74 = model->run(make_request(inputs, TensorMemory::DSP));
    require(values(ev74.actions.front()) == expected,
            "EV74 images must give the same actions as CPU images");
    const auto graph = run_graph(model, cpu_request);
    require(graph.size() == expected.size() &&
                std::all_of(graph.begin(), graph.end(), [](float v) { return std::isfinite(v); }),
            "the Graph fragment must return finite actions of the same shape as run()");

    std::vector<double> ms;
    for (int i = 0; i < 20; ++i) {
      const auto start = std::chrono::steady_clock::now();
      (void)model->run(cpu_request);
      ms.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count());
    }
    std::sort(ms.begin(), ms.end());
    std::cout << "GENAI_VLA_RUN p50_ms=" << ms[ms.size() / 2]
              << " p90_ms=" << ms[ms.size() * 9 / 10] << " horizon=" << inputs.horizon << "\n";
    std::cout << "[OK] genai_vla_run_test passed\n";
    return 0;
  } catch (const SkipTest& e) {
    if (is_long_test_context()) {
      std::cout << "[SKIP-LONG] " << e.what() << "\n";
      return 77;
    }
    std::cerr << "[FAIL][SKIP_USED] " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
