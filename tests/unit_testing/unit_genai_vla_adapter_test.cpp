#include "fake_llima_action_model.h"

#include "genai/VisionLanguageActionModel.h"
#include "genai/internal/VisionLanguageActionNodeFactory.h"
#include "graph/nodes/StageNode.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Checks Core's VisionLanguageActionModel against a fake LLiMa engine: images, state and the
// returned actions cross the boundary without copies, and request errors are reported.
namespace {

namespace fs = std::filesystem;
using namespace simaai::neat;
using namespace simaai::neat::genai;

template <typename Error>
void require_throws(const std::function<void()>& fn, const std::string& expected) {
  try {
    fn();
  } catch (const Error& e) {
    require_contains(e.what(), expected, "unexpected error");
    return;
  }
  throw std::runtime_error("expected error containing: " + expected);
}

Tensor rgb_view(const cv::Mat& mat) {
  return Tensor::from_cv_mat_view(mat, ImageSpec::PixelFormat::RGB);
}

Tensor floats(const std::vector<float>& values) {
  return Tensor::from_vector(values, {static_cast<std::int64_t>(values.size())}, TensorMemory::CPU);
}

Tensor ids(const std::vector<std::int32_t>& values) {
  return Tensor::from_vector(values, {static_cast<std::int64_t>(values.size())}, TensorMemory::CPU);
}

void model_run_checks(VisionLanguageActionModel& model) {
  auto& engine = fake_llima::engine();
  cv::Mat camera(48, 64, CV_8UC3, cv::Scalar(10, 20, 30));
  cv::Mat wide(40, 100, CV_8UC3, cv::Scalar(1, 2, 3));
  const cv::Mat roi = wide(cv::Rect(10, 5, 32, 24));
  const Tensor state = floats({0.5F, -1.0F, 2.0F});

  ActionRequest request;
  request.images = ImageList({rgb_view(camera), Tensor{}, rgb_view(roi)});
  request.state = {state};
  request.instruction = "pick up the cube";
  request.noise = {floats(std::vector<float>(6, 0.25F))};
  const ActionResult result = model.run(request);

  const auto& seen = engine.seen;
  require(seen.image_data.size() == 3U, "every camera must reach the engine");
  require(seen.image_data[0] == camera.data, "a camera image must be read in place");
  require(seen.image_data[1] == nullptr && seen.image_rows[1] == 0,
          "an empty Tensor must reach the engine as an absent camera");
  require(seen.image_data[2] == roi.data && seen.image_steps[2] == wide.step[0] &&
              seen.image_cols[2] == 32,
          "a strided image view must keep its row stride");
  require(seen.state_data == state.data_ptr<float>(), "one state tensor must be read in place");
  require(seen.state == std::vector<float>({0.5F, -1.0F, 2.0F}), "state values mismatch");
  require(seen.instruction == "pick up the cube" && seen.tokens.empty() && !seen.model_coordinates,
          "instruction request mismatch");
  require(seen.noise == std::vector<float>(6, 0.25F), "noise values mismatch");

  require(result.actions.size() == 1U, "actions must be one tensor");
  const Tensor& actions = result.actions.front();
  require(actions.dtype == TensorDType::Float32 &&
              actions.shape == std::vector<std::int64_t>({2, 3}),
          "actions must be Float32 [horizon, action_dim]");
  require(actions.data_ptr<float>() == engine.returned_actions,
          "actions must alias the engine's buffer");
  require(actions.data_ptr<float>()[5] == 5.0F, "action values mismatch");

  // Several state tensors are joined in list order; tokens go with model coordinates.
  request.state = {floats({1.0F}), floats({2.0F, 3.0F})};
  request.tokens = {ids({5, 0, 7})};
  request.model_coordinates = true;
  (void)model.run(request);
  require(seen.state == std::vector<float>({1.0F, 2.0F, 3.0F}), "joined state mismatch");
  require(seen.tokens == std::vector<std::uint32_t>({5, 0, 7}) && seen.model_coordinates,
          "token request mismatch");

  request.model_coordinates = false;
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "tokens requires model_coordinates");
  request.model_coordinates = true;
  request.tokens = {ids({-1})};
  require_throws<std::invalid_argument>([&] { (void)model.run(request); }, "negative token ID");
  request.tokens = {};
  request.state = {ids({1})};
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "state tensors must have Float32 dtype");
  request.state = {state};
  request.images = ImageList({Tensor::from_cv_mat_view(camera, ImageSpec::PixelFormat::BGR)});
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "must declare RGB image semantics");

  request.images = ImageList({rgb_view(camera)});
  engine.non_finite = "non-finite action at step 3";
  try {
    (void)model.run(request);
    throw std::logic_error("non-finite actions must fail the request");
  } catch (const std::invalid_argument&) {
    throw std::logic_error("non-finite actions are a runtime error, not a request error");
  } catch (const std::runtime_error& e) {
    require_contains(e.what(), "non-finite action at step 3", "non-finite message lost");
  }
  engine.non_finite.reset();

  model.clear_caches();
  require(engine.clear_count == 1, "clear_caches must reach the engine");
}

// The node emits each output as a one-tensor TensorSet sample.
const Tensor& only_tensor(const Sample& sample) {
  require(sample.kind == SampleKind::TensorSet && sample.tensors.size() == 1U,
          "expected a one-tensor TensorSet sample");
  return sample.tensors.front();
}

void graph_node_checks(std::shared_ptr<VisionLanguageActionModel> model) {
  auto node = std::dynamic_pointer_cast<graph::nodes::StageNode>(
      genai::nodes::VisionLanguageAction(std::move(model)));
  require(node != nullptr, "the node must be a StageNode");
  auto executor = node->factory()();
  graph::StagePorts ports;
  ports.in = {{"images", 0}, {"state", 1}, {"instruction", 2}};
  ports.out = {{"actions", 0}, {"error", 1}};
  executor->set_ports(ports);

  std::vector<graph::StageOutMsg> out;
  Sample state_sample = make_tensor_sample("state", floats({0.1F, 0.2F, 0.3F}));
  state_sample.frame_id = 41;
  executor->on_input(graph::StageMsg{1, state_sample}, out);
  require(out.size() == 1U && out.front().out_port == 1 &&
              only_tensor(out.front().sample).to_text().find("before any images") !=
                  std::string::npos,
          "state before images must report an error");

  cv::Mat camera(8, 8, CV_8UC3, cv::Scalar(7, 7, 7));
  out.clear();
  executor->on_input(graph::StageMsg{0, make_tensor_sample("images", rgb_view(camera))}, out);
  executor->on_input(
      graph::StageMsg{2, make_tensor_sample("instruction", Tensor::from_text("stack blocks"))},
      out);
  require(out.empty(), "images and instruction only update the latest inputs");
  executor->on_input(graph::StageMsg{1, state_sample}, out);
  require(out.size() == 1U && out.front().out_port == 0, "state must emit actions");
  require(out.front().sample.frame_id == 41, "actions must carry the state frame");
  require(only_tensor(out.front().sample).shape == std::vector<std::int64_t>({2, 3}),
          "actions tensor shape mismatch");
  const auto& seen = fake_llima::engine().seen;
  require(seen.image_data.size() == 1U && seen.image_data[0] == camera.data,
          "the node must pass the latest image without a copy");
  require(seen.instruction == "stack blocks", "the node must pass the latest instruction");
}

} // namespace

RUN_TEST("unit_genai_vla_adapter_test", ([] {
           const fs::path root =
               fs::temp_directory_path() /
               ("neat_genai_vla_adapter_" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
           fs::create_directories(root / "devkit");
           fs::create_directories(root / "elf_files");
           std::ofstream(root / "devkit" / "vla_config.json") << R"({"family": "test"})";
           struct Cleanup {
             fs::path path;
             ~Cleanup() {
               std::error_code ec;
               fs::remove_all(path, ec);
             }
           } cleanup{root};

           auto model = std::make_shared<VisionLanguageActionModel>(root);
           require(model->model_id() == root.filename().string(), "model_id mismatch");
           model_run_checks(*model);
           graph_node_checks(model);
         }));
