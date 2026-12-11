#include "dmabuf_test_utils.h"
#include "fake_llima_action_model.h"

#include "genai/VisionLanguageActionModel.h"
#include "genai/internal/CameraPreproc.h"
#include "genai/internal/VisionLanguageActionNodeFactory.h"
#include "graph/nodes/StageNode.h"
#include "gst/GstInit.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/SimaaiGstCompat.h"
#include "pipeline/internal/TensorUtil.h"
#include "test_main.h"

#include <opencv2/core.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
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
  const Tensor state = floats({0.5F, -1.0F, 2.0F});

  // This policy has no cameras; camera frames go only to the EV74 (camera_frame_checks).
  ActionRequest request;
  request.state = {state};
  request.instruction = "pick up the cube";
  request.noise = {floats(std::vector<float>(6, 0.25F))};
  const ActionResult result = model.run(request);

  const auto& seen = engine.seen;
  require(seen.image_data.empty() && seen.prepared.empty(),
          "a policy without cameras gets no camera input");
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
  cv::Mat camera(48, 64, CV_8UC3, cv::Scalar(10, 20, 30));
  request.images = ImageList({rgb_view(camera)});
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "ActionRequest::images has 1 tensors; the model has 0");

  request.images = ImageList();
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

Tensor rows(const std::vector<float>& values, std::int64_t width) {
  return Tensor::from_vector(values, {static_cast<std::int64_t>(values.size()) / width, width},
                             TensorMemory::CPU);
}

Tensor no_rows(std::int64_t width) {
  Tensor tensor;
  tensor.dtype = TensorDType::Float32;
  tensor.shape = {0, width};
  return tensor;
}

// Executed actions reach the engine unchanged, in order and with the request's units; a policy
// without memory refuses them with the engine's own message.
void history_checks(VisionLanguageActionModel& model) {
  auto& engine = fake_llima::engine();
  ActionRequest request;
  request.state = {floats({0.5F})};
  request.instruction = "fly to the gate";

  (void)model.run(request);
  require(engine.seen.history.empty(), "an empty history must reach the engine as empty");

  engine.memory = true;
  request.model_coordinates = true;
  const ActionResult previous = model.run(request);
  request.history = previous.actions; // [horizon, action_dim], as run returned it
  (void)model.run(request);
  require(engine.seen.history_data == previous.actions.front().data_ptr<float>(),
          "one history tensor must be read in place");
  require(engine.seen.history == std::vector<float>({0, 1, 2, 3, 4, 5}) &&
              engine.seen.model_coordinates,
          "history rows or units mismatch");

  // One tensor per executed step is joined oldest first; a tensor of zero steps adds nothing.
  request.history = {rows({1, 2, 3}, 3), no_rows(3), rows({4, 5, 6}, 3)};
  (void)model.run(request);
  require(engine.seen.history == std::vector<float>({1, 2, 3, 4, 5, 6}), "joined history mismatch");
  request.history = {no_rows(3)};
  (void)model.run(request);
  require(engine.seen.history.empty(), "a history of zero steps must be empty");

  request.history = {rows({1, 2, 3}, 3), rows({1, 2, 3, 4}, 4)};
  require_throws<std::invalid_argument>(
      [&] { (void)model.run(request); },
      "ActionRequest::history tensors must have shape [steps, 3]");
  request.history = {floats({1, 2, 3})};
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "ActionRequest::history tensors must have shape");
  request.history = {
      Tensor::from_vector(std::vector<std::int32_t>{1, 2, 3}, {1, 3}, TensorMemory::CPU)};
  require_throws<std::invalid_argument>([&] { (void)model.run(request); },
                                        "ActionRequest::history tensors must have Float32 dtype");

  // A tensor without elements adds nothing to any concatenated field.
  request.history = {};
  Tensor no_state = no_rows(1);
  no_state.shape = {0};
  request.state = {floats({1.0F}), no_state, floats({2.0F, 3.0F})};
  request.noise = {no_rows(3)};
  (void)model.run(request);
  require(engine.seen.state == std::vector<float>({1.0F, 2.0F, 3.0F}),
          "an empty state tensor must add nothing");
  require(engine.seen.noise.empty(), "an empty noise tensor must leave the noise to the model");

  engine.memory = false;
  request.history = {rows({1, 2, 3}, 3)};
  try {
    (void)model.run(request);
    throw std::logic_error("a policy without memory must refuse a history");
  } catch (const std::invalid_argument& e) {
    require(std::string(e.what()) == fake_llima::kNoMemoryRefusal,
            "the engine's refusal must reach the caller unchanged");
  }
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
  // The model, not the node, checks the images against the policy's cameras.
  executor->on_input(graph::StageMsg{1, state_sample}, out);
  require(out.size() == 1U && out.front().out_port == 0,
          "state before any images runs a policy without cameras");

  require(out.front().sample.frame_id == 41, "actions must carry the state frame");
  require(only_tensor(out.front().sample).shape == std::vector<std::int64_t>({2, 3}),
          "actions tensor shape mismatch");

  out.clear();
  executor->on_input(
      graph::StageMsg{2, make_tensor_sample("instruction", Tensor::from_text("stack blocks"))},
      out);
  require(out.empty(), "an instruction only updates the latest inputs");
  executor->on_input(graph::StageMsg{1, state_sample}, out);
  require(out.size() == 1U && out.front().out_port == 0 &&
              fake_llima::engine().seen.instruction == "stack blocks",
          "the node must pass the latest instruction");

  // The latest images reach the model, which refuses them for a policy without cameras.
  cv::Mat camera(8, 8, CV_8UC3, cv::Scalar(7, 7, 7));
  out.clear();
  executor->on_input(graph::StageMsg{0, make_tensor_sample("images", rgb_view(camera))}, out);
  require(out.empty(), "images only update the latest inputs");
  executor->on_input(graph::StageMsg{1, state_sample}, out);
  require(out.size() == 1U && out.front().out_port == 1 &&
              only_tensor(out.front().sample).to_text().find("images has 1 tensors") !=
                  std::string::npos,
          "the node must pass the latest images");
}

simaai::llima::CameraInput camera_input(std::uint32_t source_height, std::uint32_t source_width) {
  simaai::llima::CameraInput input;
  input.key = "observation.images.wrist";
  input.shape = {224, 224, 3};
  input.bytes = 224 * 224 * 3 * 2;
  input.source_height = source_height;
  input.source_width = source_width;
  return input;
}

simaai::llima::CameraStep bilinear_step() {
  simaai::llima::CameraStep step;
  step.sampler = simaai::llima::CameraStep::Sampler::BilinearFp32;
  step.source = {0, 0, 224, 224};
  step.destination = {0, 0, 224, 224};
  step.height = step.width = 224;
  step.rescale_divisor = 255.0F;
  step.mean = std::array{0.5F, 0.5F, 0.5F};
  step.divisor = std::array{0.5F, 0.5F, 0.5F};
  return step;
}

// A frame in a dma-buf. Its CPU mappings are counted and read `pixels`.
struct DmaBufFrame {
  Tensor tensor;
  std::shared_ptr<int> maps = std::make_shared<int>(0);
};

DmaBufFrame dmabuf_frame(std::vector<std::uint8_t>& pixels, int height, int width,
                         std::uint64_t target_flags) {
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(pixels.size());
  std::shared_ptr<GstSample> sample(gst_sample_new(buffer, nullptr, nullptr, nullptr),
                                    gst_sample_unref);
  gst_buffer_unref(buffer);
  DmaBufFrame frame;
  frame.tensor.dtype = TensorDType::UInt8;
  frame.tensor.layout = TensorLayout::HWC;
  frame.tensor.shape = {height, width, 3};
  frame.tensor.strides_bytes = {width * 3, 3, 1};
  frame.tensor.device = {DeviceType::CPU, 0};
  ImageSpec image;
  image.format = ImageSpec::PixelFormat::RGB;
  frame.tensor.semantic.image = image;
  frame.tensor.storage = pipeline_internal::make_gst_sample_storage(sample.get());
  frame.tensor.storage->sima_mem_target_flags = target_flags;
  frame.tensor.storage->map_fn = [maps = frame.maps, &pixels](MapMode) {
    ++*maps;
    Mapping mapping;
    mapping.data = pixels.data();
    mapping.size_bytes = pixels.size();
    return mapping;
  };
  return frame;
}

// A frame in the first of two dma-buf memories, each tagged with its own target. The storage
// carries the union of both targets, as for a buffer read from a pipeline.
DmaBufFrame two_memory_frame(std::vector<std::uint8_t>& pixels, int height, int width,
                             std::uint64_t image_target, std::uint64_t sibling_target) {
  auto frame = dmabuf_frame(pixels, height, width, image_target | sibling_target);
  auto* sample = static_cast<GstSample*>(frame.tensor.storage->holder.get());
  GstBuffer* buffer = gst_sample_get_buffer(sample);
  GstBuffer* sibling = sima_test::make_bookkeeping_dmabuf(pixels.size());
  gst_buffer_append_memory(buffer, gst_buffer_get_memory(sibling, 0U));
  gst_buffer_unref(sibling);
  GST_MINI_OBJECT_FLAG_SET(gst_buffer_peek_memory(buffer, 0U), image_target);
  GST_MINI_OBJECT_FLAG_SET(gst_buffer_peek_memory(buffer, 1U), sibling_target);
  frame.tensor.route.memory_index = 0;
  return frame;
}

// Each kind of camera frame reaches the EV74 with at most one copy, and a frame the EV74 reads in
// place is never mapped for the CPU.
void camera_frame_checks() {
  gst_init_once();
  using genai::internal::copy_camera_frame;
  using genai::internal::inspect_camera_frame;
  constexpr int height = 6, width = 4;
  std::vector<std::uint8_t> pixels(height * width * 3);
  for (std::size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = static_cast<std::uint8_t>(i * 7 + 1);
  const auto copied = [&](const Tensor& frame, const cv::Mat& expected) {
    auto buffer = Tensor::from_vector(std::vector<std::uint8_t>(pixels.size(), 0),
                                      {height, width, 3}, TensorMemory::CPU);
    copy_camera_frame(frame, buffer);
    const auto view = buffer.map_read();
    return std::memcmp(view.data, expected.data, pixels.size()) == 0;
  };

  // A CPU frame, dense or a strided view, is copied once into the camera's buffer.
  cv::Mat dense(height, width, CV_8UC3, pixels.data());
  auto frame = inspect_camera_frame(rgb_view(dense));
  require(frame.height == height && frame.width == width && !frame.in_place,
          "a CPU frame is copied to the EV74");
  require(copied(rgb_view(dense), dense), "a CPU frame's pixels reach the camera's buffer");
  cv::Mat wide(height, width + 2, CV_8UC3, cv::Scalar(9, 8, 7));
  dense.copyTo(wide(cv::Rect(1, 0, width, height)));
  const cv::Mat strided = wide(cv::Rect(1, 0, width, height));
  require(!inspect_camera_frame(rgb_view(strided)).in_place && copied(rgb_view(strided), dense),
          "a strided CPU view is packed into the camera's buffer");

  // A dma-buf tagged for the EV74 is read in place, and checking it maps nothing.
  auto ev74 = dmabuf_frame(pixels, height, width, GST_SIMAAI_MEMORY_TARGET_EV74);
  frame = inspect_camera_frame(ev74.tensor);
  require(frame.in_place && frame.height == height && frame.width == width && *ev74.maps == 0,
          "an EV74 frame is read in place without a CPU mapping");

  // A dma-buf the EV74 cannot reach, in MLA memory or of unknown origin, is copied once. The
  // memories of these single-memory frames carry no target: the storage's target describes them,
  // as for a driver dma-buf (the EV74 case above too).
  for (const std::uint64_t flags :
       {std::uint64_t(GST_SIMAAI_MEMORY_TARGET_DMS0), std::uint64_t(0)}) {
    auto elsewhere = dmabuf_frame(pixels, height, width, flags);
    require(!inspect_camera_frame(elsewhere.tensor).in_place && *elsewhere.maps == 0,
            "a dma-buf outside the EV74's memory is not pushed in place");
    require(copied(elsewhere.tensor, dense) && *elsewhere.maps == 1,
            "a dma-buf outside the EV74's memory is copied once");
  }

  // With two memories, the image memory's own target decides, not its sibling's.
  constexpr auto ev74_target = std::uint64_t(GST_SIMAAI_MEMORY_TARGET_EV74);
  constexpr auto mla_target = std::uint64_t(GST_SIMAAI_MEMORY_TARGET_DMS0);
  auto beside_ev74 = two_memory_frame(pixels, height, width, mla_target, ev74_target);
  require(!inspect_camera_frame(beside_ev74.tensor).in_place && *beside_ev74.maps == 0,
          "an MLA image memory beside an EV74 memory is not pushed in place");
  auto beside_mla = two_memory_frame(pixels, height, width, ev74_target, mla_target);
  require(inspect_camera_frame(beside_mla.tensor).in_place && *beside_mla.maps == 0,
          "an EV74 image memory beside an MLA memory is read in place");

  // A frame that is not an RGB image is refused before anything is mapped.
  auto bgr = dmabuf_frame(pixels, height, width, GST_SIMAAI_MEMORY_TARGET_EV74);
  bgr.tensor.semantic.image->format = ImageSpec::PixelFormat::BGR;
  require_throws<std::invalid_argument>([&] { inspect_camera_frame(bgr.tensor); },
                                        "RGB image semantics");
  require(*bgr.maps == 0, "an invalid frame is not mapped");
}

// Only a refusal by the EV74 target blames the firmware; any other failure keeps its message.
void camera_chain_error_checks() {
  using genai::internal::camera_chain_error;
  const std::string camera = "observation.images.wrist";
  GraphReport refused;
  refused.error_code = error_codes::kKernelUnsupported;
  // The load error with an EV74 firmware of another release: the firmware retires the chain's
  // first graph with an error (the Runtime's failing field is the firmware).
  const auto execution_failed = [](const std::string& field) {
    return "[" + std::string(error_codes::kAcceleratorExecutionFailed) +
           "] The kernel execution failed.\n\nStage: Graph::build(input)\n"
           "runtime-category: execution_failed\nruntime-phase: unavailable\nruntime-field: " +
           field + "\n\nHow to fix:\n- Inspect the device cause.";
  };
  GraphReport failed;
  failed.error_code = error_codes::kAcceleratorExecutionFailed;
  for (const auto& message :
       {camera_chain_error(camera, NeatError("entry missing", refused)),
        camera_chain_error(camera,
                           std::runtime_error("[" + std::string(error_codes::kKernelUnsupported) +
                                              "] entry missing")),
        camera_chain_error(camera,
                           NeatError(execution_failed("firmware") + " entry missing", failed)),
        camera_chain_error(camera,
                           std::runtime_error(execution_failed("firmware") + "\nentry missing"))})
    require(message.rfind("Camera " + camera +
                              ": the EV74 cannot run this Neat release's "
                              "Preproc kernel (",
                          0) == 0 &&
                message.find("entry missing") != std::string::npos &&
                message.find("simaai-kernels-firmware") != std::string::npos,
            "a target refusal names the firmware: " + message);
  GraphReport binding;
  binding.error_code = error_codes::kKernelBinding;
  for (const auto& message :
       {camera_chain_error(camera, NeatError("[runtime.kernel_binding] bad span", binding)),
        camera_chain_error(camera, std::runtime_error("transfer: allocation failed")),
        // An execution failure in another field (recovery, coherency) is not the firmware's, and
        // the firmware field under another code is not an execution failure.
        camera_chain_error(camera, NeatError(execution_failed("recovery"), failed)),
        camera_chain_error(camera, NeatError(execution_failed("firmware_version"), failed)),
        camera_chain_error(camera, NeatError("runtime-field: firmware\n", binding))})
    require(message.rfind("Camera " + camera + ": ", 0) == 0 &&
                message.find("simaai-kernels-firmware") == std::string::npos,
            "another failure keeps its own message: " + message);
  require(camera_chain_error(camera, std::runtime_error("transfer: allocation failed")) ==
              "Camera " + camera + ": transfer: allocation failed",
          "another failure's message is kept whole");
}

// Each camera's recipe, at its reference frame size, must lower to Preproc for the policy to load.
void camera_path_checks(const fs::path& root) {
  auto& engine = fake_llima::engine();

  // A recipe with a step this release cannot lower (a UInt8 patch table) does not load: the
  // error names the model, the camera and the step.
  engine.camera_inputs = {camera_input(480, 640)};
  auto area = bilinear_step();
  area.sampler = simaai::llima::CameraStep::Sampler::AreaOpenCv;
  area.output = simaai::llima::CameraStep::Output::UInt8;
  auto unstated = area;
  unstated.patches = simaai::llima::CameraStep::Patches{16, 2, 2};
  engine.recipe = {area, unstated};
  const std::string refusal = "VisionLanguageActionModel " + root.filename().string() +
                              ": this Neat release cannot prepare camera "
                              "observation.images.wrist on the EV74: step 2 of 2: UInt8 "
                              "patch-ordered output";
  const auto refused_load = [&] {
    try {
      VisionLanguageActionModel model(root);
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string("loaded");
  };
  engine.recipe_calls.clear();
  auto what = refused_load();
  require(what.rfind(refusal, 0) == 0, "an unlowerable camera must refuse the load: " + what);
  require(engine.recipe_calls.size() == 1U && engine.recipe_calls[0][1] == 480U &&
              engine.recipe_calls[0][2] == 640U,
          "a fixed-size camera's recipe must be read at its source size");

  // An any-size camera's recipe is read at its encoder input size.
  engine.camera_inputs = {camera_input(0, 0)};
  engine.recipe_calls.clear();
  what = refused_load();
  require(what.rfind(refusal, 0) == 0, "an unlowerable any-size camera must refuse the load");
  require(engine.recipe_calls.size() == 1U && engine.recipe_calls[0][1] == 224U &&
              engine.recipe_calls[0][2] == 224U,
          "an any-size camera's recipe must be read at its encoder input size");

  // A lowerable recipe prepares the EV74 at load. This host has no EV74 memory, so loading fails;
  // the error names the camera, keeps its own cause and does not blame the firmware.
  engine.recipe = {bilinear_step()};
  try {
    VisionLanguageActionModel model(root);
    throw std::runtime_error("loading must fail without the EV74");
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    require(what.rfind("Camera observation.images.wrist: ", 0) == 0 &&
                what.find("simaai-kernels-firmware") == std::string::npos,
            "a failure that is not the firmware's keeps its own message: " + what);
  }

  // GR00T's form, two UInt8 area steps and a patch-ordered bicubic step, also goes to the EV74.
  engine.camera_inputs = {camera_input(480, 640)};
  auto bicubic = bilinear_step();
  bicubic.sampler = simaai::llima::CameraStep::Sampler::BicubicAntialiasedQ15;
  bicubic.patches = simaai::llima::CameraStep::Patches{16, 2, 2};
  engine.recipe = {area, area, bicubic};
  try {
    VisionLanguageActionModel model(root);
    throw std::runtime_error("loading must fail without the EV74");
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    require(what.rfind("Camera observation.images.wrist: ", 0) == 0,
            "a three-step patch recipe must prepare the EV74 at load: " + what);
  }

  engine.camera_inputs.clear();
  engine.recipe.clear();
}

// What a load writes to stderr.
std::string load_stderr(const fs::path& root) {
  const auto path = root / "load_stderr.txt";
  std::fflush(stderr);
  const int saved = ::dup(STDERR_FILENO);
  const int file = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  require(saved >= 0 && file >= 0, "cannot redirect stderr");
  ::dup2(file, STDERR_FILENO);
  ::close(file);
  try {
    VisionLanguageActionModel model(root);
  } catch (const std::exception&) {
    // A lowerable recipe fails to load on this host after the line is written.
  }
  std::fflush(stderr);
  ::dup2(saved, STDERR_FILENO);
  ::close(saved);
  std::ifstream in(path);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

// The load line says that the cameras run on the EV74 when the planner topic is set in the
// environment, also for the first model a process loads (no Run has started yet).
void load_line_checks(const fs::path& root) {
  auto& engine = fake_llima::engine();
  engine.camera_inputs = {camera_input(480, 640)};

  ::setenv("SIMA_NEAT_VERBOSE_TOPICS", "planner", 1);
  engine.recipe = {bilinear_step()};
  auto out = load_stderr(root);
  require(out.find("[INFO] ") != std::string::npos &&
              out.find("cameras run the Preproc kernel on the EV74") != std::string::npos,
          "the planner topic must show the EV74 load line: " + out);
  ::unsetenv("SIMA_NEAT_VERBOSE_TOPICS");
  out = load_stderr(root);
  require(out.find("Preproc kernel") == std::string::npos,
          "without the planner topic the load line stays quiet: " + out);

  engine.camera_inputs.clear();
  engine.recipe.clear();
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

           load_line_checks(root); // First: no Run holds a verbosity lease yet.
           auto model = std::make_shared<VisionLanguageActionModel>(root);
           require(model->model_id() == root.filename().string(), "model_id mismatch");
           model_run_checks(*model);
           history_checks(*model);
           graph_node_checks(model);
           camera_path_checks(root);
           camera_frame_checks();
           camera_chain_error_checks();
         }));
