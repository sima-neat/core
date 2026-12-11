#include "genai/VisionLanguageActionModel.h"
#include "genai/GenAIInternal.h"
#include "genai/internal/CameraPreproc.h"
#include "genai/internal/ModelOperations.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/internal/PreprocStep.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/UxLogging.h"

#include <sima_lmm/ActionModel.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::genai {
namespace {

std::size_t element_count(const Tensor& tensor) {
  std::size_t count = 1;
  for (const auto dim : tensor.shape)
    count *= static_cast<std::size_t>(dim);
  return count;
}

// A tensor the model reads in place, mapped for the duration of one request.
struct MappedValues {
  Mapping mapping;
  std::size_t count = 0;
};

MappedValues map_dense(const Tensor& tensor, const std::string& what) {
  if (!tensor.is_dense() || !tensor.is_contiguous())
    throw std::invalid_argument("ActionRequest::" + what + " tensors must be dense and contiguous");
  MappedValues values{tensor.map_read(), element_count(tensor)};
  if (!values.mapping.data && values.count != 0)
    throw std::invalid_argument("ActionRequest::" + what + " tensor cannot be mapped for reading");
  return values;
}

// Float32 values the engine reads as one span. A single tensor is read in place; several are
// concatenated in list order into `joined`. A tensor without elements adds nothing.
std::span<const float> float_values(const TensorList& tensors, const std::string& what,
                                    std::vector<MappedValues>& mappings,
                                    std::vector<float>& joined) {
  mappings.clear();
  for (const auto& tensor : tensors) {
    if (tensor.dtype != TensorDType::Float32)
      throw std::invalid_argument("ActionRequest::" + what + " tensors must have Float32 dtype");
    if (element_count(tensor) != 0)
      mappings.push_back(map_dense(tensor, what));
  }
  if (mappings.size() == 1)
    return {static_cast<const float*>(mappings.front().mapping.data), mappings.front().count};
  for (const auto& values : mappings) {
    const auto* data = static_cast<const float*>(values.mapping.data);
    joined.insert(joined.end(), data, data + values.count);
  }
  return joined;
}

// Executed actions, as rows of the model's action width, read like `float_values`.
std::span<const float> history_values(const TensorList& history, std::uint32_t action_dim,
                                      std::vector<MappedValues>& mappings,
                                      std::vector<float>& joined) {
  for (const auto& tensor : history) {
    if (tensor.shape.size() != 2U || tensor.shape[1] != static_cast<std::int64_t>(action_dim))
      throw std::invalid_argument("ActionRequest::history tensors must have shape [steps, " +
                                  std::to_string(action_dim) + "]");
  }
  return float_values(history, "history", mappings, joined);
}

std::vector<std::uint32_t> token_ids(const TensorList& tokens) {
  std::vector<std::uint32_t> ids;
  for (const auto& tensor : tokens) {
    if (tensor.dtype != TensorDType::Int32)
      throw std::invalid_argument("ActionRequest::tokens tensors must have Int32 dtype");
    const auto values = map_dense(tensor, "tokens");
    const auto* data = static_cast<const std::int32_t*>(values.mapping.data);
    for (std::size_t i = 0; i < values.count; ++i) {
      if (data[i] < 0)
        throw std::invalid_argument("ActionRequest::tokens contains a negative token ID: " +
                                    std::to_string(data[i]));
      ids.push_back(static_cast<std::uint32_t>(data[i]));
    }
  }
  return ids;
}

// The result owns the engine's buffer, so the actions are not copied.
Tensor actions_tensor(simaai::llima::ActionResult result) {
  auto actions = std::make_shared<std::vector<float>>(std::move(result.actions));
  const std::size_t bytes = actions->size() * sizeof(float);
  if (actions->size() != std::size_t{result.horizon} * result.action_dim)
    throw std::runtime_error("LLiMa action model returned " + std::to_string(actions->size()) +
                             " values for horizon " + std::to_string(result.horizon) +
                             " and action_dim " + std::to_string(result.action_dim));
  Tensor tensor;
  tensor.dtype = TensorDType::Float32;
  tensor.layout = TensorLayout::Unknown;
  tensor.shape = {static_cast<std::int64_t>(result.horizon),
                  static_cast<std::int64_t>(result.action_dim)};
  tensor.strides_bytes = {static_cast<std::int64_t>(result.action_dim * sizeof(float)),
                          static_cast<std::int64_t>(sizeof(float))};
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  tensor.storage = make_cpu_external_storage(actions->data(), bytes, actions, true);
  return tensor;
}

using ::simaai::neat::internal::PreprocStep;
using Clock = std::chrono::steady_clock;

double milliseconds_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// The engine's camera steps use the Preproc kernel's own terms, so the mapping is field by field.
PreprocStep preproc_step(const simaai::llima::CameraStep& step) {
  using Engine = simaai::llima::CameraStep;
  PreprocStep result;
  switch (step.sampler) {
  case Engine::Sampler::Identity:
    result.sampler = PreprocStep::Sampler::Identity;
    break;
  case Engine::Sampler::BilinearFp32:
    result.sampler = PreprocStep::Sampler::BilinearFp32;
    break;
  case Engine::Sampler::AreaOpenCv:
    result.sampler = PreprocStep::Sampler::AreaOpenCv;
    break;
  case Engine::Sampler::BicubicAntialiasedQ15:
    result.sampler = PreprocStep::Sampler::BicubicAntialiasedQ15;
    break;
  case Engine::Sampler::BicubicAntialiasedQ22:
    result.sampler = PreprocStep::Sampler::BicubicAntialiasedQ22;
    break;
  }
  const auto rect = [](const simaai::llima::ImageRect& r) {
    return std::array<std::int32_t, 4>{r.x, r.y, r.width, r.height};
  };
  result.source = rect(step.source);
  result.destination = rect(step.destination);
  result.height = static_cast<int>(step.height);
  result.width = static_cast<int>(step.width);
  result.padding = step.padding;
  result.rescale_divisor = step.rescale_divisor;
  result.mean = step.mean;
  result.divisor = step.divisor;
  result.output = step.output == Engine::Output::UInt8 ? PreprocStep::Output::UInt8
                                                       : PreprocStep::Output::BFloat16;
  if (step.patches)
    result.patches = PreprocStep::Patches{static_cast<int>(step.patches->size),
                                          static_cast<int>(step.patches->merge),
                                          static_cast<int>(step.patches->temporal),
                                          step.patches->order == Engine::PatchOrder::ChannelMajor
                                              ? PreprocStep::PatchOrder::ChannelMajor
                                              : PreprocStep::PatchOrder::PixelMajor};
  return result;
}

// The first step of `steps` this Neat release cannot run through Preproc, with the reason.
std::optional<std::string> unsupported_steps(const std::vector<PreprocStep>& steps, int height,
                                             int width) {
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (auto reason = ::simaai::neat::internal::unsupported_preproc_step(steps[i], height, width))
      return "step " + std::to_string(i + 1) + " of " + std::to_string(steps.size()) + ": " +
             *reason;
    height = steps[i].height;
    width = steps[i].width;
  }
  return std::nullopt;
}

// The single tensor a camera's Preproc chain publishes.
const Tensor& preproc_output(const Sample& sample, const std::string& camera) {
  if (sample.tensor)
    return *sample.tensor;
  if (sample.tensors.size() == 1)
    return sample.tensors.front();
  throw std::runtime_error("Camera " + camera + ": Preproc published no single output tensor");
}

// Pull timeout per camera and request. The EV74 prepares one camera in milliseconds; the bound
// only turns a stalled device into an error.
constexpr int kCameraPullTimeoutMs = 5000;

// One camera's Preproc chain on the EV74, for frames of one size.
struct CameraPreproc {
  int height = 0, width = 0;
  std::uint64_t bytes = 0; // The engine's encoder input for this camera.
  std::optional<Run> run;
  // The EV74 buffer a frame the EV74 cannot read in place is copied into. Allocated with the
  // chain and reused by every request: the previous request's chain has read it before the next
  // copy, because each request pulls its output before it returns.
  Tensor buffer;
};

// Load-time choices are planner messages, shown when the planner topic is enabled. The topics
// set in the environment count only while a runtime verbosity lease is held; the constructor
// runs before any Run holds one, so the message takes its own.
void planner_message(const std::string& message) {
  const auto verbosity = pipeline_internal::ux::acquire_runtime_verbosity(VerboseOptions::quiet());
  if (pipeline_internal::ux::should_emit_topic_for_current_context(
          pipeline_internal::ux::VerboseTopic::Planner))
    std::fprintf(stderr, "[INFO] %s\n", message.c_str());
}

} // namespace

struct VisionLanguageActionModel::Impl {
  explicit Impl(internal::ModelLoadContext context) : info(std::move(context.info)) {
    if (info.task != GenAITask::VisionLanguageAction)
      throw std::runtime_error("GenAI model directory is not a vision-language-action model: " +
                               info.root.string());
    internal::ensure_llima_runtime_connected();
    runtime = std::make_unique<simaai::llima::ActionModel>(
        info.root, simaai::llima::ActionModelOptions{.files = std::move(context.files)});
    choose_camera_path();
  }

  // The camera path is fixed at load from the recipes' content: the EV74 when this release lowers
  // every step of every camera, otherwise frames go to the engine's own transform.
  void choose_camera_path() {
    const auto& engine = runtime->get_info();
    if (engine.camera_inputs.empty())
      return;
    std::vector<std::pair<int, int>> sizes;
    std::optional<std::string> unsupported;
    for (std::size_t k = 0; k < engine.camera_inputs.size(); ++k) {
      const auto& input = engine.camera_inputs[k];
      int height = static_cast<int>(input.source_height);
      int width = static_cast<int>(input.source_width);
      if (height == 0 || width == 0) {
        // An any-size camera's recipe is defined at its encoder input size.
        if (input.shape.size() != 3)
          throw std::runtime_error("Camera " + input.key +
                                   " accepts any frame size, but its encoder input is not an "
                                   "H x W x C image");
        height = static_cast<int>(input.shape[0]);
        width = static_cast<int>(input.shape[1]);
      }
      sizes.emplace_back(height, width);
      if (!unsupported)
        if (auto reason = unsupported_steps(recipe(k, height, width), height, width))
          unsupported = "camera " + input.key + ", " + *reason;
    }
    const std::string model = "VisionLanguageActionModel " + info.package_root.filename().string();
    if (unsupported) {
      planner_message(model + ": camera frames go to the engine's own transform; this Neat " +
                      "release cannot run " + *unsupported);
      return;
    }
    planner_message(model + ": cameras run the Preproc kernel on the EV74");
    cameras.resize(engine.camera_inputs.size());
    for (std::size_t k = 0; k < cameras.size(); ++k) {
      cameras[k].bytes = engine.camera_inputs[k].bytes;
      // Preparing the chain opens the EV74 and proves the firmware runs this release's Preproc
      // kernel. A fixed-size camera keeps that Run; an any-size camera builds at its first frame.
      prepare_camera(k, sizes[k].first, sizes[k].second);
      if (engine.camera_inputs[k].source_height == 0)
        close_camera(k);
    }
  }

  std::vector<PreprocStep> recipe(std::size_t camera, int height, int width) const {
    std::vector<PreprocStep> steps;
    for (const auto& step : runtime->camera_recipe(camera, static_cast<std::uint32_t>(height),
                                                   static_cast<std::uint32_t>(width)))
      steps.push_back(preproc_step(step));
    return steps;
  }

  void prepare_camera(std::size_t k, int height, int width) {
    const auto& key = runtime->get_info().camera_inputs[k].key;
    auto& camera = cameras[k];
    if (camera.run && camera.height == height && camera.width == width)
      return;
    close_camera(k);
    const auto steps = recipe(k, height, width);
    if (auto reason = unsupported_steps(steps, height, width))
      throw std::invalid_argument("Camera " + key + ": a " + std::to_string(height) + " x " +
                                  std::to_string(width) + " frame needs Preproc " + *reason);
    const auto start = Clock::now();
    try {
      GraphOptions graph_options;
      graph_options.processcvu_requested_run_target = "EV74";
      Graph graph("vla_camera_" + std::to_string(k), graph_options);
      InputOptions input;
      input.payload_type = PayloadType::Image;
      input.format = "RGB";
      graph.add(nodes::Input("frame", input));
      for (std::size_t i = 0; i < steps.size(); ++i)
        graph.add(::simaai::neat::internal::preproc_step_node(
            steps[i], "vla_camera_" + std::to_string(k) + "_step_" + std::to_string(i)));
      OutputOptions output;
      output.sync = false;
      output.drop = false;
      output.max_buffers = 1;
      graph.add(nodes::Output(output));
      RunOptions run_options;
      run_options.output_memory = OutputMemory::ZeroCopy;
      run_options.queue_depth = 1;
      run_options.advanced.max_input_bytes = std::size_t(height) * std::size_t(width) * 3U;
      const std::vector<std::uint8_t> zeros(run_options.advanced.max_input_bytes, 0);
      // The seed frame's buffer becomes the camera's EV74 buffer.
      camera.buffer =
          as_rgb_image(Tensor::from_vector(zeros, {height, width, 3}, TensorMemory::DSP));
      camera.run.emplace(graph.build(TensorList{camera.buffer}, run_options));
    } catch (const std::exception& e) {
      throw std::runtime_error(internal::camera_chain_error(key, e));
    }
    camera.height = height;
    camera.width = width;
    if (profile) {
      // One Graph build prepares every step; the steps are listed with the chain's time.
      std::string chain;
      for (const auto& step : steps)
        chain += std::string(chain.empty() ? "" : ", ") +
                 ::simaai::neat::internal::preproc_step_interpolation(step.sampler) + " -> " +
                 std::to_string(step.height) + " x " + std::to_string(step.width) +
                 (step.patches ? " patches" : "") +
                 (step.output == PreprocStep::Output::UInt8 ? " UInt8" : " BF16");
      std::fprintf(stderr,
                   "[VLA] camera %s: Preproc chain for %d x %d (%zu steps: %s) built in "
                   "%.1f ms\n",
                   key.c_str(), height, width, steps.size(), chain.c_str(),
                   milliseconds_since(start));
    }
  }

  static Tensor as_rgb_image(Tensor tensor) {
    tensor.layout = TensorLayout::HWC;
    ImageSpec image;
    image.format = ImageSpec::PixelFormat::RGB;
    tensor.semantic.image = image;
    return tensor;
  }

  // Runs every present camera's chain and returns the outputs, which hold the encoder inputs the
  // engine reads until they are released.
  std::vector<Sample> prepare_cameras(const ImageList& images,
                                      std::vector<simaai::llima::PreparedCamera>& prepared) {
    const auto& inputs = runtime->get_info().camera_inputs;
    if (images.size() != cameras.size())
      throw std::invalid_argument("ActionRequest::images has " + std::to_string(images.size()) +
                                  " tensors; the model has " + std::to_string(cameras.size()) +
                                  " cameras");
    prepared.assign(cameras.size(), {});
    std::vector<double> copy_ms(cameras.size(), 0), preproc_ms(cameras.size(), 0);
    const auto start = Clock::now();
    std::vector<bool> pushed(cameras.size(), false);
    std::vector<Sample> outputs(cameras.size());
    std::size_t pulled = 0; // Cameras before this one have returned their output.
    try {
      for (std::size_t k = 0; k < cameras.size(); ++k) {
        const auto& image = images.tensors()[k];
        if (image.shape.empty() && !image.storage)
          continue; // An absent optional camera.
        const auto frame = internal::inspect_camera_frame(image);
        prepare_camera(k, frame.height, frame.width);
        const auto copy_start = Clock::now();
        if (!frame.in_place)
          internal::copy_camera_frame(image, cameras[k].buffer);
        copy_ms[k] = milliseconds_since(copy_start);
        preproc_ms[k] = -milliseconds_since(start);
        if (!cameras[k].run->push(TensorList{frame.in_place ? image : cameras[k].buffer}))
          fail_camera(k, "the frame could not be pushed to its Preproc chain");
        pushed[k] = true;
      }
      for (; pulled < cameras.size(); ++pulled) {
        const auto k = pulled;
        if (!pushed[k])
          continue;
        PullError error;
        const auto status = cameras[k].run->pull(kCameraPullTimeoutMs, outputs[k], &error);
        if (status != PullStatus::Ok)
          fail_camera(k, "no Preproc output within " + std::to_string(kCameraPullTimeoutMs) +
                             " ms" + (error.message.empty() ? "" : ": " + error.message));
        preproc_ms[k] += milliseconds_since(start);
        const auto& output = preproc_output(outputs[k], inputs[k].key);
        const auto region = pipeline_internal::tensor_dmabuf_region(output);
        if (!region || region->bytes != cameras[k].bytes || region->offset % 16 != 0)
          fail_camera(k, "the Preproc output is not a 16-byte aligned dma-buf region of " +
                             std::to_string(cameras[k].bytes) + " bytes");
        prepared[k] = {region->fd, region->offset, region->bytes};
      }
    } catch (...) {
      // A camera pushed but not pulled would hand this request's output to the next one, and the
      // EV74 may still read its buffer.
      for (std::size_t k = pulled; k < cameras.size(); ++k)
        if (pushed[k])
          close_camera(k);
      throw;
    }
    if (profile) {
      std::string line = "[VLA] cameras:";
      for (std::size_t k = 0; k < cameras.size(); ++k)
        if (pushed[k])
          line += " " + inputs[k].key + " copy " + std::to_string(copy_ms[k]) + " ms, push-pull " +
                  std::to_string(preproc_ms[k]) + " ms;";
      std::fprintf(stderr, "%s total %.3f ms\n", line.c_str(), milliseconds_since(start));
    }
    return outputs;
  }

  // Closes a camera's chain with its buffer, which the EV74 may still read when a request did not
  // complete; the camera's next frame builds both anew.
  void close_camera(std::size_t k) {
    cameras[k].run.reset();
    cameras[k].buffer = {};
  }

  [[noreturn]] void fail_camera(std::size_t k, const std::string& what) {
    close_camera(k);
    throw std::runtime_error("Camera " + runtime->get_info().camera_inputs[k].key + ": " + what);
  }

  ActionResult run(const ActionRequest& request) {
    std::vector<MappedValues> state_mappings, noise_mappings, history_mappings;
    std::vector<float> joined_state, joined_noise, joined_history;
    const std::vector<std::uint32_t> tokens = token_ids(request.tokens);
    if (!tokens.empty() && !request.model_coordinates)
      throw std::invalid_argument("ActionRequest::tokens requires model_coordinates");

    simaai::llima::ActionRequest engine_request;
    engine_request.state = float_values(request.state, "state", state_mappings, joined_state);
    engine_request.instruction = request.instruction;
    engine_request.tokens = tokens;
    engine_request.model_coordinates = request.model_coordinates;
    engine_request.noise = float_values(request.noise, "noise", noise_mappings, joined_noise);
    engine_request.history = history_values(request.history, runtime->get_info().action_dim,
                                            history_mappings, joined_history);

    std::lock_guard lock(operations);
    // Images are read in place; an empty Tensor marks an absent optional camera.
    std::vector<CvMatView> views;
    std::vector<cv::Mat> images;
    std::vector<simaai::llima::PreparedCamera> prepared;
    std::vector<Sample> encoder_inputs; // Held until the engine returns.
    if (!cameras.empty()) {
      encoder_inputs = prepare_cameras(request.images, prepared);
      engine_request.prepared = prepared;
    } else {
      views.reserve(request.images.size());
      images.reserve(request.images.size());
      for (const auto& image : request.images.tensors()) {
        if (image.shape.empty() && !image.storage) {
          images.emplace_back();
          continue;
        }
        views.push_back(internal::map_genai_rgb_image(image));
        images.push_back(views.back().mat);
      }
      engine_request.images = images;
    }
    try {
      ActionResult result;
      result.actions.push_back(actions_tensor(runtime->run(engine_request)));
      return result;
    } catch (const simaai::llima::NonFiniteActionError& e) {
      throw std::runtime_error(e.what());
    }
  }

  internal::ModelDirectoryInfo info;
  std::unique_ptr<simaai::llima::ActionModel> runtime;
  internal::ModelOperations operations;
  const bool profile = pipeline_internal::env_bool("SIMA_LLIMA_RUN_PROFILE", false);
  // Per camera when cameras run on the EV74; empty when frames go to the engine. Declared after
  // the engine, so the chains close first.
  std::vector<CameraPreproc> cameras;
};

VisionLanguageActionModel::VisionLanguageActionModel(std::filesystem::path model_dir)
    : impl_(std::make_unique<Impl>(internal::local_model_context(model_dir))) {}

VisionLanguageActionModel::~VisionLanguageActionModel() = default;

VisionLanguageActionModel::VisionLanguageActionModel(VisionLanguageActionModel&&) noexcept =
    default;

VisionLanguageActionModel&
VisionLanguageActionModel::operator=(VisionLanguageActionModel&&) noexcept = default;

std::string VisionLanguageActionModel::model_id() const {
  return internal::model_id_from_path(impl_->info.package_root);
}

ActionResult VisionLanguageActionModel::run(const ActionRequest& request) {
  return impl_->run(request);
}

void VisionLanguageActionModel::clear_caches() {
  std::unique_lock lock(impl_->operations, std::try_to_lock);
  if (!lock.owns_lock())
    throw internal::KVCacheBusyError("Cache control requires an idle model");
  impl_->runtime->clear_caches();
}

} // namespace simaai::neat::genai
