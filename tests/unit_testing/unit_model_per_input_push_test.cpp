// Frames pushed through a Model that takes images and tensors, without an EV74.
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "dmabuf_test_utils.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ResizeArgMax.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/Run.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorTransfer.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/contract/PluginCompiledContracts.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/RunCore.h"
#include "support/mixed_input_model_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>
#include <simaai/scheduler/client/frame_layout.h>
#include <simaai/scheduler/testing/reference.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <malloc.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace simaai::neat;
using sima_test::int8_values;

namespace {

std::vector<std::shared_ptr<Node>> graph_nodes(const Graph& graph) {
  std::vector<std::shared_ptr<Node>> nodes;
  for (const auto& segment :
       runtime::compile_public_graph(graph, {}, std::nullopt).pipeline_segments)
    nodes.insert(nodes.end(), segment.nodes.begin(), segment.nodes.end());
  return nodes;
}

// Whether the InputStream of this Graph refuses tensors in CPU memory.
bool needs_device_memory(const Graph& graph) {
  const auto plan = runtime::compile_public_graph(graph, {}, std::nullopt);
  const auto& segment = plan.pipeline_segments.front();
  const auto ingress = runtime::pipeline_segment_ingress_input(segment);
  require(ingress.has_value(), "a Graph has no input");
  return pipeline_internal::resolve_input_memory(ingress->options, segment.nodes,
                                                 ingress->allocation)
      .require_device_visible_input;
}

// What the InputStream of a Graph that needs device memory does with a pushed Sample.
std::shared_ptr<void> device_buffer(const Sample& sample) {
  for (const auto& tensor : tensors_from_sample(sample, true)) {
    if (!pipeline_internal::tensor_has_dmabuf_memory(tensor))
      throw std::runtime_error("CPU-backed Tensor '" + tensor.route.name +
                               "' pushed into a device-visible route");
  }
  std::string error;
  auto holder = pipeline_internal::sample_to_gst_envelope_holder(sample, &error, true);
  if (!holder || !pipeline_internal::holder_has_dmabuf_memory(holder))
    throw std::runtime_error("the pushed Sample has no device buffer: " + error);
  return holder;
}

std::string caps_text(const GstCaps* caps) {
  const std::unique_ptr<gchar, decltype(&g_free)> text(gst_caps_to_string(caps), g_free);
  return text.get();
}

// The caps that Graph::build(input) gives the source for `seed` must fit the first stage's sink.
void require_linked_caps(const Graph& graph, const Sample& seed,
                         const CompiledPipelineContracts& contracts) {
  namespace sima = pipeline_internal::sima;
  auto spec =
      derive_sample_spec_or_throw(pipeline_internal::canonicalize_tensor_transport_sample(seed));
  const auto plan = runtime::compile_public_graph(graph, {}, std::nullopt);
  project_model_input_spec(spec, plan.pipeline_segments.front().stream_options.model_input_shape);
  const std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> pushed(caps_from_spec(spec),
                                                                   gst_caps_unref);
  sima::ManifestBuildDiagnostics diagnostics;
  auto manifest = render_manifest_from_compiled_contracts(contracts, {}, &diagnostics);
  require(manifest && diagnostics.errors.empty(), "the branch has no manifest");
  const auto failure = sima::prepare_kernel_stage_recipes(&*manifest, {}, {}, {}, {});
  require(!failure, failure ? failure->message : "");
  sima::finalize_pipeline_storage(*manifest);
  require(!sima::finalize_stage_publications(&*manifest), "the branch has no publication");
  const auto& publication = manifest->stages.front().tensor_publication;
  require(publication && publication->input_caps, "the first stage has no sink caps");
  require(gst_caps_can_intersect(pushed.get(), publication->input_caps.get()),
          "the branch cannot link " + caps_text(pushed.get()) + " to " +
              caps_text(publication->input_caps.get()));
}

template <class T> std::shared_ptr<T> find_node(const std::vector<std::shared_ptr<Node>>& nodes) {
  for (const auto& node : nodes) {
    if (auto found = std::dynamic_pointer_cast<T>(node))
      return found;
  }
  return nullptr;
}

const std::vector<sima_test::QuantizedInput> kInputs{
    {"image", {1, 640, 640, 3}, 255.0, -128},
    {"second", {1, 320, 320, 3}, 50.0, 5},
    {"aux_a", {1, 4, 4, 1}, 4.0, -7},
    {"aux_b", {1, 4, 4, 1}, 8.0, 1},
    {"narrow", {1, 5, 1, 1}, 2.0, 3},
    {"row", {1, 16}, 2.0, 3},
    {"table", {1, 8, 4}, 4.0, 1},
};

// What each input branch runs, in the order the frame reaches them.
std::vector<std::shared_ptr<Preproc>> image_branches;
// A started input branch. A timed-out frame completes late, ahead of the next one.
struct Branch {
  std::vector<std::shared_ptr<Node>> nodes;
  CompiledPipelineContracts contracts;
  bool needs_device_memory = false;
  std::vector<Sample> late;
};
std::map<const runtime::RunCore*, Branch> started;
bool repeat_output_name = false;
bool any_values = false;     // the frames differ in their tensor inputs
bool zeros_expected = false; // the inputs that build() makes
int prepared_frames = 0;     // by the branch for the tensor inputs
bool fail_next_branch = false;
bool fail_image_branch = false; // or the branch for the tensor inputs
int closed_branches = 0;
int closed_before_failure = 0;
std::size_t output_padding = 0U;
bool bf16_outputs = false;
bool images_have_geometry = true;
bool fail_next_close = false;
std::atomic<int> running_branches = 0;
std::atomic<bool> branches_overlapped = false;
// A branch lends at most three outputs at a time.
constexpr std::size_t kBranchOutputs = 3U;
std::map<std::string, std::vector<std::weak_ptr<Storage>>> lent_outputs;

// Values that differ in every element, so a truncated copy shows.
Tensor bf16(std::size_t count, const std::vector<std::int64_t>& shape) {
  std::vector<std::int8_t> bytes(count * 2U);
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<std::int8_t>(i % 127U);
  Tensor out =
      Tensor::from_vector(bytes, {static_cast<std::int64_t>(bytes.size())}, TensorMemory::CPU);
  out.dtype = TensorDType::BFloat16;
  out.shape = shape;
  out.strides_bytes = pipeline_internal::contiguous_strides_bytes(shape, 2);
  return out;
}

GstBuffer* buffer_of(const Tensor& tensor) {
  return gst_sample_get_buffer(static_cast<GstSample*>(tensor.storage->holder.get()));
}

std::optional<PreprocessRuntimeMeta> buffer_geometry(const Tensor& tensor) {
  return tensor.storage->kind == StorageKind::GstSample
             ? read_simaai_preprocess_meta(buffer_of(tensor))
             : std::nullopt;
}

void require_zeros(const Tensor& tensor) {
  const auto bytes = tensor.copy_dense_bytes_tight();
  require(!zeros_expected ||
              std::all_of(bytes.begin(), bytes.end(), [](const auto byte) { return byte == 0; }),
          "build() without inputs runs a branch on uninitialized memory");
}

// Stands in for the EV74: the image size decides the geometry, the first pixel the output bytes.
Tensor preprocessed(const Tensor& image, const Input& source, const Preproc& preproc) {
  require_zeros(image);
  const auto& shape = preproc.options().output_shape;
  std::vector<std::int64_t> dims(shape.begin(), shape.end());
  dims.back() += static_cast<std::int64_t>(output_padding);
  std::size_t size = 1;
  for (const auto dim : dims)
    size *= static_cast<std::size_t>(dim);
  const auto first = static_cast<std::int8_t>(image.copy_dense_bytes_tight().front());
  require(bf16_outputs == (preproc.options().output_dtype.find("BF") != std::string::npos),
          "wrong Preproc output type: " + preproc.options().output_dtype);
  Tensor out = Tensor::from_vector(std::vector<std::int8_t>(size, first), dims, TensorMemory::CPU);
  if (bf16_outputs)
    out = bf16(size, dims);
  if (images_have_geometry)
    out.semantic.preprocess = make_simaai_preprocess_meta_from_template(
        source.options(), static_cast<int>(image.shape[1]), static_cast<int>(image.shape[0]));
  return out;
}

Tensor quantized(const Tensor& tensor, const std::string& name) {
  if (bf16_outputs) {
    require_zeros(tensor);
    return bf16(tensor.copy_dense_bytes_tight().size() / sizeof(float), tensor.shape);
  }
  const auto input = std::find_if(kInputs.begin(), kInputs.end(),
                                  [&](const auto& candidate) { return candidate.name == name; });
  require(input != kInputs.end(), "the compiled branch reads an unknown input: " + name);
  const auto bytes = tensor.copy_dense_bytes_tight();
  require(any_values || zeros_expected || bytes == input->values().copy_dense_bytes_tight(),
          name + " did not reach its own branch input");
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  require_zeros(tensor);
  std::vector<std::int8_t> out(values.size());
  std::transform(values.begin(), values.end(), out.begin(), [&](float value) {
    return static_cast<std::int8_t>(std::lround(value * input->scale) + input->zero_point);
  });
  return Tensor::from_vector(out, input->shape, TensorMemory::CPU);
}

// Runs the compiled stages as the runtime does: a binding index selects a tensor of the frame,
// and the outputs have the names and the order of the contract.
TensorList run_compiled_stages(const Branch& branch, TensorList tensors) {
  for (const auto& stage : branch.contracts.stages) {
    if (!stage.processcvu)
      continue;
    const auto& runtime = stage.processcvu->runtime_contract;
    TensorList members, outputs;
    for (std::size_t k = 0; k < runtime.input_bindings.size(); ++k) {
      const auto& binding = runtime.input_bindings[k];
      const auto& physical = runtime.physical_inputs.at(k);
      const auto index = static_cast<std::size_t>(binding.src_physical_output_index);
      if (physical.address_source ==
          pipeline_internal::sima::PhysicalAddressSource::RuntimePhysicalBinding)
        require(physical.source_physical_index == binding.src_physical_output_index &&
                    binding.src_logical_output_index == binding.src_physical_output_index &&
                    binding.src_output_slot == binding.src_physical_output_index,
                binding.cm_input_name + " names two tensors of the frame");
      require(index < tensors.size(), binding.cm_input_name + " reads tensor " +
                                          std::to_string(index) + " of a frame with " +
                                          std::to_string(tensors.size()));
      members.push_back(quantized(tensors[index], binding.cm_input_name));
    }
    for (const auto& output : stage.processcvu->exposed_view.exposed_logical_outputs) {
      outputs.push_back(members.at(static_cast<std::size_t>(output.backend_output_index)));
      outputs.back().route.name = repeat_output_name && outputs.size() > 1U
                                      ? outputs.front().route.name
                                      : output.logical_name;
    }
    tensors = std::move(outputs);
  }
  return tensors;
}

} // namespace

// These definitions come before the ones of the Neat Library.
namespace simaai::neat {

Run Graph::build_seeded_internal(const Sample& inputs, RunMode, const RunOptions&) {
  Branch branch;
  branch.needs_device_memory = needs_device_memory(*this);
  if (branch.needs_device_memory)
    (void)device_buffer(inputs.front());
  if (running_branches++ != 0)
    branches_overlapped = true;
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  branch.nodes = graph_nodes(*this);
  ContractCompileInput input;
  input.ingress.ingress_sample = inputs.front();
  GraphOptions execution = opt_;
  execution.resolve_advanced_execution();
  input.processcvu = execution.processcvu;
  input.processcvu_requested_run_target = execution.processcvu_requested_run_target;
  pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
  branch.contracts = compile_node_contracts(branch.nodes, input, &diagnostics);
  require(diagnostics.errors.empty(),
          "the branch does not compile: " +
              (diagnostics.errors.empty() ? std::string() : diagnostics.errors.front()));
  require_linked_caps(*this, inputs.front(), branch.contracts);
  --running_branches;
  auto core = std::make_shared<runtime::RunCore>();
  started[core.get()] = std::move(branch);
  return Run(std::move(core));
}

void Run::close() {
  ++closed_branches;
  started.erase(core_.get());
  if (std::exchange(fail_next_close, false))
    throw std::runtime_error("Run::close: failed");
}

Sample Run::run(const Sample& inputs, int) {
  Branch& branch = started.at(core_.get());
  if (running_branches++ != 0)
    branches_overlapped = true;
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  --running_branches;
  const TensorList tensors = tensors_from_sample(inputs, true);
  if (branch.needs_device_memory)
    (void)device_buffer(inputs);
  auto& lent = lent_outputs[tensors.at(0).route.name + "/" + std::to_string(tensors.size())];
  std::erase_if(lent, [](const auto& output) { return output.expired(); });
  if (lent.size() >= kBranchOutputs)
    throw std::runtime_error("Run::run: timeout, every output is in use");
  TensorList outputs;
  const auto preproc = find_node<Preproc>(branch.nodes);
  if (preproc) {
    image_branches.push_back(preproc);
    outputs.push_back(preprocessed(tensors.at(0), *find_node<Input>(branch.nodes), *preproc));
  } else {
    outputs = run_compiled_stages(branch, tensors);
    // The input stream gives the geometry of the first pushed tensor to every output, and writes
    // it to the output's buffer.
    auto geometry = buffer_geometry(tensors.front());
    if (!geometry)
      geometry = tensors.front().semantic.preprocess;
    for (auto& output : outputs) {
      output.semantic.preprocess = geometry;
      if (!geometry)
        continue;
      std::string error;
      const auto holder =
          pipeline_internal::make_sample_holder_from_bundle(sample_from_tensors({output}), &error);
      require(holder != nullptr, "cannot make the buffer of a branch output: " + error);
      output.storage =
          pipeline_internal::make_gst_sample_storage(static_cast<GstSample*>(holder.get()));
      require(buffer_geometry(output).has_value(), "the buffer has no geometry");
    }
    ++prepared_frames;
  }
  lent.push_back(outputs.front().storage);
  Sample result = sample_from_tensors(outputs);
  // A branch numbers and times its own frames.
  result.frame_id = 900;
  result.pts_ns = 901;
  result.duration_ns = 902;
  result.stream_id = "branch";
  Sample list;
  list.push_back(std::move(result));
  branch.late.push_back(std::move(list));
  if (fail_next_branch && (preproc != nullptr) == fail_image_branch) {
    fail_next_branch = false;
    closed_before_failure = closed_branches;
    fail_next_close = true;
    throw std::runtime_error("Run::run: timeout");
  }
  Sample first = std::move(branch.late.front());
  branch.late.erase(branch.late.begin());
  return first;
}

// The Run that benchmark() measures. Its own clock sees nothing of what push() prepares.
constexpr double kRunLatencyMs = 0.001;

Run Graph::build(const RunOptions&) {
  auto core = std::make_shared<runtime::RunCore>();
  core->pipeline.input_route_processor = input_route_processor_;
  return Run(std::move(core));
}

Model::Runner internal::ModelAccess::build_benchmark_runner(Model& model, const TensorList&,
                                                            const RunOptions& options,
                                                            const Model::Options&) {
  return Model::Runner(model.graph().build(options), model.graph().inputs());
}

bool Run::push(const TensorList& inputs) {
  (void)core_->pipeline.input_route_processor->process_tensors(inputs, "Run::push");
  return true;
}

std::optional<Sample> Run::pull(int) {
  const std::lock_guard<std::mutex> lock(core_->latency_mu);
  if (core_->measurement_active)
    core_->measurement_latencies_ms.push_back(kRunLatencyMs);
  ++core_->outputs_pulled;
  return sample_from_tensors({Tensor::from_vector(std::vector<float>{1.0F}, {1})});
}

void Run::close_input() {}

// Stands in for the DMA heap. Everything else sees a DMA-BUF tensor.
Tensor pipeline_internal::transfer_to_device(const Tensor& src, const Device& target,
                                             const std::vector<Segment>* segments) {
  const auto bytes = src.copy_payload_bytes();
  std::size_t size = bytes.size();
  if (segments && !segments->empty())
    size = std::max(size, segments->front().size_bytes);
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(size);
  if (const auto geometry = buffer_geometry(src))
    require(write_simaai_preprocess_meta(buffer, *geometry), "cannot copy the metadata");
  auto* sample = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  const int fd = gst_dmabuf_memory_get_fd(gst_buffer_peek_memory(buffer, 0U));
  void* data = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  gst_buffer_unref(buffer);
  require(data != MAP_FAILED, "cannot map the test buffer");
  std::copy(bytes.begin(), bytes.end(), static_cast<std::uint8_t*>(data));
  auto storage = std::make_shared<Storage>();
  storage->kind = StorageKind::GstSample;
  storage->device = target;
  storage->size_bytes = size;
  storage->holder = std::shared_ptr<void>(sample, [data, size](void* held) {
    ::munmap(data, size);
    gst_sample_unref(static_cast<GstSample*>(held));
  });
  storage->map_fn = [data, size](MapMode) {
    Mapping mapping;
    mapping.data = data;
    mapping.size_bytes = size;
    return mapping;
  };
  storage->sima_segments = segments ? *segments : std::vector<Segment>{{"tensor", size}};
  Tensor out = src;
  out.storage = std::move(storage);
  out.device = target;
  out.byte_offset = 0;
  if (!out.shape.empty() && !out.has_tiled_storage())
    out.strides_bytes = contiguous_strides_bytes(out.shape, dtype_bytes(out.dtype));
  return out;
}

} // namespace simaai::neat

namespace {

PreprocessOptions letterbox() {
  PreprocessOptions options;
  options.resize.enable = AutoFlag::On;
  options.resize.mode = ResizeMode::Letterbox;
  options.color_convert.input_format = PreprocessColorFormat::RGB;
  return options;
}

PreprocessOptions stretch() {
  PreprocessOptions options;
  options.resize.enable = AutoFlag::On;
  options.resize.mode = ResizeMode::Stretch;
  options.color_convert.input_format = PreprocessColorFormat::BGR;
  options.preset = NormalizePreset::ImageNet;
  return options;
}

Tensor image(int width, int height, int value, ImageSpec::PixelFormat format) {
  return Tensor::from_cv_mat(cv::Mat(height, width, CV_8UC3, cv::Scalar::all(value)), format);
}

std::vector<sima_test::QuantizedInput> select(const std::vector<std::size_t>& indexes) {
  std::vector<sima_test::QuantizedInput> out;
  for (const auto i : indexes)
    out.push_back(kInputs[i]);
  return out;
}

// The request that this Preproc sends to the EV74.
simaai::scheduler::testing::ExecutablePacket packet(const Preproc& preproc) {
  using Adapter = pipeline_internal::sima::kernel_lowering::PreprocFrameAdapter;
  const auto policy = Adapter::check_policy(preproc.options().compiled_contract->payload);
  require(policy.index() == 0, "the Preproc request must be valid");
  return simaai::scheduler::testing::packet_snapshot(
      Adapter::checked_executable(*std::get<0>(policy)));
}

// A listed input gets the request that a model with only this input gets.
void require_same_request(const Preproc& preproc, std::size_t input,
                          const PreprocessOptions& options) {
  const auto archive =
      sima_test::quantized_inputs_archive("single_" + kInputs[input].name, {kInputs[input]});
  Model::Options single;
  single.preprocess = options;
  const Model model(archive.tar_path, single);
  const auto expected = find_node<Preproc>(graph_nodes(model.graph()));
  require(expected != nullptr, "the single-input model has a Preproc");
  const auto mixed = packet(preproc), alone = packet(*expected);
  require(mixed.entry == alone.entry && mixed.payload == alone.payload,
          kInputs[input].name + ": the EV74 request differs from the single-input model");
}

void test_letterboxed_image_and_tensors() {
  const auto archive = sima_test::quantized_inputs_archive("push_mixed", select({0, 2, 3}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  require(model.graph().inputs() == std::vector<std::string>{"image", "aux_a", "aux_b"},
          "Graph::inputs() names the inputs in input_specs() order");

  TensorList inputs{image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values(),
                    kInputs[3].values()};

  image_branches.clear();
  const auto processor = sima_test::input_route(model);
  const Sample joined = processor->process_tensors(inputs, "test");
  require(joined.tensors.size() == 3U, "the MLA takes one tensor per input");
  require(int8_values(joined.tensors[0]).size() == 640U * 640U * 3U &&
              int8_values(joined.tensors[0]).front() == 40,
          "the first tensor is the preprocessed image");
  require(int8_values(joined.tensors[1]) == kInputs[2].quantized_values() &&
              int8_values(joined.tensors[2]) == kInputs[3].quantized_values(),
          "each tensor input keeps its own values and place");

  // The box geometry reaches the MLA with the image: the model center is the frame center.
  const auto& meta = joined.tensors[0].semantic.preprocess;
  require(meta && meta->original_width == 1280 && meta->original_height == 720 &&
              meta->scaled_width == 640 && meta->scaled_height == 360 && meta->pad_top == 140 &&
              meta->pad_left == 0,
          "the image keeps its 1280x720 letterbox geometry");
  const auto to_frame = [&](double x, double y) {
    return std::pair{meta->affine_m00 * x + meta->affine_m01 * y + meta->affine_m02,
                     meta->affine_m10 * x + meta->affine_m11 * y + meta->affine_m12};
  };
  require(to_frame(320, 320) == std::pair{640.0, 360.0} &&
              to_frame(0, 140) == std::pair{0.0, 0.0} &&
              to_frame(640, 500) == std::pair{1280.0, 720.0},
          "boxes must map back to the 1280x720 frame");
  for (const auto& tensor : joined.tensors)
    require(tensor.semantic.preprocess && tensor.semantic.preprocess->original_width == 1280 &&
                tensor.semantic.preprocess->pad_top == 140,
            "every tensor of the frame has the geometry of the image");
  require(image_branches.size() == 1U, "only the listed input is preprocessed");
  require_same_request(*image_branches[0], 0U, letterbox());

  // The next frame may have another size.
  inputs[0] = image(320, 240, 50, ImageSpec::PixelFormat::RGB);
  const Sample next = processor->process_tensors(inputs, "test");
  require(next.tensors[0].semantic.preprocess->original_width == 320 &&
              next.tensors[0].semantic.preprocess->pad_top == 80,
          "the geometry follows the size of each frame");

  inputs[0] = image(2560, 1440, 50, ImageSpec::PixelFormat::RGB);
  require_neat_error([&] { (void)processor->process_tensors(inputs, "test"); },
                     error_codes::kInputCapacity, "'image'");
  options.preprocess_by_input["image"].input_max_width = 2560;
  options.preprocess_by_input["image"].input_max_height = 1440;
  const Model large(archive.tar_path, options);
  const Sample wide = sima_test::input_route(large)->process_tensors(inputs, "test");
  require(wide.tensors[0].semantic.preprocess->original_width == 2560,
          "an entry can raise the size limit");
}

void test_two_images_with_their_own_settings() {
  const auto archive = sima_test::quantized_inputs_archive("push_two_images", select({0, 1, 2}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  options.preprocess_by_input["second"] = stretch();
  const Model model(archive.tar_path, options);
  const TensorList inputs{image(1280, 720, 40, ImageSpec::PixelFormat::RGB),
                          image(640, 480, 90, ImageSpec::PixelFormat::BGR), kInputs[2].values()};

  image_branches.clear();
  const Sample joined = sima_test::input_route(model)->process_tensors(inputs, "test");
  require(joined.tensors.size() == 3U && image_branches.size() == 2U,
          "both images are preprocessed, each on its own");
  require(int8_values(joined.tensors[0]).front() == 40 &&
              int8_values(joined.tensors[1]).front() == 90,
          "each image keeps its place");
  require(int8_values(joined.tensors[2]) == kInputs[2].quantized_values(),
          "the tensor input keeps its values");
  const auto& first = joined.tensors[0].semantic.preprocess;
  const auto& second = joined.tensors[1].semantic.preprocess;
  require(first && second && first->resized_width == 640 && first->pad_top == 140 &&
              second->original_width == 640 && second->original_height == 480 &&
              second->resized_width == 320 && second->pad_top == 0 && second->affine_m00 == 2.0 &&
              second->affine_m11 == 1.5,
          "each image keeps its own geometry");
  require_same_request(*image_branches[0], 0U, letterbox());
  require_same_request(*image_branches[1], 1U, stretch());
}

void test_pushed_sample_identity() {
  const auto archive = sima_test::quantized_inputs_archive("push_identity", select({0, 2, 3}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto processor = sima_test::input_route(model);
  const TensorList inputs{image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values(),
                          kInputs[3].values()};
  const auto identify = [](Sample* sample) {
    sample->frame_id = 41;
    sample->stream_id = "camera-3";
    sample->pts_ns = 1000;
    sample->dts_ns = 900;
    sample->duration_ns = 33;
  };
  const auto require_identity = [](const Sample& sample, const std::string& name) {
    require(sample.frame_id == 41 && sample.stream_id == "camera-3" && sample.pts_ns == 1000 &&
                sample.dts_ns == 900 && sample.duration_ns == 33,
            name + " lost the identity of the pushed Sample: frame_id=" +
                std::to_string(sample.frame_id) + " stream_id=" + sample.stream_id +
                " pts_ns=" + std::to_string(sample.pts_ns));
  };

  Sample whole = sample_from_tensors(inputs);
  identify(&whole);
  whole.input_seq = 7;
  Sample one;
  one.push_back(whole);
  const Sample joined = processor->process_samples(one, "test");
  require_identity(joined, "one Sample with every tensor");
  require(joined.input_seq == 7, "one Sample with every tensor keeps its input_seq");
  require_identity(processor->seed_samples(one, "test"), "the build input");

  Sample each;
  for (const auto& input : inputs) {
    Sample sample = sample_from_tensors({input});
    identify(&sample);
    each.push_back(std::move(sample));
  }
  require_identity(processor->process_samples(each, "test"), "one Sample per input");

  Sample bundle;
  bundle.kind = SampleKind::Bundle;
  for (const auto& input : inputs)
    bundle.fields.push_back(sample_from_tensors({input}));
  identify(&bundle);
  bundle.input_seq = 8;
  Sample one_bundle;
  one_bundle.push_back(bundle);
  for (const Sample& prepared : {processor->process_samples(one_bundle, "test"),
                                 processor->seed_samples(one_bundle, "test")}) {
    require_identity(prepared, "a Bundle with one field per input");
    require(prepared.input_seq == 8 && prepared.tensors.size() == 3U &&
                int8_values(prepared.tensors[2]) == kInputs[3].quantized_values(),
            "a Bundle with one field per input keeps its input_seq and its order");
  }

  // Inputs of different frames have no common frame_id; the branches must not invent one.
  each[1].frame_id = 42;
  const Sample different = processor->process_samples(each, "test");
  require(different.frame_id == -1 && different.pts_ns == 1000 && different.stream_id == "camera-3",
          "only the identity that every input shares is kept");

  const auto images = sima_test::quantized_inputs_archive("push_only_images", select({0, 1}));
  options.preprocess_by_input["second"] = stretch();
  const Model two(images.tar_path, options);
  const Sample unnamed = sima_test::input_route(two)->process_tensors(
      {inputs[0], image(640, 480, 90, ImageSpec::PixelFormat::BGR)}, "test");
  require(unnamed.frame_id == -1 && unnamed.pts_ns == -1 && unnamed.stream_id.empty(),
          "a tensor push must not take the identity of its input branches");
}

void test_failed_branch_is_not_reused() {
  const auto archive = sima_test::quantized_inputs_archive("push_failure", select({0, 2}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto processor = sima_test::input_route(model);
  const auto frame = [](int index) {
    return TensorList{image(1280, 720, 40 + index, ImageSpec::PixelFormat::RGB),
                      kInputs[2].values(static_cast<std::size_t>(index))};
  };
  const auto require_frame = [&](int index) {
    const Sample joined = processor->process_tensors(frame(index), "test");
    require(int8_values(joined.tensors[0]).front() == 40 + index &&
                int8_values(joined.tensors[1]) ==
                    kInputs[2].quantized_values(static_cast<std::size_t>(index)),
            "frame " + std::to_string(index) + " has the output of another frame");
  };
  any_values = true;
  require_frame(0);
  int index = 1;
  for (const bool image_fails : {true, false}) {
    require(started.size() == 2U, "both branches must run before the timeout");
    fail_image_branch = image_fails;
    fail_next_branch = true;
    std::string failure;
    try {
      (void)processor->process_tensors(frame(index++), "test");
    } catch (const std::runtime_error& error) {
      failure = error.what();
    }
    require(failure == "Run::run: timeout" && closed_branches >= closed_before_failure + 3 &&
                started.empty(),
            "after a timeout every branch must close, or a late output reaches the next frame: " +
                failure);
    require_frame(index++);
  }
  any_values = false;
  const TensorList inputs = frame(0);

  TensorList unlabelled = inputs;
  unlabelled[0].semantic.image.reset();
  const int closed = closed_branches;
  require_neat_error([&] { (void)processor->process_tensors(unlabelled, "test"); },
                     error_codes::kInputShape, "explicit image format");
  require(closed_branches == closed, "a refused input must leave the running branches alone");
}

void test_queued_frames_release_their_branch() {
  const auto archive = sima_test::quantized_inputs_archive("push_queued", select({0, 2, 3}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto processor = sima_test::input_route(model);
  std::vector<Sample> queued;
  any_values = true;
  for (int frame = 0; frame < 8; ++frame)
    queued.push_back(processor->process_tensors(
        {image(frame % 2 ? 1280 : 320, frame % 2 ? 720 : 240, frame, ImageSpec::PixelFormat::RGB),
         kInputs[2].values(static_cast<std::size_t>(frame)),
         kInputs[3].values(static_cast<std::size_t>(frame + 5))},
        "test"));
  any_values = false;
  for (int frame = 0; frame < 8; ++frame) {
    const auto& tensors = queued[static_cast<std::size_t>(frame)].tensors;
    require(int8_values(tensors[0]).front() == frame &&
                tensors[0].semantic.preprocess->original_width == (frame % 2 ? 1280 : 320) &&
                int8_values(tensors[1]) ==
                    kInputs[2].quantized_values(static_cast<std::size_t>(frame)) &&
                int8_values(tensors[2]) ==
                    kInputs[3].quantized_values(static_cast<std::size_t>(frame + 5)),
            "a queued frame changed when later frames were prepared");
  }
}

// What the MLA reads from a joined frame, one input after the other. The session's own storage
// layout selects the tensors.
std::vector<std::int8_t> mla_input_values(const Model& model, const Sample& joined) {
  namespace sima = pipeline_internal::sima;
  auto nodes = graph_nodes(model.graph());
  std::erase_if(
      nodes, [](const auto& node) { return node->kind() == "Input" || node->kind() == "Output"; });
  sima::ManifestBuildDiagnostics diagnostics;
  auto manifest = render_manifest_from_compiled_contracts(
      compile_node_contracts(nodes, {}, &diagnostics), {}, &diagnostics);
  require(manifest && diagnostics.errors.empty(), "the MLA session does not compile");
  const auto failure = sima::prepare_kernel_stage_recipes(&*manifest, {}, {}, {}, {});
  require(!failure, failure ? failure->message : "");
  sima::finalize_pipeline_storage(*manifest);
  const auto holder = device_buffer(joined);
  auto* buffer = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
  std::vector<std::int8_t> out;
  for (const auto& input : manifest->stages.front().frame_layout->inputs) {
    const auto& source = std::get<simaai::scheduler::client::PhysicalBinding>(input.source);
    simaai::gst::TensorBufferPhysicalBinding pushed;
    std::string error;
    require(simaai::gst::tensor_buffer_physical_binding_at(buffer, source.binding_index, &pushed,
                                                           &error) &&
                source.byte_offset + source.size_bytes <= pushed.size_bytes,
            "the pushed buffer is smaller than what the MLA reads: " + error);
    auto* memory = gst_buffer_peek_memory(buffer, static_cast<guint>(pushed.memory_index));
    GstMapInfo bytes{};
    require(memory && gst_memory_map(memory, &bytes, GST_MAP_READ), "cannot map an MLA input");
    const auto begin = pushed.byte_offset + source.byte_offset;
    const bool fits = begin + source.size_bytes <= bytes.size;
    if (fits) {
      const auto* data = reinterpret_cast<const std::int8_t*>(bytes.data) + begin;
      out.insert(out.end(), data, data + source.size_bytes);
    }
    gst_memory_unmap(memory, &bytes);
    require(fits, "the MLA reads past its input buffer");
  }
  return out;
}

void test_mla_input_layout() {
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const auto frame = image(1280, 720, 40, ImageSpec::PixelFormat::RGB);

  // The model packs image, aux_a, aux_b; the public order is the reverse.
  const auto reversed = sima_test::quantized_inputs_layout_archive(
      "push_reversed", select({0, 2, 3}), sima_test::MlaInputLayout::PackedReversed);
  const Model packed(reversed.tar_path, options);
  require(packed.graph().inputs() == std::vector<std::string>{"aux_b", "aux_a", "image"},
          "the fixture reverses the public inputs");
  const Sample joined = sima_test::input_route(packed)->process_tensors(
      {kInputs[3].values(), kInputs[2].values(), frame}, "test");
  const auto image_bytes = kInputs[0].elements();
  require(joined.tensors.size() == 3U && joined.tensors[0].storage == joined.tensors[1].storage &&
              joined.tensors[0].storage == joined.tensors[2].storage &&
              joined.tensors[0].byte_offset == 0 && joined.tensors[1].byte_offset == image_bytes &&
              joined.tensors[2].byte_offset == image_bytes + 16 &&
              joined.tensors[0].storage->size_bytes == static_cast<std::size_t>(image_bytes + 32),
          "packed inputs must fill one MLA buffer in the model's order");
  require(int8_values(joined.tensors[0]).front() == 40 &&
              int8_values(joined.tensors[1]) == kInputs[2].quantized_values() &&
              int8_values(joined.tensors[2]) == kInputs[3].quantized_values(),
          "each input must be at its place in the MLA buffer");
  const Sample seed = sima_test::input_route(packed)->seed_tensors(
      {kInputs[3].values(), kInputs[2].values(), frame}, "test");
  require(seed.tensors.size() == 3U && seed.tensors[0].storage == seed.tensors[1].storage &&
              seed.tensors[0].storage == seed.tensors[2].storage,
          "the frame that builds the MLA session must have the layout of the pushed frames");

  const auto separate = sima_test::quantized_inputs_layout_archive(
      "push_separate", select({0, 2, 3}), sima_test::MlaInputLayout::Separate);
  const Model distinct(separate.tar_path, options);
  const Sample three = sima_test::input_route(distinct)->process_tensors(
      {frame, kInputs[2].values(), kInputs[3].values()}, "test");
  require(three.tensors.size() == 3U && three.tensors[0].storage != three.tensors[1].storage &&
              three.tensors[1].storage != three.tensors[2].storage &&
              int8_values(three.tensors[2]) == kInputs[3].quantized_values(),
          "a model with one MLA input per tensor gets one buffer per tensor");

  // Five bytes, quantized first or as they are. The MLA reads a block of 16.
  for (const bool direct : {false, true}) {
    const auto narrow = sima_test::quantized_inputs_layout_archive(
        direct ? "push_narrow_direct" : "push_narrow", direct ? select({4, 0}) : select({0, 4}),
        direct ? sima_test::MlaInputLayout::FirstDirect : sima_test::MlaInputLayout::Separate);
    const Model small(narrow.tar_path, options);
    TensorList inputs{frame,
                      direct ? Tensor::from_vector(kInputs[4].quantized_values(), kInputs[4].shape)
                             : kInputs[4].values()};
    if (direct)
      std::swap(inputs[0], inputs[1]);
    const Sample five = sima_test::input_route(small)->process_tensors(inputs, "test");
    const auto read = mla_input_values(small, five);
    const auto expected = kInputs[4].quantized_values();
    const auto begin = direct ? read.begin() : read.end() - 16;
    require(read.size() == static_cast<std::size_t>(image_bytes) + 16U &&
                std::equal(expected.begin(), expected.end(), begin) &&
                int8_values(five.tensors[direct ? 0 : 1]) == expected,
            "a small tensor input keeps its size and values");
  }

  const auto casts = sima_test::quantized_inputs_layout_archive("push_bf16", select({0, 2}),
                                                                sima_test::MlaInputLayout::Bf16);
  const Model floats(casts.tar_path, options);
  bf16_outputs = true;
  const Sample wide =
      sima_test::input_route(floats)->process_tensors({frame, kInputs[2].values()}, "test");
  bf16_outputs = false;
  require(wide.tensors.size() == 2U &&
              wide.tensors[0].storage->size_bytes ==
                  2U * static_cast<std::size_t>(kInputs[0].elements()) &&
              int8_values(wide.tensors[0]).back() ==
                  static_cast<std::int8_t>((2 * kInputs[0].elements() - 1) % 127) &&
              int8_values(wide.tensors[1]).size() == 32U && int8_values(wide.tensors[1])[31] == 31,
          "a BF16 model gets every byte of its inputs");
}

// aux_a and aux_b have the same size, so only their values show a swap.
void test_tensor_input_order() {
  using sima_test::MlaInputLayout;
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  int number = 0;
  for (const auto layout : {MlaInputLayout::PackedReversed, MlaInputLayout::Separate,
                            MlaInputLayout::SeparateReversed, MlaInputLayout::FirstDirect}) {
    for (const std::vector<std::size_t>& order :
         {std::vector<std::size_t>{0, 2, 3}, {2, 0, 3}, {2, 3, 0}}) {
      const bool direct = layout == MlaInputLayout::FirstDirect;
      if (direct && order.front() == 0U)
        continue; // the image needs a Preproc
      const auto archive = sima_test::quantized_inputs_layout_archive(
          "push_order_" + std::to_string(number++), select(order), layout);
      const Model model(archive.tar_path, options);
      TensorList inputs;
      for (const auto& name : model.graph().inputs()) {
        const auto input = std::find_if(kInputs.begin(), kInputs.end(),
                                        [&](const auto& entry) { return entry.name == name; });
        inputs.push_back(name == "image" ? image(1280, 720, 40, ImageSpec::PixelFormat::RGB)
                         : direct && inputs.empty()
                             ? Tensor::from_vector(input->quantized_values(), input->shape)
                             : input->values());
      }
      const Sample joined = sima_test::input_route(model)->process_tensors(inputs, "test");
      require(needs_device_memory(model.graph()), "the MLA session reads device memory");
      // The fixture gives the inputs to the MLA in the order of `order`.
      std::vector<std::int8_t> expected;
      for (const auto i : order) {
        const auto values =
            i == 0U ? std::vector<std::int8_t>(static_cast<std::size_t>(kInputs[0].elements()), 40)
                    : kInputs[i].quantized_values();
        expected.insert(expected.end(), values.begin(), values.end());
      }
      require(mla_input_values(model, joined) == expected,
              archive.tar_path + ": the MLA reads an input from another input's tensor");
    }
  }

  // The MLA program lists the 16-byte tensor ahead of the image.
  const auto swapped = sima_test::quantized_inputs_layout_archive("push_ports", select({0, 2}),
                                                                  MlaInputLayout::PortsReversed);
  const Model ports(swapped.tar_path, options);
  const auto read = mla_input_values(
      ports, sima_test::input_route(ports)->process_tensors(
                 {image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values()}, "test"));
  auto expected = kInputs[2].quantized_values();
  expected.insert(expected.end(), static_cast<std::size_t>(kInputs[0].elements()), 40);
  require(read == expected, "the MLA reads its inputs in the order of its program");

  const auto archive = sima_test::quantized_inputs_archive("push_repeated", select({0, 2, 3}));
  const Model model(archive.tar_path, options);
  repeat_output_name = true;
  std::string message;
  try {
    (void)sima_test::input_route(model)->process_tensors(
        {image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values(),
         kInputs[3].values()},
        "test");
  } catch (const std::runtime_error& error) {
    message = error.what();
  }
  repeat_output_name = false;
  require(message.find("unknown or repeated output 'quantize_aux_a'") != std::string::npos,
          "a branch output that names no input of its own must be refused: " + message);
}

PreprocessRuntimeMeta geometry_of_another_frame() {
  PreprocessRuntimeMeta out;
  out.original_width = out.original_height = 640;
  out.resized_width = out.resized_height = 640;
  out.scaled_width = out.scaled_height = 640;
  out.resize_mode = "stretch";
  return out;
}

// A direct input that is one memory of a buffer with several, as a model output can be, and that
// has the geometry of another frame.
void test_direct_view_of_a_shared_buffer() {
  const auto values = kInputs[4].quantized_values();
  const Tensor other = Tensor::from_vector(std::vector<std::int8_t>(16, 99), {16});
  std::vector<std::int8_t> padded(16, 0);
  std::copy(values.begin(), values.end(), padded.begin());
  Tensor view = Tensor::from_vector(padded, {16});
  GstBuffer* both = gst_buffer_new();
  gst_buffer_append_memory(both, gst_buffer_get_memory(buffer_of(other), 0U));
  gst_buffer_append_memory(both, gst_buffer_get_memory(buffer_of(view), 0U));
  const auto wrong = geometry_of_another_frame();
  require(write_simaai_preprocess_meta(both, wrong), "cannot write the metadata of the view");
  const auto storage = std::make_shared<Storage>(*view.storage);
  storage->holder =
      std::shared_ptr<void>(gst_sample_new(both, nullptr, nullptr, nullptr),
                            [first = other.storage, second = view.storage](void* held) {
                              gst_sample_unref(static_cast<GstSample*>(held));
                            });
  gst_buffer_unref(both);
  storage->sima_segments = {{"first", 16U}, {"second", 16U}};
  view.storage = storage;
  view.shape = kInputs[4].shape;
  view.strides_bytes = pipeline_internal::contiguous_strides_bytes(view.shape, 1);
  view.route.memory_index = 1;
  view.route.segment_name = "second";
  view.semantic.preprocess = wrong;

  const auto archive = sima_test::quantized_inputs_layout_archive(
      "push_direct_view", select({4, 0}), sima_test::MlaInputLayout::FirstDirect);
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const Sample joined = sima_test::input_route(model)->process_tensors(
      {view, image(1280, 720, 40, ImageSpec::PixelFormat::RGB)}, "test");
  const auto read = mla_input_values(model, joined);
  require(std::equal(padded.begin(), padded.end(), read.begin()),
          "the MLA reads another memory of the pushed buffer: " + std::to_string(read.front()));
  const auto holder = device_buffer(joined);
  const auto meta =
      read_simaai_preprocess_meta(gst_sample_get_buffer(static_cast<GstSample*>(holder.get())));
  require(meta && meta->original_width == 1280 && meta->original_height == 720 &&
              meta->pad_top == 140,
          "the frame must have the geometry of the listed image");
  const auto kept = read_simaai_preprocess_meta(buffer_of(view));
  require(kept && kept->original_width == 640, "the caller's buffer must not change");
}

// Tensors pulled from another model carry the geometry of its frame. The pushed frame has the one
// of the listed image that the MLA takes first, wherever the tensors are.
void test_tensor_geometry_does_not_describe_the_frame() {
  using sima_test::MlaInputLayout;
  const auto wrong = geometry_of_another_frame();
  int number = 0;
  // The last member: a direct input carries that geometry too.
  for (const auto& [layout, order, stale_direct] :
       std::vector<std::tuple<MlaInputLayout, std::vector<std::size_t>, bool>>{
           {MlaInputLayout::FirstDirect, {3, 2, 0}, false},
           {MlaInputLayout::FirstDirect, {3, 2, 0}, true},
           {MlaInputLayout::FirstDirect, {3, 0, 2}, true},
           {MlaInputLayout::Separate, {2, 0}, false},
           {MlaInputLayout::Separate, {0, 2}, false},
           {MlaInputLayout::PackedReversed, {0, 3, 2}, false},
           {MlaInputLayout::FirstDirect, {3, 2, 0, 1}, false},
           {MlaInputLayout::FirstDirect, {3, 1, 0}, true},
           {MlaInputLayout::Separate, {2, 0, 1}, false}}) {
    const std::string at = "case " + std::to_string(number) + ": ";
    auto mla_order = order;
    if (layout == MlaInputLayout::PackedReversed)
      std::reverse(mla_order.begin(), mla_order.end());
    const auto archive = sima_test::quantized_inputs_layout_archive(
        "push_geometry_" + std::to_string(number++), select(mla_order), layout);
    Model::Options options;
    TensorList inputs;
    std::optional<std::size_t> first_image;
    for (const auto i : order) {
      if (i < 2U) {
        options.preprocess_by_input[kInputs[i].name] = i == 0U ? letterbox() : stretch();
        inputs.push_back(i == 0U ? image(1280, 720, 40, ImageSpec::PixelFormat::RGB)
                                 : image(800, 480, 90, ImageSpec::PixelFormat::BGR));
        first_image = first_image.value_or(i);
        continue;
      }
      const bool direct = layout == MlaInputLayout::FirstDirect && inputs.empty();
      inputs.push_back(direct ? Tensor::from_vector(kInputs[i].quantized_values(), kInputs[i].shape)
                              : kInputs[i].values());
      if (direct && !stale_direct)
        continue;
      inputs.back().semantic.preprocess = wrong;
      require(write_simaai_preprocess_meta(buffer_of(inputs.back()), wrong),
              "cannot write the metadata of a tensor input");
    }
    const Model model(archive.tar_path, options);
    const Sample joined = sima_test::input_route(model)->process_tensors(inputs, "test");
    const auto holder = device_buffer(joined);
    const auto meta =
        read_simaai_preprocess_meta(gst_sample_get_buffer(static_cast<GstSample*>(holder.get())));
    require(meta.has_value(), at + "the frame has no geometry");
    require(meta->original_width == (first_image == 0U ? 1280 : 800) &&
                meta->original_height == (first_image == 0U ? 720 : 480) &&
                meta->pad_top == (first_image == 0U ? 140 : 0),
            at + "the frame has the geometry of a tensor input: " +
                std::to_string(meta->original_width) + "x" + std::to_string(meta->original_height));
    for (const auto& tensor : joined.tensors)
      require(!tensor.semantic.preprocess || tensor.semantic.preprocess->original_width != 640,
              at + "a tensor of the frame keeps the geometry of another frame");
    // Without a geometry from the image, the frame has none.
    images_have_geometry = false;
    const Sample plain = sima_test::input_route(model)->process_tensors(inputs, "test");
    images_have_geometry = true;
    require(
        !read_simaai_preprocess_meta(
            gst_sample_get_buffer(static_cast<GstSample*>(device_buffer(plain).get()))) &&
            std::none_of(plain.tensors.begin(), plain.tensors.end(),
                         [](const auto& tensor) { return tensor.semantic.preprocess.has_value(); }),
        at + "the frame has the geometry of a tensor input although the image has none");
    for (std::size_t k = 0; k < order.size(); ++k) {
      if (order[k] < 2U || !inputs[k].semantic.preprocess)
        continue;
      const auto kept = read_simaai_preprocess_meta(buffer_of(inputs[k]));
      require(inputs[k].semantic.preprocess->original_width == 640 && kept &&
                  kept->original_width == 640,
              at + "the caller's tensor must not change");
    }
  }
}

// One tensor input has the caps of its own shape, several have those of a tensor set.
void test_branch_caps() {
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  int number = 0;
  for (const auto layout :
       {sima_test::MlaInputLayout::Separate, sima_test::MlaInputLayout::PackedReversed,
        sima_test::MlaInputLayout::Bf16}) {
    bf16_outputs = layout == sima_test::MlaInputLayout::Bf16;
    for (const std::vector<std::size_t>& others :
         {std::vector<std::size_t>{2}, {5}, {6}, {2, 3}, {5, 6}}) {
      std::vector<std::size_t> indices{0};
      indices.insert(indices.end(), others.begin(), others.end());
      const auto archive = sima_test::quantized_inputs_layout_archive(
          "push_caps_" + std::to_string(number++), select(indices), layout);
      const Model model(archive.tar_path, options);
      TensorList inputs;
      for (const auto& name : model.graph().inputs())
        inputs.push_back(name == "image"
                             ? image(1280, 720, 40, ImageSpec::PixelFormat::RGB)
                             : std::find_if(kInputs.begin(), kInputs.end(), [&](const auto& entry) {
                                 return entry.name == name;
                               })->values());
      const auto joined = sima_test::input_route(model)->process_tensors(inputs, "test");
      require(joined.tensors.size() == inputs.size(), "the branch must run once it links");
    }
  }
  bf16_outputs = false;
}

// A CPU tensor is refused as on the route without preprocess_by_input, and build() without inputs
// makes tensors that every branch takes.
void test_input_memory() {
  for (const auto layout : {sima_test::MlaInputLayout::Separate, sima_test::MlaInputLayout::Bf16}) {
    bf16_outputs = layout == sima_test::MlaInputLayout::Bf16;
    const auto archive = sima_test::quantized_inputs_layout_archive(
        bf16_outputs ? "push_memory_cast" : "push_memory_quant", select({0, 2, 3}), layout);
    Model::Options options;
    require(needs_device_memory(Model(archive.tar_path, options).graph()),
            "the route without preprocess_by_input needs device memory");
    options.preprocess_by_input["image"] = letterbox();
    Model model(archive.tar_path, options);
    const TensorList inputs{image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values(),
                            kInputs[3].values()};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      TensorList one_on_cpu = inputs;
      one_on_cpu[i] = inputs[i].clone();
      std::string message;
      try {
        (void)sima_test::input_route(model)->process_tensors(one_on_cpu, "test");
      } catch (const std::runtime_error& error) {
        message = error.what();
      }
      require(message.find("CPU-backed Tensor") != std::string::npos,
              "input " + std::to_string(i) + " in CPU memory must be refused: " + message);
    }

    image_branches.clear();
    prepared_frames = 0;
    zeros_expected = true;
    ::mallopt(M_PERTURB, 0x5a); // no allocation is zero by chance
    std::string message;
    try {
      (void)model.build();
    } catch (const std::exception& error) { // The MLA session needs a device.
      message = error.what();
    }
    ::mallopt(M_PERTURB, 0);
    zeros_expected = false;
    require(image_branches.size() == 1U && prepared_frames == 1,
            "build() without inputs must prepare one frame: " + message);
  }
  bf16_outputs = false;
}

// The MLA reads this input as it is, so its type and shape must be the model's.
void test_wrong_tensor_for_the_mla_is_refused() {
  const auto archive = sima_test::quantized_inputs_layout_archive(
      "push_wrong_direct", select({4, 0}), sima_test::MlaInputLayout::FirstDirect);
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto frame = image(1280, 720, 40, ImageSpec::PixelFormat::RGB);
  const std::vector<std::int8_t> seven(7, 1), five(5, 1);
  for (const auto& wrong : {kInputs[4].values(), Tensor::from_vector(seven, {1, 7, 1, 1}),
                            Tensor::from_vector(five, {1, 1, 5, 1})}) {
    bool refused = false;
    try {
      (void)sima_test::input_route(model)->process_tensors({wrong, frame}, "test");
    } catch (const NeatError& error) {
      refused = std::string(error.what()).find("narrow") != std::string::npos;
    }
    require(refused, "a tensor of another type or shape must be refused by name");
  }
}

void test_wrong_branch_output_is_refused() {
  const auto archive = sima_test::quantized_inputs_archive("push_wrong_size", select({0, 2}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  output_padding = 1U;
  std::string message;
  try {
    (void)sima_test::input_route(model)->process_tensors(
        {image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values()}, "test");
  } catch (const std::runtime_error& error) {
    message = error.what();
  }
  output_padding = 0U;
  require(message.find("the MLA reads 1228800") != std::string::npos,
          "an output that does not fit the MLA input must be refused: " + message);
}

void test_runs_that_share_a_graph() {
  const auto archive = sima_test::quantized_inputs_archive("push_shared", select({0, 2}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto processor = sima_test::input_route(model);
  branches_overlapped = false;
  std::atomic<int> wrong = 0;
  const auto push = [&](int value) {
    for (int frame = 0; frame < 10; ++frame) {
      try {
        const Sample joined = processor->process_tensors(
            {image(320, 240, value, ImageSpec::PixelFormat::RGB), kInputs[2].values()}, "test");
        wrong += int8_values(joined.tensors[0]).front() != value;
      } catch (const std::exception&) {
        ++wrong;
      }
    }
  };
  std::thread other(push, 20);
  push(30);
  other.join();
  require(wrong == 0 && !branches_overlapped, "two Runs used the same input branches at once");

  const int closed = closed_branches;
  runtime::RunCore core;
  core.pipeline.input_route_processor = processor;
  core.close();
  require(closed_branches > closed, "closing a Run must close its input branches");
}

void test_boxdecode_uses_the_listed_image() {
  const auto archive = sima_test::detector_with_tensor_input("push_detector");
  Model::Options options;
  options.preprocess_by_input["images"] = letterbox();
  options.decode_type = BoxDecodeType::YoloV8Seg;
  options.top_k = 100;
  const Model model(archive.tar_path, options);
  const auto plan = internal::ModelAccess::frame_preprocess_plan(model);
  require(plan.mla_contract.width == 640 && plan.mla_contract.height == 640 &&
              plan.effective.resize.mode == ResizeMode::Letterbox,
          "BoxDecode takes the size and resize of the listed image");

  // The MLA session reads the geometry from the first tensor, here not the image.
  ContractCompileInput input;
  input.ingress.ingress_sample = sima_test::input_route(model)->process_tensors(
      {kInputs[2].values(), image(1280, 720, 40, ImageSpec::PixelFormat::RGB)}, "test");
  const auto& meta = input.ingress.ingress_sample->tensors.front().semantic.preprocess;
  require(meta && meta->original_width == 1280 && meta->pad_top == 140,
          "the geometry of the image must reach the MLA session");
  pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
  (void)compile_node_contracts(graph_nodes(model.graph()), input, &diagnostics);
  require(diagnostics.errors.empty(),
          "BoxDecode refused the model: " +
              (diagnostics.errors.empty() ? std::string() : diagnostics.errors.front()));
}

// A class map of the frame's size leaves out the padding of the letterboxed image.
void test_class_map_leaves_out_the_padding() {
  const auto archive = sima_test::segmenter_with_tensor_input("push_segmenter", select({0, 2}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  options.semantic_segmentation.enable = true;
  options.semantic_segmentation.output_width = 1280;
  options.semantic_segmentation.output_height = 720;
  const Model model(archive.tar_path, options);
  const auto& window = internal::ModelAccess::class_map_window(model);
  require(window && window->full_width == 1280 && window->full_height == 1280 &&
              window->first_element == 280 * 1280 && window->placed_x == 0 &&
              window->placed_y == 140 && window->placed_width == 640 &&
              window->placed_height == 360,
          "the class map must be rows 280-999 of a 1280x1280 decode");
}

// A class map of the frame's size follows one image, so it needs a single letterboxed one.
void test_class_map_refuses_two_letterboxed_images() {
  const auto archive = sima_test::segmenter_with_tensor_input("push_two_maps", select({0, 1}));
  const auto options = [](int width, int height, const PreprocessOptions& second) {
    Model::Options out;
    out.preprocess_by_input["image"] = letterbox();
    out.preprocess_by_input["second"] = second;
    out.semantic_segmentation.enable = true;
    out.semantic_segmentation.output_width = width;
    out.semantic_segmentation.output_height = height;
    return out;
  };
  for (const auto& second : {letterbox(), stretch()})
    require_neat_error([&] { const Model model(archive.tar_path, options(1280, 720, second)); },
                       error_codes::kPipelineShape, "aligns a 1280x720 class map with one image");

  // A map of the whole canvas needs no alignment, and neither do stretched images.
  auto stretched = options(1280, 720, stretch());
  stretched.preprocess_by_input["image"] = stretch();
  for (const auto& accepted :
       {options(0, 0, letterbox()), options(640, 640, letterbox()), stretched}) {
    const Model model(archive.tar_path, accepted);
    require(!internal::ModelAccess::class_map_window(model), "this class map needs no window");
  }
  // 640x640 is the canvas of the first image, although the second one would be letterboxed.
  const auto wide = sima_test::segmenter_with_tensor_input(
      "push_wide_map", {kInputs[0], {"second", {1, 320, 640, 3}, 50.0, 5}});
  const Model model(wide.tar_path, options(640, 640, letterbox()));
  require(!internal::ModelAccess::class_map_window(model), "a canvas map needs no window");
}

// The execution settings of the Model, or of its route, reach the Preproc of a listed input.
void test_execution_settings_reach_the_branches() {
  const auto archive = sima_test::quantized_inputs_archive("push_execution", select({0, 2}));
  const TensorList inputs{image(1280, 720, 40, ImageSpec::PixelFormat::RGB), kInputs[2].values()};
  const auto refusal = [&](const Model::Options& options, const Model::RouteOptions& route) {
    const Model model(archive.tar_path, options);
    try {
      (void)sima_test::input_route(model, route)->process_tensors(inputs, "test");
    } catch (const std::exception& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  require(refusal(options, {}).empty(), "the default settings must run");
  Model::RouteOptions cpu;
  cpu.processcvu.pre_run_target = "CPU";
  require_contains(refusal(options, cpu), "Supported target(s): DSP", "route setting");
  options.advanced_execution.preprocess_target = "CPU";
  require_contains(refusal(options, {}), "Supported target(s): DSP", "model setting");
}

void test_boxdecode_refuses_two_images() {
  const auto archive = sima_test::quantized_inputs_archive("push_two_boxes", select({0, 1}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  options.preprocess_by_input["second"] = stretch();
  options.decode_type = BoxDecodeType::YoloV8;
  require_neat_error([&] { const Model model(archive.tar_path, options); },
                     error_codes::kPipelineShape, "BoxDecode maps boxes with one image's geometry");
}

void test_benchmark_inputs() {
  const auto archive = sima_test::quantized_inputs_archive("push_benchmark", select({0, 2, 3}));
  Model::Options options;
  options.preprocess_by_input["image"] = letterbox();
  const Model model(archive.tar_path, options);
  const auto shape = [&](const BenchmarkOptions& benchmark, std::size_t input) {
    return internal::synthetic_benchmark_input_specs(model, benchmark).at(input).shape;
  };
  require(shape({}, 0U) == std::vector<std::int64_t>{640, 640, 3},
          "the synthetic image takes the size of the model input");
  BenchmarkOptions sized;
  sized.original_width = 1280;
  sized.original_height = 720;
  require(shape(sized, 0U) == std::vector<std::int64_t>{720, 1280, 3},
          "the synthetic image takes the original size");
  const auto specs = model.input_specs();
  require(shape(sized, 1U) == specs[1].shape && shape(sized, 2U) == specs[2].shape,
          "a tensor input keeps its shape");
}

// Each of the two branches takes at least 1 ms.
void test_benchmark_latency_includes_the_input_branches() {
  const auto archive = sima_test::quantized_inputs_archive("push_latency", select({1, 2}));
  Model::Options options;
  options.preprocess_by_input["second"] = stretch();
  Model model(archive.tar_path, options);
  BenchmarkOptions benchmark;
  benchmark.num_samples = 5;
  benchmark.min_duration_ms = 0;
  any_values = true;
  const auto report = model.benchmark(benchmark);
  any_values = false;
  require(report.latency_ms >= 2.0 && report.latency_p50_ms >= 2.0 &&
              report.latency_p99_ms >= report.latency_p50_ms,
          "the latency leaves out the input branches: " + std::to_string(report.latency_ms));
}

} // namespace

RUN_TEST("unit_model_per_input_push_test", ([] {
           test_letterboxed_image_and_tensors();
           test_two_images_with_their_own_settings();
           test_pushed_sample_identity();
           test_failed_branch_is_not_reused();
           test_queued_frames_release_their_branch();
           test_mla_input_layout();
           test_tensor_input_order();
           test_direct_view_of_a_shared_buffer();
           test_tensor_geometry_does_not_describe_the_frame();
           test_input_memory();
           test_branch_caps();
           test_wrong_tensor_for_the_mla_is_refused();
           test_wrong_branch_output_is_refused();
           test_runs_that_share_a_graph();
           test_boxdecode_uses_the_listed_image();
           test_class_map_leaves_out_the_padding();
           test_class_map_refuses_two_letterboxed_images();
           test_execution_settings_reach_the_branches();
           test_boxdecode_refuses_two_images();
           test_benchmark_inputs();
           test_benchmark_latency_includes_the_input_branches();
         }));
