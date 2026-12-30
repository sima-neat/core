#include "pipeline/internal/sima/BoxDecodeKernelAdmission.h"
#include "support/legacy_input_memory_policy.h"
#include "support/trace_probe.h"
#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "graph/Graph.h"
#include "graph/GraphBuild.h"
#include "graph/StageExecutor.h"
#include "graph/nodes/StageNode.h"
#include "model/internal/ModelInternal.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Run.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "support/cold_contract_gst_init.h"
#include "pipeline/RunExport.h"
#include "pipeline/runtime/EdgeMetrics.h"
#include "pipeline/runtime/EdgeRouter.h"
#include "pipeline/runtime/LttngMetricsCollector.h"
#include "pipeline/runtime/RunInternal.h"
#include "test_main.h"
#include "model_archive_test_utils.h"
#include "perf/process_cpu_metrics.h"
#include "test_utils.h"

#include <gst/allocators/gstdmabuf.h>
#include <gst/gst.h>
#include <nlohmann/json.hpp>
#include <simaai/trace/sima_neat_metrics_tp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <iostream>
#include <new>

// Fails one chosen allocation of the thread that armed it; other threads are never affected.
namespace {
thread_local long allocations_before_failure = -1;
thread_local bool allocation_failed = false;
} // namespace

void* operator new(std::size_t size) {
  if (allocations_before_failure >= 0 && allocations_before_failure-- == 0) {
    allocation_failed = true;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(size == 0 ? 1 : size)) {
    return memory;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  return ::operator new(size);
}
void operator delete(void* memory) noexcept {
  std::free(memory);
}
void operator delete[](void* memory) noexcept {
  std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}
void operator delete[](void* memory, std::size_t) noexcept {
  std::free(memory);
}

namespace {

constexpr int kSamples = 4;
constexpr int kTimeoutMs = 5000;

class PassThroughStage final : public simaai::neat::graph::StageExecutor {
public:
  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    out_port_ = ports.only_output();
  }

  void on_input(simaai::neat::graph::StageMsg&& msg,
                std::vector<simaai::neat::graph::StageOutMsg>& out) override {
    out.push_back(
        simaai::neat::graph::StageOutMsg{.out_port = out_port_, .sample = std::move(msg.sample)});
  }

private:
  simaai::neat::graph::PortId out_port_ = simaai::neat::graph::kInvalidPort;
};

std::shared_ptr<simaai::neat::graph::Node> make_graph_pass_node(const std::string& label) {
  using simaai::neat::graph::PortDesc;
  using simaai::neat::graph::nodes::StageNode;
  StageNode::StageExecutorFactory factory = [] { return std::make_unique<PassThroughStage>(); };
  std::vector<PortDesc> inputs = {PortDesc{.name = "in", .spec = simaai::neat::OutputSpec{}}};
  std::vector<PortDesc> outputs = {PortDesc{.name = "out", .spec = simaai::neat::OutputSpec{}}};
  return std::make_shared<StageNode>("PassThrough", std::move(factory), std::move(inputs),
                                     std::move(outputs), label);
}

std::string join_failures(const std::vector<std::string>& failures) {
  std::ostringstream out;
  out << failures.size() << " benchmark measurement contract check(s) failed:";
  for (const auto& failure : failures) {
    out << "\n  - " << failure;
  }
  return out.str();
}

simaai::neat::Run make_benchmark_style_rgb_run(const simaai::neat::Tensor& seed) {
  using namespace simaai::neat;

  Graph graph;
  InputOptions src_opt;
  src_opt.payload_type = PayloadType::Image;
  src_opt.format = FormatTag::RGB;
  src_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  src_opt.max_width = 16;
  src_opt.max_height = 16;
  src_opt.max_depth = 3;
  graph.add(nodes::Input(src_opt));
  graph.add(nodes::Output(OutputOptions::EveryFrame(32)));

  RunOptions run_opt;
  run_opt.queue_depth = 8;
  run_opt.overflow_policy = OverflowPolicy::Block;
  run_opt.output_memory = OutputMemory::Owned;
  run_opt.advanced.copy_input = true;
  return graph.build(TensorList{seed}, run_opt);
}

simaai::neat::MeasureOptions make_fast_measure_options(int logical_batch_size = 1) {
  simaai::neat::MeasureOptions opt;
  opt.duration_ms = 1;
  opt.warmup_ms = 0;
  opt.timeout_ms = kTimeoutMs;
  opt.include_plugin_latency = false;
  opt.include_edge_latency = false;
  opt.include_message_latency = false;
  opt.include_power = false;
  opt.logical_batch_size = logical_batch_size;
  return opt;
}

simaai::neat::Tensor make_rgb_input(int frame) {
  return make_color_tensor(16, 16, simaai::neat::ImageSpec::PixelFormat::RGB,
                           static_cast<std::uint8_t>(0x40 + frame));
}

simaai::neat::Sample make_keyed_sample(int frame) {
  simaai::neat::Sample sample =
      simaai::neat::sample_from_tensors(simaai::neat::TensorList{make_rgb_input(frame)});
  sample.frame_id = frame;
  sample.stream_id = "benchmark-contract";
  return sample;
}

simaai::neat::MeasureReport make_complete_measure_report(int samples, int logical_batch_size) {
  simaai::neat::MeasureReport report;
  report.elapsed_s = 2.0;
  report.outputs = samples;
  report.options.logical_batch_size = logical_batch_size;
  report.counters.inputs_pushed = static_cast<std::uint64_t>(samples);
  report.counters.outputs_ready = static_cast<std::uint64_t>(samples);
  report.counters.outputs_pulled = static_cast<std::uint64_t>(samples);
  report.latency_samples_collected = true;
  report.end_to_end.count = static_cast<std::size_t>(samples);
  report.end_to_end.avg_ms = 3.25;
  report.end_to_end.p50_ms = 3.0;
  report.end_to_end.p90_ms = 3.5;
  report.end_to_end.p95_ms = 3.75;
  report.end_to_end.p99_ms = 4.0;
  report.end_to_end.max_ms = 4.25;
  report.throughput_batches_per_s = 10.0;
  report.throughput_inferences_per_s =
      report.throughput_batches_per_s * static_cast<double>(logical_batch_size);
  return report;
}

bool throws_benchmark_projection_error(const simaai::neat::MeasureReport& latency,
                                       const simaai::neat::MeasureReport& throughput,
                                       int latency_samples, int throughput_samples,
                                       const std::string& needle) {
  try {
    (void)simaai::neat::internal::build_benchmark_report_from_measurements(
        latency, throughput, latency_samples, latency_samples, throughput_samples, {});
  } catch (const std::exception& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

bool throws_benchmark_projection_error(const simaai::neat::MeasureReport& latency,
                                       const simaai::neat::MeasureReport& throughput,
                                       int expected_samples, const std::string& needle) {
  return throws_benchmark_projection_error(latency, throughput, expected_samples, expected_samples,
                                           needle);
}

void require_near(double actual, double expected, const std::string& label) {
  require(std::isfinite(actual) && std::abs(actual - expected) <= 1e-9,
          label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

simaai::neat::ResolvedPreprocessPlan make_benchmark_preprocess_plan() {
  using namespace simaai::neat;
  ResolvedPreprocessPlan plan;
  plan.effective.resize.enable = AutoFlag::On;
  plan.effective.resize.width = 640;
  plan.effective.resize.height = 640;
  plan.effective.resize.mode = ResizeMode::Stretch;
  plan.effective.normalize.enable = AutoFlag::On;
  plan.effective.layout_convert.perm = {2, 0, 1};
  plan.mla_contract.width = 640;
  plan.mla_contract.height = 640;
  return plan;
}

void process_cpu_window_reports_cost_separately_from_utilization() {
  // Two and a half CPU cores busy for half a second is 1.25 CPU seconds,
  // not 0.5 seconds and not "250% of the whole board".
  const sima_perf::ProcessCpuMetrics metrics{100, 0.5, 1.0, 0.25};
  require_near(metrics.fps(), 200.0, "matching-window FPS");
  require_near(metrics.user_us_per_frame(), 10000.0, "user CPU/frame");
  require_near(metrics.system_us_per_frame(), 2500.0, "system CPU/frame");
  require_near(metrics.cpu_us_per_frame(), 12500.0, "total CPU/frame");
  require_near(metrics.average_busy_cores(), 2.5, "average busy cores");

  const sima_perf::ProcessCpuMetrics empty;
  require_near(empty.fps(), 0.0, "empty FPS");
  require_near(empty.cpu_us_per_frame(), 0.0, "empty CPU/frame");
  require_near(empty.average_busy_cores(), 0.0, "empty busy cores");

  const sima_perf::ProcessCpuWindow window;
  const auto sampled = window.finish(0);
  require(sampled.frames == 0 && sampled.wall_seconds > 0.0 && sampled.user_seconds >= 0.0 &&
              sampled.system_seconds >= 0.0,
          "live process snapshots should produce monotonic CPU and wall deltas");
}

void benchmark_options_api_is_additive() {
  using namespace simaai::neat;
  require(!BenchmarkOptions{}.include_mla_layer_stats, "MLA layer profiling must be opt-in");
  require(!BenchmarkOptions{}.include_mla_stage_stats, "MLA stage profiling must be opt-in");
  require(BenchmarkOptions{}.inputs.empty(), "benchmark inputs must default to synthetic");
  using OptionsOverload = BenchmarkReport (Model::*)(const BenchmarkOptions&);
  using SamplesOverload = BenchmarkReport (Model::*)(int);
  using LegacyOverload = BenchmarkReport (Model::*)(int, bool);
  using BooleanOverload = BenchmarkReport (Model::*)(bool);

  require(static_cast<OptionsOverload>(&Model::benchmark) != nullptr,
          "BenchmarkOptions overload should be available");
  require(static_cast<SamplesOverload>(&Model::benchmark) != nullptr,
          "benchmark(int) overload should be available");
  // The plugin-latency overloads are deprecated but remain until removal.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  require(static_cast<LegacyOverload>(&Model::benchmark) != nullptr,
          "legacy benchmark(int, bool) overload should remain available");
  require(static_cast<BooleanOverload>(&Model::benchmark) != nullptr,
          "legacy benchmark(bool) overload should remain available");
#pragma GCC diagnostic pop
}

void synthetic_benchmark_rejects_planar_images() {
  using namespace simaai::neat;
  TensorSpec spec;
  spec.shape = {10, 18};
  spec.dtypes = {TensorDType::UInt8};
  for (const auto format :
       {ImageSpec::PixelFormat::NV12, ImageSpec::PixelFormat::NV16, ImageSpec::PixelFormat::I420}) {
    spec.image_format = format;
    bool rejected = false;
    try {
      internal::validate_synthetic_benchmark_image_format(spec);
    } catch (const std::runtime_error& error) {
      rejected = std::string(error.what()) ==
                 "Model::benchmark: planar image input specs are not supported by the synthetic "
                 "benchmark";
    }
    require(rejected, "synthetic benchmarks must reject every unsupported planar image format");
  }
  for (const auto format :
       {ImageSpec::PixelFormat::RGB, ImageSpec::PixelFormat::BGR, ImageSpec::PixelFormat::GRAY8}) {
    spec.image_format = format;
    internal::validate_synthetic_benchmark_image_format(spec);
  }
  spec.image_format.reset();
  internal::validate_synthetic_benchmark_image_format(spec);
}

// Spec errors for a model beyond the memory-slot limit surface before any device allocation, in
// spec order, and an unrepresentable total is rejected instead of wrapping.
void many_synthetic_inputs_validate_specs_before_allocating() {
  using namespace simaai::neat;
  const std::size_t count = gst_buffer_get_max_memory() + 1;
  const auto valid_specs = [&](std::int64_t elements) {
    std::vector<TensorSpec> specs(count);
    for (TensorSpec& spec : specs) {
      spec.shape = {elements};
      spec.dtypes = {TensorDType::UInt8};
    }
    return specs;
  };
  const auto error_of = [](const std::vector<TensorSpec>& specs) {
    try {
      internal::make_synthetic_benchmark_tensors(specs);
    } catch (const std::runtime_error& error) {
      return std::string(error.what());
    }
    return std::string();
  };

  std::vector<TensorSpec> specs = valid_specs(8);
  specs[count / 2].shape.clear();
  require(error_of(specs).find("input_specs() entry has empty shape") != std::string::npos,
          "an empty shape in the middle of the inputs must be rejected");

  specs = valid_specs(8);
  specs[1].shape = {0};
  specs[count - 1].dtypes.clear();
  require(error_of(specs).find("must provide concrete dimensions") != std::string::npos,
          "the earlier invalid spec must be the one reported");

  specs = valid_specs(std::int64_t{1} << 60);
  require(error_of(specs).find("synthetic input byte size is too large") != std::string::npos,
          "an unrepresentable total byte size must be rejected");

  specs[2].shape.clear();
  require(error_of(specs).find("input_specs() entry has empty shape") != std::string::npos,
          "an invalid spec must be reported before the total size is checked");
}

simaai::neat::BenchmarkOptions make_benchmark_source_options(int width, int height) {
  simaai::neat::BenchmarkOptions options;
  options.original_width = width;
  options.original_height = height;
  return options;
}

simaai::neat::Tensor make_provided_tensor(
    simaai::neat::TensorDType dtype, std::vector<int64_t> shape,
    std::optional<simaai::neat::ImageSpec::PixelFormat> image_format = std::nullopt) {
  using namespace simaai::neat;
  const std::size_t element_bytes =
      dtype == TensorDType::UInt8 ? 1U : (dtype == TensorDType::BFloat16 ? 2U : 4U);
  std::size_t bytes = element_bytes;
  for (const int64_t dim : shape) {
    bytes *= static_cast<std::size_t>(dim);
  }
  Tensor tensor;
  tensor.storage = make_cpu_owned_storage(bytes);
  tensor.device = {DeviceType::CPU, 0};
  tensor.dtype = dtype;
  tensor.shape = std::move(shape);
  if (image_format.has_value()) {
    tensor.semantic.image = ImageSpec{*image_format, ""};
    tensor.layout = TensorLayout::HWC;
  }
  return tensor;
}

// Returns the error message when `check` throws NeatError with misconfig.input_shape.
std::string input_shape_error(const std::function<void()>& check) {
  try {
    check();
  } catch (const simaai::neat::NeatError& error) {
    require(error.report().error_code == "misconfig.input_shape",
            std::string("input mismatch must use misconfig.input_shape, got ") +
                error.report().error_code);
    return error.what();
  }
  return {};
}

bool contains(const std::string& text, const std::string& needle) {
  return text.find(needle) != std::string::npos;
}

// A model with more inputs than GStreamer's memory-slot limit must still push as one device
// memory, so the synthetic inputs are views of a single allocation.
void synthetic_inputs_beyond_the_memory_slot_limit_share_one_device_allocation() {
  using namespace simaai::neat;
  sima_test::initialize_cold_contract_gstreamer();

  constexpr std::int64_t kSlotAlignment = 4096;
  const std::size_t slot_limit = gst_buffer_get_max_memory();
  // Mixed dtypes and small sizes, none of which fills a slot.
  const auto make_specs = [](std::size_t count) {
    const TensorDType dtypes[] = {TensorDType::BFloat16, TensorDType::UInt8, TensorDType::Float32};
    std::vector<TensorSpec> specs(count);
    for (std::size_t i = 0; i < count; ++i) {
      specs[i].shape = {static_cast<std::int64_t>(3 + (i * 5) % 11)};
      specs[i].dtypes = {dtypes[i % 3]};
    }
    return specs;
  };

  const std::vector<TensorSpec> specs = make_specs(slot_limit + 1);
  const TensorList tensors = internal::make_synthetic_benchmark_tensors(specs);
  require(tensors.size() == specs.size(), "synthetic inputs must keep one tensor per spec");

  Sample input = sample_from_tensors(tensors);
  input.payload_type = PayloadType::Tensor;
  input.media_type = "application/vnd.simaai.tensor";
  std::string detail;
  const std::shared_ptr<void> envelope =
      pipeline_internal::sample_to_gst_envelope_holder(input, &detail, /*allow_zero_copy=*/true);
  require(envelope != nullptr, "synthetic inputs must fit one tensor-set envelope: " + detail);
  auto* sample = static_cast<GstSample*>(envelope.get());
  GstBuffer* buffer = GST_IS_SAMPLE(sample) ? gst_sample_get_buffer(sample) : nullptr;
  require(buffer != nullptr && gst_buffer_n_memory(buffer) == 1U,
          "synthetic inputs must travel as exactly one memory");
  GstMemory* memory = gst_buffer_peek_memory(buffer, 0U);
  require(gst_is_dmabuf_memory(memory), "synthetic inputs must travel as DMA-BUF memory");
  const auto& holder = tensors.front().storage->holder;
  auto* shared_sample = static_cast<GstSample*>(holder.get());
  require(memory == gst_buffer_peek_memory(gst_sample_get_buffer(shared_sample), 0U),
          "the envelope must reference the inputs' own memory, not a copy");

  for (const Tensor& tensor : tensors) {
    require(tensor.storage && tensor.storage->holder == holder,
            "all synthetic inputs must share one storage holder");
  }

  std::int64_t previous_end = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& tensor = tensors[i];
    const std::string label = "synthetic input " + std::to_string(i) + ": ";
    require(tensor.dtype == specs[i].dtypes.front() && tensor.shape == specs[i].shape,
            label + "dtype and shape must follow the spec");
    require(tensor.device.type == DeviceType::DSP && !tensor.read_only,
            label + "must be a writable DSP tensor");
    require(tensor.byte_offset % kSlotAlignment == 0 &&
                tensor.route.physical_byte_offset == tensor.byte_offset,
            label + "must start at an aligned slot, with a matching physical offset");
    require(tensor.byte_offset >= previous_end, label + "must not overlap the previous slot");
    previous_end = tensor.byte_offset + static_cast<std::int64_t>(tensor.dense_bytes_tight());
  }

  // The envelope publishes each view at its own offset in the one memory.
  pipeline_internal::TensorBufferView descriptor;
  require(pipeline_internal::tensor_buffer_descriptor_from_sample(sample, &descriptor, &detail) &&
              descriptor.tensors.size() == tensors.size(),
          "the envelope must describe every synthetic input: " + detail);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    require(descriptor.tensors[i].memory_index == 0 &&
                descriptor.tensors[i].byte_offset ==
                    static_cast<std::uint64_t>(tensors[i].byte_offset) &&
                descriptor.tensors[i].size_bytes == tensors[i].dense_bytes_tight(),
            "synthetic input " + std::to_string(i) + ": the envelope must keep its slot");
  }

  // Each view holds its own pattern, every other byte is zero, and the last slot is whole too.
  const auto slots_end = static_cast<std::size_t>((previous_end + kSlotAlignment - 1) /
                                                  kSlotAlignment * kSlotAlignment);
  const Mapping mapping = tensors.front().storage->map(MapMode::Read);
  require(mapping.data != nullptr && mapping.size_bytes >= slots_end,
          "the shared allocation must cover every slot");
  const auto* bytes = static_cast<const std::uint8_t*>(mapping.data);
  const auto is_zero = [](std::uint8_t value) { return value == 0U; };
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto offset = static_cast<std::size_t>(tensors[i].byte_offset);
    const std::size_t size = tensors[i].dense_bytes_tight();
    require(std::all_of(bytes + cursor, bytes + offset, is_zero),
            "synthetic input " + std::to_string(i) + ": bytes between slots must be zero");
    bool pattern_matches = true;
    for (std::size_t j = 0; j < size; ++j) {
      pattern_matches =
          pattern_matches && bytes[offset + j] == static_cast<std::uint8_t>((j + i * 17U) & 0xffU);
    }
    require(pattern_matches, "synthetic input " + std::to_string(i) + ": unexpected contents");
    cursor = offset + size;
  }
  require(std::all_of(bytes + cursor, bytes + slots_end, is_zero),
          "bytes after the last synthetic input must be zero up to the end of its slot");

  // Up to the limit every input keeps its own allocation.
  const TensorList at_limit = internal::make_synthetic_benchmark_tensors(make_specs(slot_limit));
  for (std::size_t i = 0; i < at_limit.size(); ++i) {
    require(at_limit[i].byte_offset == 0 &&
                (i == 0 || at_limit[i].storage->holder != at_limit[i - 1].storage->holder),
            "inputs within the slot limit must keep separate allocations at offset 0");
  }
}

void provided_image_inputs_need_one_tensor_with_image_format() {
  using namespace simaai::neat;
  const auto image =
      make_provided_tensor(TensorDType::UInt8, {720, 1280, 3}, ImageSpec::PixelFormat::BGR);
  const auto check = [](const TensorList& inputs) {
    return input_shape_error([&] { internal::check_model_image_inputs(inputs, {}, "bench"); });
  };

  require(check({image}).empty(),
          "an image route must accept any source size and color format, as preprocessing does");
  require(contains(check({make_provided_tensor(TensorDType::UInt8, {720, 1280, 3})}),
                   "explicit image format"),
          "an image tensor without image format metadata must be rejected by name");
  require(contains(check({image, image}), "exactly one image tensor, got 2"),
          "an image route must reject more than one tensor");
  require(contains(check({}), "exactly one image tensor, got 0"),
          "an image route must reject an empty input list passed to the check");

  require(
      check({make_provided_tensor(TensorDType::UInt8, {217, 333, 3}, ImageSpec::PixelFormat::RGB)})
          .empty(),
      "an image route must accept an image of any size");
  require(check({make_provided_tensor(TensorDType::UInt8, {217, 333, 1},
                                      ImageSpec::PixelFormat::GRAY8)})
              .empty(),
          "an image route must accept any color format the tensor declares");
  require(check({make_provided_tensor(TensorDType::UInt8, {1, 720, 1280, 3},
                                      ImageSpec::PixelFormat::BGR)})
              .empty(),
          "an image route must accept a batch-1 NHWC image, as run() does");
  auto unknown_layout =
      make_provided_tensor(TensorDType::UInt8, {1, 720, 1280, 3}, ImageSpec::PixelFormat::BGR);
  unknown_layout.layout = TensorLayout::Unknown;
  require(contains(check({unknown_layout}), "batched packed video must use HWC layout"),
          "an image route must reject a batched image without NHWC layout, as run() does");

  internal::IngressTensorContract ingress;
  ingress.valid = true;
  const std::string multi = input_shape_error(
      [&] { internal::check_model_image_inputs({image}, {ingress, ingress}, "bench"); });
  require(contains(multi, "multi-ingress image input is unsupported; the model has 2"),
          "an image route must reject a model with more than one ingress: " + multi);
}

void provided_tensor_inputs_match_ingress_contracts() {
  using namespace simaai::neat;
  internal::IngressTensorContract ingress;
  ingress.valid = true;
  ingress.ingress_index = 0;
  ingress.media_type = "application/vnd.simaai.tensor";
  ingress.dtype = "FP32";
  ingress.width = 640;
  ingress.height = 640;
  ingress.depth = 3;
  ingress.source_tensor_name = "images";
  const auto check = [&](const TensorList& inputs) {
    return input_shape_error(
        [&] { internal::check_model_tensor_inputs(inputs, {ingress}, "bench"); });
  };

  require(check({make_provided_tensor(TensorDType::Float32, {1, 640, 640, 3})}).empty(),
          "a tensor matching the ingress contract must be accepted");
  const std::string shape = check({make_provided_tensor(TensorDType::Float32, {1, 320, 320, 3})});
  require(contains(shape, "ingress[0] (images)") && contains(shape, "shape=640x640x3") &&
              contains(shape, "shape=320x320x3"),
          "a shape mismatch must name the input, the expected shape, and the actual shape: " +
              shape);
  require(
      contains(check({make_provided_tensor(TensorDType::UInt8, {1, 640, 640, 3})}), "format=FP32"),
      "a dtype mismatch must name the expected format");
  const auto tensor = make_provided_tensor(TensorDType::Float32, {1, 640, 640, 3});
  require(contains(check({tensor, tensor}), "expected exactly 1 ingress tensor inputs"),
          "a tensor route must reject the wrong number of inputs");
  require(contains(check({}), "got 0"), "a tensor route must reject an empty input list");
  auto no_storage = make_provided_tensor(TensorDType::Float32, {1, 640, 640, 3});
  no_storage.storage.reset();
  require(contains(check({no_storage}), "missing storage"),
          "a tensor route must reject a tensor without storage, as run() does");
  require(contains(check({make_provided_tensor(TensorDType::UInt8, {640, 640, 3},
                                               ImageSpec::PixelFormat::RGB)}),
                   "format=FP32"),
          "a tensor route must reject an image where it expects a float tensor");
}

void provided_tensor_inputs_follow_multi_ingress_order() {
  using namespace simaai::neat;
  const auto make_ingress = [](int index, std::string name, std::string dtype, int width,
                               int depth) {
    internal::IngressTensorContract ingress;
    ingress.valid = true;
    ingress.ingress_index = index;
    ingress.media_type = "application/vnd.simaai.tensor";
    ingress.dtype = std::move(dtype);
    ingress.width = width;
    ingress.height = 1;
    ingress.depth = depth;
    ingress.source_tensor_name = std::move(name);
    return ingress;
  };
  const std::vector<internal::IngressTensorContract> contracts = {
      make_ingress(0, "tokens", "FP32", 1024, 2), make_ingress(1, "mask", "BF16", 64, 1)};
  const auto tokens = make_provided_tensor(TensorDType::Float32, {1, 1024, 2});
  const auto mask = make_provided_tensor(TensorDType::BFloat16, {1, 64, 1});
  const auto check = [&](const TensorList& inputs) {
    return input_shape_error(
        [&] { internal::check_model_tensor_inputs(inputs, contracts, "bench"); });
  };

  require(check({tokens, mask}).empty(),
          "one tensor per ingress, in input_specs() order, must be accepted");
  require(contains(check({mask, tokens}), "ingress[0] (tokens)"),
          "inputs in the wrong order must be rejected at the first mismatching ingress");
  const std::string count = check({tokens});
  require(contains(count, "expected exactly 2 ingress tensor inputs (tokens,mask), got 1"),
          "a missing input must name every expected ingress: " + count);
}

void provided_image_geometry_rejects_conflicting_original_size() {
  using namespace simaai::neat;
  ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const auto image =
      make_provided_tensor(TensorDType::UInt8, {720, 1280, 3}, ImageSpec::PixelFormat::RGB);

  internal::require_provided_source_geometry(image, plan, {});
  internal::require_provided_source_geometry(image, plan, make_benchmark_source_options(1280, 720));
  bool rejected = false;
  try {
    internal::require_provided_source_geometry(image, plan,
                                               make_benchmark_source_options(640, 640));
  } catch (const std::runtime_error& error) {
    rejected = contains(error.what(), "(640x640) must match the provided image (1280x720)");
  }
  require(rejected, "an original size that disagrees with the provided image must be rejected");

  const auto batched =
      make_provided_tensor(TensorDType::UInt8, {1, 720, 1280, 3}, ImageSpec::PixelFormat::RGB);
  internal::require_provided_source_geometry(batched, plan,
                                             make_benchmark_source_options(1280, 720));
  rejected = false;
  try {
    internal::require_provided_source_geometry(batched, plan,
                                               make_benchmark_source_options(640, 640));
  } catch (const std::runtime_error& error) {
    rejected = contains(error.what(), "(640x640) must match the provided image (1280x720)");
  }
  require(rejected, "a batch-1 image must reject a disagreeing original size, as HWC does");

  plan.resolved_kind = InputKind::Tensor;
  internal::require_provided_source_geometry(image, plan, make_benchmark_source_options(640, 640));
}

void provided_image_supplies_boxdecode_source_geometry() {
  using namespace simaai::neat;
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const auto image =
      make_provided_tensor(TensorDType::UInt8, {720, 1280, 3}, ImageSpec::PixelFormat::RGB);
  BenchmarkOptions options;
  options.inputs = {image};
  const PreprocessRuntimeMeta meta =
      internal::resolve_benchmark_preprocess_meta(image, plan, {}, options);
  require(meta.original_width == 1280 && meta.original_height == 720,
          "BoxDecode must map detections back to the provided image's own size");

  const auto batched =
      make_provided_tensor(TensorDType::UInt8, {1, 720, 1280, 3}, ImageSpec::PixelFormat::RGB);
  const PreprocessRuntimeMeta batched_meta =
      internal::resolve_benchmark_preprocess_meta(batched, plan, {}, BenchmarkOptions{});
  require(batched_meta.original_width == 1280 && batched_meta.original_height == 720,
          "a batch-1 image must supply its own size, as its HWC form does");
}

void provided_tensor_keeps_its_preprocess_metadata() {
  using namespace simaai::neat;
  ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  plan.resolved_kind = InputKind::Tensor;
  auto tensor = make_provided_tensor(TensorDType::Float32, {1, 640, 640, 3});
  PreprocessRuntimeMeta carried;
  carried.original_width = 1280;
  carried.original_height = 720;
  carried.resize_mode = "letterbox";
  tensor.semantic.preprocess = carried;

  const PreprocessRuntimeMeta meta = internal::resolve_benchmark_preprocess_meta(
      tensor, plan, {}, make_benchmark_source_options(320, 240));
  require(meta.original_width == 1280 && meta.original_height == 720 &&
              meta.resize_mode == "letterbox",
          "a provided tensor's own preprocess metadata must reach BoxDecode, as in run()");
}

void benchmark_build_options_prefer_runtime_metadata() {
  using namespace simaai::neat;
  Model::Options model_options;
  model_options.boxdecode_original_width = 320;
  model_options.boxdecode_original_height = 240;
  model_options.boxdecode_resize_mode = ResizeMode::Crop;
  model_options.score_threshold = 0.42F;

  const Model::Options benchmark_options = internal::benchmark_build_model_options(model_options);
  require(benchmark_options.boxdecode_original_width == 0 &&
              benchmark_options.boxdecode_original_height == 0,
          "benchmark builds should not emit stale construction-time original geometry");
  require(!benchmark_options.boxdecode_resize_mode.has_value(),
          "benchmark builds should use per-buffer resize metadata");
  require(benchmark_options.score_threshold == model_options.score_threshold,
          "benchmark builds should preserve unrelated model options");
}

simaai::neat::TensorSpec make_benchmark_image_spec(std::vector<int64_t> shape) {
  using namespace simaai::neat;
  TensorSpec spec;
  spec.shape = std::move(shape);
  spec.dtypes = {TensorDType::UInt8};
  spec.image_format = ImageSpec::PixelFormat::RGB;
  return spec;
}

void benchmark_image_input_uses_requested_source_size() {
  using namespace simaai::neat;
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const TensorSpec spec = make_benchmark_image_spec({-1, -1, 3});
  const TensorSpec resolved =
      internal::resolve_benchmark_input_spec(spec, plan, make_benchmark_source_options(1280, 720));
  require(resolved.shape == std::vector<int64_t>({720, 1280, 3}),
          "image preprocessing benchmark should allocate the requested source image");
}

void benchmark_image_input_defaults_to_model_size() {
  using namespace simaai::neat;
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const TensorSpec spec = make_benchmark_image_spec({-1, -1, 3});
  require(internal::resolve_benchmark_input_spec(spec, plan, {}).shape ==
              std::vector<int64_t>({640, 640, 3}),
          "image preprocessing benchmark should default to the resolved model geometry");
}

void benchmark_tensor_input_keeps_model_shape() {
  using namespace simaai::neat;
  ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  plan.resolved_kind = InputKind::Tensor;
  TensorSpec spec;
  spec.shape = {1, 640, 640, 3};
  spec.dtypes = {TensorDType::Float32};
  const TensorSpec resolved =
      internal::resolve_benchmark_input_spec(spec, plan, make_benchmark_source_options(1280, 720));
  require(resolved.shape == spec.shape && resolved.dtypes == spec.dtypes,
          "source geometry must not resize or change the dtype of a quant/tensor input");
}

void benchmark_preprocess_meta_matches_allocated_image_size() {
  using namespace simaai::neat;
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const TensorSpec spec = make_benchmark_image_spec({480, 640, 3});
  require(internal::resolve_benchmark_input_spec(spec, plan, {}).shape == spec.shape,
          "a concrete image spec should keep its own size");

  const Tensor image = make_color_tensor(640, 480, ImageSpec::PixelFormat::RGB);
  const PreprocessRuntimeMeta meta =
      internal::resolve_benchmark_preprocess_meta(image, plan, {}, BenchmarkOptions{});
  require(meta.original_width == 640 && meta.original_height == 480,
          "BoxDecode metadata should describe the allocated 640x480 image, got " +
              std::to_string(meta.original_width) + "x" + std::to_string(meta.original_height));
}

void benchmark_preprocess_meta_defaults_to_model_geometry() {
  using namespace simaai::neat;
  const Tensor tensor = make_color_tensor(640, 640, ImageSpec::PixelFormat::RGB);
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const internal::PreprocessContractFlags flags{.quant_needed = true, .tess_needed = true};

  const PreprocessRuntimeMeta meta =
      internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, BenchmarkOptions{});
  require(meta.original_width == 640 && meta.original_height == 640,
          "default benchmark geometry should use model-shaped synthetic input");
  require(meta.resized_width == 640 && meta.resized_height == 640 && meta.scaled_width == 640 &&
              meta.scaled_height == 640,
          "default benchmark model geometry should remain 640x640");
  require(meta.resize_mode == "stretch", "resolved preprocess resize mode should be preserved");
  require(meta.normalize && meta.quantize && meta.tessellate,
          "benchmark metadata should preserve preprocess operation flags");
  require(meta.axis_perm == std::vector<int>({2, 0, 1}),
          "benchmark metadata should preserve the resolved axis permutation");
}

void benchmark_disabled_resize_keeps_decode_recipe_geometry() {
  using namespace simaai::neat;
  using pipeline_internal::sima::default_boxdecode_resize_mode;
  auto plan = make_benchmark_preprocess_plan();
  plan.enabled = false;
  plan.effective.resize.enable = AutoFlag::Off;
  const Tensor tensor = make_color_tensor(640, 640, ImageSpec::PixelFormat::RGB);
  BenchmarkOptions geometry_options;
  geometry_options.resize_mode = default_boxdecode_resize_mode(BoxDecodeType::YoloV26Seg);
  const auto meta = internal::resolve_benchmark_preprocess_meta(tensor, plan, {}, geometry_options);
  require(meta.resize_mode == "letterbox" && meta.original_width == 640 &&
              meta.resized_width == 640 && meta.pad_left == 0 && meta.pad_right == 0 &&
              meta.affine_m00 == 1.0 && meta.affine_m11 == 1.0,
          "disabled image resize must preserve identity YOLO26 letterbox metadata");
  require(default_boxdecode_resize_mode(BoxDecodeType::YoloV26Obb) == ResizeMode::Letterbox &&
              default_boxdecode_resize_mode(BoxDecodeType::Ssd) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::Detr) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::DetrFocal) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::MobileSam) == ResizeMode::Letterbox &&
              default_boxdecode_resize_mode(BoxDecodeType::EdgeTamSeg) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::EdgeTamTrack) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::EfficientSam) == ResizeMode::Stretch &&
              default_boxdecode_resize_mode(BoxDecodeType::EfficientSam3) == ResizeMode::Stretch,
          "canonical recipe defaults must not change SSD/DETR or OBB geometry; SAM models keep "
          "their encoder resize");
  // A SAM decoder benchmark feeds its encoder's geometry: MobileSAM's top-left
  // letterbox on 1024, a stretch to 1024 (EdgeTAM, EfficientSAM) or 1008 (EfficientSAM3).
  const auto sam = internal::sam_benchmark_preprocess_meta(BoxDecodeType::MobileSam, 1280, 720);
  require(sam.resize_mode == "letterbox" && sam.original_width == 1280 &&
              sam.original_height == 720 && sam.resized_width == 1024 && sam.scaled_width == 1024 &&
              sam.scaled_height == 576 && sam.pad_left == 0 && sam.pad_top == 0 &&
              sam.pad_right == 0 && sam.pad_bottom == 448 && sam.affine_m00 == 1.25 &&
              sam.affine_m11 == 1.25 && sam.affine_m02 == 0.0 && sam.affine_m12 == 0.0,
          "MobileSAM benchmark geometry must be the top-left letterbox of the source");
  // The shorter side rounds to the nearest pixel, as the Model's top-left letterbox
  // publishes it: 427 * 1.6 = 683.2 gives 683 rows (341 padding rows), not 684.
  for (const auto& [width, height] : {std::pair{640, 427}, std::pair{427, 640}}) {
    const auto odd =
        internal::sam_benchmark_preprocess_meta(BoxDecodeType::MobileSam, width, height);
    const bool landscape = width > height;
    require(odd.scaled_width == (landscape ? 1024 : 683) &&
                odd.scaled_height == (landscape ? 683 : 1024) &&
                odd.pad_right == (landscape ? 0 : 341) && odd.pad_bottom == (landscape ? 341 : 0) &&
                odd.affine_m00 == double(width) / odd.scaled_width &&
                odd.affine_m11 == double(height) / odd.scaled_height,
            "MobileSAM benchmark geometry must round the shorter side as the Model does");
  }
  for (const auto& [type, side] :
       {std::pair{BoxDecodeType::EdgeTamSeg, 1024}, std::pair{BoxDecodeType::EdgeTamTrack, 1024},
        std::pair{BoxDecodeType::EfficientSam, 1024},
        std::pair{BoxDecodeType::EfficientSam3, 1008}}) {
    const auto stretch = internal::sam_benchmark_preprocess_meta(type, 1280, 720);
    require(stretch.resize_mode == "stretch" && stretch.original_width == 1280 &&
                stretch.original_height == 720 && stretch.resized_width == side &&
                stretch.resized_height == side && stretch.scaled_width == side &&
                stretch.scaled_height == side && stretch.pad_right == 0 &&
                stretch.pad_bottom == 0 && stretch.affine_m00 == 1280.0 / side &&
                stretch.affine_m11 == 720.0 / side,
            "EdgeTAM/EfficientSAM/EfficientSAM3 benchmark geometry must stretch the source");
  }
  geometry_options.resize_mode = ResizeMode::Stretch;
  const auto explicit_meta =
      internal::resolve_benchmark_preprocess_meta(tensor, plan, {}, geometry_options);
  require(explicit_meta.resize_mode == "stretch",
          "explicit benchmark resize provenance remains explicit, not silently repaired");
}

void benchmark_preprocess_meta_supports_explicit_geometry() {
  using namespace simaai::neat;
  const Tensor tensor = make_color_tensor(640, 640, ImageSpec::PixelFormat::RGB);
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const internal::PreprocessContractFlags flags{};

  BenchmarkOptions stretch;
  stretch.original_width = 1920;
  stretch.original_height = 1080;
  stretch.resize_mode = ResizeMode::Stretch;
  const PreprocessRuntimeMeta stretch_meta =
      internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, stretch);
  require(stretch_meta.original_width == 1920 && stretch_meta.original_height == 1080,
          "explicit source geometry should override inferred geometry");
  require(stretch_meta.scaled_width == 640 && stretch_meta.scaled_height == 640,
          "stretch should fill the model input");
  require(stretch_meta.pad_left == 0 && stretch_meta.pad_right == 0 && stretch_meta.pad_top == 0 &&
              stretch_meta.pad_bottom == 0,
          "stretch should not add padding");
  require_near(stretch_meta.affine_m00, 3.0, "stretch inverse x scale");
  require_near(stretch_meta.affine_m11, 1.6875, "stretch inverse y scale");

  BenchmarkOptions letterbox = stretch;
  letterbox.resize_mode = ResizeMode::Letterbox;
  const PreprocessRuntimeMeta letterbox_meta =
      internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, letterbox);
  require(letterbox_meta.resize_mode == "letterbox", "letterbox mode should be recorded");
  require(letterbox_meta.resized_width == 640 && letterbox_meta.resized_height == 640 &&
              letterbox_meta.scaled_width == 640 && letterbox_meta.scaled_height == 360,
          "letterbox should scale 1920x1080 content to 640x360 in a 640x640 target");
  require(letterbox_meta.pad_left == 0 && letterbox_meta.pad_right == 0 &&
              letterbox_meta.pad_top == 140 && letterbox_meta.pad_bottom == 140,
          "letterbox should center the scaled content vertically");
  require_near(letterbox_meta.affine_m00, 3.0, "letterbox inverse scale");
  require_near(letterbox_meta.affine_m12, -420.0, "letterbox inverse y offset");

  BenchmarkOptions crop = stretch;
  crop.resize_mode = ResizeMode::Crop;
  const PreprocessRuntimeMeta crop_meta =
      internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, crop);
  require(crop_meta.resize_mode == "crop", "crop mode should be recorded");
  require(crop_meta.resized_width == 640 && crop_meta.resized_height == 640 &&
              crop_meta.scaled_width == 1138 && crop_meta.scaled_height == 640,
          "crop should scale 1920x1080 to cover a 640x640 target");
  require_near(crop_meta.affine_m00, 1.6875, "crop inverse scale");
  require_near(crop_meta.affine_m02, 420.1875, "crop inverse x offset");
}

void benchmark_preprocess_meta_rejects_invalid_options() {
  using namespace simaai::neat;
  const Tensor tensor = make_color_tensor(640, 640, ImageSpec::PixelFormat::RGB);
  const ResolvedPreprocessPlan plan = make_benchmark_preprocess_plan();
  const internal::PreprocessContractFlags flags{};

  BenchmarkOptions partial;
  partial.original_width = 1920;
  try {
    (void)internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, partial);
    require(false, "partial benchmark source geometry should fail");
  } catch (const std::exception& e) {
    require(std::string(e.what()).find("provided together") != std::string::npos,
            "partial source geometry should produce an actionable error");
  }

  BenchmarkOptions non_positive;
  non_positive.original_width = 0;
  non_positive.original_height = 1080;
  try {
    (void)internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, non_positive);
    require(false, "non-positive benchmark source geometry should fail");
  } catch (const std::exception& e) {
    require(std::string(e.what()).find("must be > 0") != std::string::npos,
            "non-positive source geometry should produce an actionable error");
  }

  BenchmarkOptions negative_duration;
  negative_duration.min_duration_ms = -1;
  try {
    (void)internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, negative_duration);
    require(false, "negative benchmark min_duration_ms should fail");
  } catch (const std::exception& e) {
    require(std::string(e.what()).find("min_duration_ms must be >= 0") != std::string::npos,
            "negative min_duration_ms should produce an actionable error");
  }
}

void require_measured_output(const std::optional<simaai::neat::Sample>& out,
                             const std::string& where) {
  require(out.has_value(), where + ": pull timed out");
  require(!simaai::neat::tensors_from_sample(*out, true).empty(),
          where + ": output should contain tensors");
}

void benchmark_style_tensorlist_push_must_collect_latency_for_every_output() {
  using namespace simaai::neat;

  const Tensor seed = make_rgb_input(0);
  Run run = make_benchmark_style_rgb_run(seed);
  MeasureScope scope = run.start_measurement(make_fast_measure_options());
  for (int i = 0; i < kSamples; ++i) {
    require(run.push(TensorList{make_rgb_input(i)}),
            "benchmark-style TensorList push should succeed");
    require_measured_output(run.pull(kTimeoutMs), "benchmark-style TensorList");
  }
  const MeasureReport report = scope.stop();
  run.close();

  require(report.counters.outputs_pulled == static_cast<std::uint64_t>(kSamples),
          "benchmark-style measured window should pull every output; got " +
              std::to_string(report.counters.outputs_pulled));
  require(report.end_to_end.count == static_cast<std::size_t>(kSamples),
          "benchmark-style TensorList pushes must produce one end-to-end latency sample per "
          "output; got " +
              std::to_string(report.end_to_end.count));
  require(report.graph_sample_timing_unkeyed == 0,
          "benchmark-style TensorList pushes must be stamped with a sample identity before graph "
          "entry; unkeyed=" +
              std::to_string(report.graph_sample_timing_unkeyed));
  require(report.graph_sample_timing_misses == 0,
          "benchmark-style TensorList pushes must not miss graph entry/output correlation; "
          "misses=" +
              std::to_string(report.graph_sample_timing_misses));
  require(report.latency_samples_collected,
          "benchmark-style measured window should mark latency samples collected");
  require(report.end_to_end.avg_ms > 0.0 && std::isfinite(report.end_to_end.avg_ms),
          "benchmark-style average latency should be finite and positive");
}

void keyed_sample_push_is_a_control_that_collects_exact_latency_samples() {
  using namespace simaai::neat;

  const Tensor seed = make_rgb_input(0);
  Run run = make_benchmark_style_rgb_run(seed);
  MeasureScope scope = run.start_measurement(make_fast_measure_options());
  for (int i = 0; i < kSamples; ++i) {
    require(run.push(Sample{make_keyed_sample(i)}), "keyed Sample push should succeed");
    require_measured_output(run.pull(kTimeoutMs), "keyed Sample");
  }
  const MeasureReport report = scope.stop();
  run.close();

  require(report.counters.outputs_pulled == static_cast<std::uint64_t>(kSamples),
          "keyed measured window should pull every output");
  require(report.end_to_end.count == static_cast<std::size_t>(kSamples),
          "keyed Sample control should collect exactly one latency sample per output; got " +
              std::to_string(report.end_to_end.count));
  require(report.graph_sample_timing_unkeyed == 0,
          "keyed Sample control should not produce unkeyed graph timing entries");
  require(report.graph_sample_timing_misses == 0,
          "keyed Sample control should not produce graph timing misses");
}

void model_runner_pull_returns_one_ready_output_at_a_time() {
  using namespace simaai::neat;

  constexpr int kReadyOutputs = 8;
  Model::Runner runner(make_benchmark_style_rgb_run(make_rgb_input(0)));
  for (int i = 0; i < kReadyOutputs; ++i) {
    require(runner.push(TensorList{make_rgb_input(i)}), "Model::Runner burst push should succeed");
  }

  // Let the pass-through graph queue the complete burst. Runner::pull() must still return one
  // temporal result per call rather than draining all currently ready outputs into an outer Bundle.
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  for (int i = 0; i < kReadyOutputs; ++i) {
    const Sample output = runner.pull(kTimeoutMs);
    require(!output.empty(), "Model::Runner burst pull should return every queued output");
    require(output.size() == 1,
            "Model::Runner::pull must not temporally coalesce ready outputs; got " +
                std::to_string(output.size()));
  }
  runner.close();
}

void logical_batch_size_controls_inference_throughput() {
  using namespace simaai::neat;

  constexpr int kLogicalBatch = 4;
  const Tensor seed = make_rgb_input(0);
  Run run = make_benchmark_style_rgb_run(seed);
  MeasureScope scope = run.start_measurement(make_fast_measure_options(kLogicalBatch));
  for (int i = 0; i < kSamples; ++i) {
    require(run.push(Sample{make_keyed_sample(i)}), "batched keyed Sample push should succeed");
    require_measured_output(run.pull(kTimeoutMs), "batched keyed Sample");
  }
  const MeasureReport report = scope.stop();
  run.close();

  require(report.options.logical_batch_size == kLogicalBatch,
          "MeasureReport should preserve positive logical_batch_size");
  require(report.throughput_batches_per_s > 0.0,
          "batch throughput should be positive after measured outputs");
  const double expected =
      report.throughput_batches_per_s * static_cast<double>(report.options.logical_batch_size);
  require(std::abs(report.throughput_inferences_per_s - expected) <=
              std::max(1e-9, expected * 1e-9),
          "logical inference throughput must equal batch throughput multiplied by "
          "logical_batch_size");
}

void graph_sample_timing_counters_are_measurement_window_deltas() {
  using namespace simaai::neat;

  const Tensor seed = make_rgb_input(0);
  Run run = make_benchmark_style_rgb_run(seed);

  // Deliberately create run-lifetime activity before the measured window.  A later measured window
  // must report measured-window deltas, not inherit run-lifetime counters.
  require(run.push(TensorList{make_rgb_input(100)}),
          "pre-measure unkeyed TensorList push should succeed");
  require_measured_output(run.pull(kTimeoutMs), "pre-measure unkeyed TensorList");

  MeasureScope scope = run.start_measurement(make_fast_measure_options());
  for (int i = 0; i < kSamples; ++i) {
    require(run.push(Sample{make_keyed_sample(200 + i)}),
            "measured keyed Sample push should succeed");
    require_measured_output(run.pull(kTimeoutMs), "measured keyed counter-delta Sample");
  }
  const MeasureReport report = scope.stop();
  run.close();

  require(report.counters.outputs_pulled == static_cast<std::uint64_t>(kSamples),
          "counter-delta measured window should pull every output");
  require(report.end_to_end.count == static_cast<std::size_t>(kSamples),
          "counter-delta measured window should collect one e2e latency sample per output; got " +
              std::to_string(report.end_to_end.count));
  require(report.graph_sample_timing_unkeyed == 0,
          "graph_sample_timing_unkeyed should be a measured-window delta, not a run-lifetime "
          "counter; got " +
              std::to_string(report.graph_sample_timing_unkeyed));
  require(report.graph_sample_timing_misses == 0,
          "graph_sample_timing_misses should be a measured-window delta, not a run-lifetime "
          "counter; got " +
              std::to_string(report.graph_sample_timing_misses));
}

void composite_close_preserves_active_measurement_node_metrics() {
  using namespace simaai::neat;

  const Tensor seed = make_rgb_input(0);
  Graph source("image");
  source.add(nodes::Input("image"));
  Graph sink("output");
  sink.add(nodes::Output("output", OutputOptions::EveryFrame(8)));
  Graph graph;
  graph.connect(source, sink);

  Run run = graph.build(TensorList{seed});
  MeasureScope scope = run.start_measurement(make_fast_measure_options());
  require(run.push("image", TensorList{make_rgb_input(1)}),
          "composite measured push should succeed");
  require_measured_output(run.pull("output", kTimeoutMs), "composite measured pull");

  run.close();
  const MeasureReport report = scope.stop();

  require(!report.node_metrics.empty(),
          "closing a composite Run must preserve child node metrics until its active "
          "MeasureScope stops");
}

void internal_graph_run_measurement_collects_e2e_latency_and_throughput() {
  using namespace simaai::neat;

  graph::Graph g;
  const graph::NodeId pass = g.add(make_graph_pass_node("measured-pass"));

  graph::GraphRunOptions run_opt;
  run_opt.edge_queue = 8;
  graph::GraphRun run = graph::build(std::move(g), run_opt);
  graph::GraphRun::Output out = run.output(pass);

  MeasureScope scope = run.start_measurement(make_fast_measure_options());
  for (int i = 0; i < kSamples; ++i) {
    require(run.push(pass, Sample{make_keyed_sample(300 + i)}),
            "GraphRun measured push should succeed");
    require_measured_output(out.pull(kTimeoutMs), "GraphRun measured pull");
  }
  const MeasureReport report = scope.stop();
  run.stop();

  require(report.counters.inputs_pushed == static_cast<std::uint64_t>(kSamples),
          "GraphRun measured window should count pushed inputs; got " +
              std::to_string(report.counters.inputs_pushed));
  require(report.counters.outputs_pulled == static_cast<std::uint64_t>(kSamples),
          "GraphRun measured window should count pulled outputs; got " +
              std::to_string(report.counters.outputs_pulled));
  require(report.end_to_end.count == static_cast<std::size_t>(kSamples),
          "GraphRun start_measurement should collect one e2e sample per output; got " +
              std::to_string(report.end_to_end.count));
  require(report.graph_sample_timing_unkeyed == 0,
          "GraphRun measured keyed samples should not be unkeyed");
  require(report.graph_sample_timing_misses == 0,
          "GraphRun measured keyed samples should not miss correlation");
  require(report.throughput_batches_per_s > 0.0, "GraphRun measured throughput should be positive");
  require(report.plugin_latency_status == "off" && report.plugin_latency_source == "none",
          "GraphRun default measurement must keep plugin latency off");
}

simaai::neat::Run make_measured_named_graph() {
  using namespace simaai::neat;
  Graph graph;
  graph.add(nodes::Input("in"));
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(32)));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  return graph.build(TensorList{make_rgb_input(0)}, options);
}

void wait_for_measured_sink(const simaai::neat::Run& run) {
  using namespace simaai::neat;
  const auto& sinks = run_internal::core(run)->graph_execution().sinks;
  require(sinks.size() == 1U, "fixture must have one terminal sink");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
  while (sinks.begin()->second->size() == 0U) {
    require(std::chrono::steady_clock::now() < deadline, "fixture did not publish to its sink");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

constexpr int kWindowFrames = 20;

void run_measured_named_window(simaai::neat::Run& run, bool dwell) {
  using namespace simaai::neat;
  for (int frame = 0; frame < kWindowFrames; ++frame) {
    require(run.push("in", TensorList{make_rgb_input(frame)}), "measured named push failed");
    if (dwell) {
      wait_for_measured_sink(run);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto out = frame % 2 == 0 ? run.pull(kTimeoutMs) : run.pull("out", kTimeoutMs);
    require_measured_output(out, "named graph measured pull");
  }
}

void graph_edge_latency_window() {
  using namespace simaai::neat;
  auto run = make_measured_named_graph();
  auto options = make_fast_measure_options();
  options.include_edge_latency = true;
  for (int pass = 0; pass < 2; ++pass) {
    auto scope = run.start_measurement(options);
    run_measured_named_window(run, true);
    const auto report = scope.stop();
    const auto exported = nlohmann::json::parse(run_to_json(run, report));
    const auto& exported_edges = exported.at("run").at("edge_metrics");
    for (const auto* kind : {"graph_sink_queue", "pipeline_input_queue"}) {
      const auto row = std::find_if(report.edge_latency.begin(), report.edge_latency.end(),
                                    [kind](const auto& e) { return e.attribution_source == kind; });
      require(row != report.edge_latency.end(), std::string("missing residence row: ") + kind);
      const auto counts = std::string(kind) + ": count=" + std::to_string(row->samples) +
                          ", p50_ms=" + std::to_string(row->p50_ms);
      require(row->samples == kWindowFrames && row->reliable && std::isfinite(row->max_ms) &&
                  row->min_ms <= row->p50_ms && row->p50_ms <= row->p95_ms &&
                  row->p95_ms <= row->max_ms && row->min_ms <= row->avg_ms &&
                  row->avg_ms <= row->max_ms && row->avg_ms > 0.0,
              "incorrect measured-window queue distribution, " + counts);
      require_near(row->total_ms, row->avg_ms * kWindowFrames, counts);
      if (row->attribution_source == "graph_sink_queue") {
        require(row->p50_ms >= 1.0, "sink percentiles omit controlled queue dwell, " + counts);
      }
      const auto metric =
          std::find_if(exported_edges.begin(), exported_edges.end(),
                       [kind](const auto& e) { return e["attribution_source"] == kind; });
      require(metric != exported_edges.end(),
              std::string("run export lost the queue row: ") + kind);
      const auto& latency = metric->at("latency_ms");
      require(latency.at("min_max_available") == true &&
                  latency.at("percentiles_available") == true &&
                  latency.at("max_semantics") == "measured_window_sample_max",
              "run export must mark an exact queue window available");
    }
  }
  run.close();
}

void graph_measurement_boundaries() {
  auto run = make_measured_named_graph();
  for (const bool edges : {false, true}) {
    auto options = make_fast_measure_options();
    options.include_edge_latency = edges;
    auto scope = run.start_measurement(options);
    run_measured_named_window(run, false);
    require(!simaai::neat::run_internal::core(run)->measurement_graph_entries,
            "untraced windows must not retain input keys");
    const auto report = scope.stop();
    require(report.outputs == kWindowFrames && report.counters.inputs_pushed == kWindowFrames &&
                report.counters.outputs_pulled == kWindowFrames &&
                report.end_to_end.count == kWindowFrames,
            "fixture must push, pull and correlate all frames");
    require(report.counters.outputs_ready == kWindowFrames &&
                report.input.push_count == kWindowFrames && report.input.avg_push_us > 0.0 &&
                report.frame_gap.count == kWindowFrames - 1 && report.frame_gap.avg_ms > 0.0 &&
                report.frame_gap.p50_ms <= report.frame_gap.p95_ms &&
                report.frame_gap.p95_ms <= report.frame_gap.max_ms,
            "wrong graph boundary stats: ready=" + std::to_string(report.counters.outputs_ready) +
                ", push_count=" + std::to_string(report.input.push_count) +
                ", frame_gaps=" + std::to_string(report.frame_gap.count));
    if (!edges) {
      require(report.edge_latency.empty(), "default graph measurement must not collect edge rows");
    }
  }
  run.close();
}

void edge_latency_window_math() {
  using namespace simaai::neat;
  using graph::runtime::QueueResidenceWindow;
  using pipeline_internal::summarize_queue_residence;
  MeasureReport report;
  QueueResidenceWindow first;
  first.observe(99000000);
  MeasureEdgeLatency prior;
  summarize_queue_residence(first, prior, report.warnings);
  require(prior.samples == 1 && prior.p50_ms == 99.0 && prior.p95_ms == 99.0,
          "singleton must report its observed sample at every percentile");
  QueueResidenceWindow second;
  MeasureEdgeLatency exact;
  exact.edge_id = "queue exact";
  summarize_queue_residence(second, exact, report.warnings);
  require(exact.samples == 0, "empty queue measurement must not invent samples");
  for (const auto ns : {3000000, 1000000, 4000000, 2000000}) {
    second.observe(ns);
  }
  summarize_queue_residence(second, exact, report.warnings);
  require(exact.samples == 4 && exact.reliable && exact.total_ms == 10.0 && exact.avg_ms == 2.5 &&
              exact.min_ms == 1.0 && exact.p50_ms == 2.5 && exact.max_ms == 4.0,
          "exact queue summary must use measured samples, not lifetime high water");
  require_near(exact.p95_ms, 3.85, "queue p95 interpolation");
  report.edge_latency.push_back(exact);

  QueueResidenceWindow capped;
  for (std::size_t i = 0; i < QueueResidenceWindow::kSampleCapacity; ++i) {
    capped.observe(0);
  }
  MeasureEdgeLatency limit;
  limit.edge_id = "queue over cap";
  summarize_queue_residence(capped, limit, report.warnings);
  require(limit.reliable && limit.p50_ms == 0.0 && limit.max_ms == 0.0 && report.warnings.empty(),
          "zero duration is a valid observation at the exact sample capacity");
  capped.observe(5000000);
  summarize_queue_residence(capped, limit, report.warnings);
  require(!limit.reliable && limit.samples == QueueResidenceWindow::kSampleCapacity + 1 &&
              capped.samples_ns.size() == QueueResidenceWindow::kSampleCapacity &&
              limit.min_ms == 0.0 && limit.max_ms == 5.0 && limit.total_ms == 5.0,
          "overflow must still retain whole-window count, total and extrema");
  require_near(limit.avg_ms, 5.0 / static_cast<double>(limit.samples), "overflow mean");
  require(report.warnings.size() == 1, "overflow requires exactly one warning per report row");
  require_contains(
      report.warnings.front(),
      "Edge latency percentiles unavailable for queue over cap: sample capacity exceeded.",
      "overflow warning must identify the affected row");
  require_contains(report.warnings.front(),
                   "Count, total, average, minimum, and maximum remain exact.",
                   "overflow warning must identify the exact aggregates");
  report.edge_latency.push_back(limit);

  RunDiagSnapshot before;
  before.element_pad_timings.push_back({.element_name = "pad",
                                        .pad_name = "sink",
                                        .is_sink = true,
                                        .queue_wait_samples = 1,
                                        .queue_wait_total_us = 99000,
                                        .queue_wait_max_us = 99000});
  auto after = before;
  after.element_pad_timings.front().queue_wait_samples = 5;
  after.element_pad_timings.front().queue_wait_total_us = 109000;
  after.boundaries.push_back({.boundary_name = "boundary count",
                              .in_buffers = 6,
                              .out_buffers = 5,
                              .last_in_wall_us = 100,
                              .last_out_wall_us = 200});
  const auto aggregates = pipeline_internal::build_edge_latency_from_diag_delta(before, after);
  require(aggregates.size() == 2, "pad and boundary delta must each emit one row");
  const auto& pad = aggregates[0];
  const auto& boundary = aggregates[1];
  require(!pad.reliable && pad.samples == 4 && pad.total_ms == 10.0 && pad.avg_ms == 2.5 &&
              pad.max_ms == 0.0 && !boundary.reliable && boundary.samples == 6 &&
              boundary.total_ms == 0.0 && boundary.avg_ms == 0.0,
          "pad aggregate and boundary count must not present unrelated timing values");
  report.edge_latency.insert(report.edge_latency.end(), aggregates.begin(), aggregates.end());
  const auto exported = nlohmann::json::parse(report.to_json()).at("edge_metrics");
  require(exported[0]["latency_ms"]["percentiles_available"] == true &&
              exported[1]["latency_ms"]["percentiles_available"] == false &&
              exported[1]["latency_ms"]["min_max_available"] == true &&
              exported[2]["latency_ms"]["max_semantics"] == "unavailable" &&
              exported[3]["latency_ms"]["max_semantics"] == "unavailable",
          "JSON must distinguish exact, capped, pad and boundary observations");
  require_contains(report.to_text(), "N/A", "text must mark unsupported timings unavailable");
}

void queue_timing_window_transitions() {
  using namespace simaai::neat::graph::runtime;
  BlockingQueue<int> queue(1);
  const auto epoch = std::make_shared<QueueTimingEpoch>();
  std::promise<void> pending;
  auto observed = pending.get_future();
  auto consumer = std::async(std::launch::async, [&] {
    pending.set_value();
    int value = 0;
    return queue.pop(value, kTimeoutMs) && value == 7;
  });
  require(observed.wait_for(std::chrono::milliseconds(kTimeoutMs)) == std::future_status::ready,
          "fixture consumer did not reach the pop");
  require(queue.push_interruptible(7, kTimeoutMs,
                                   [&] {
                                     queue.attach_timing(epoch, true);
                                     epoch->start = std::chrono::steady_clock::now();
                                     epoch->active.store(true, std::memory_order_release);
                                     return false;
                                   }),
          "first producer must publish after activation in its unlocked predicate");
  require(consumer.get(), "pending consumer must receive the first timed entry");
  int value = 0;
  std::optional<int> evicted;
  std::chrono::steady_clock::time_point stamp;
  require(queue.try_push(8) && !queue.try_push(9) &&
              queue.offer(9, &evicted) == QueueOffer::ReplacedOldest && evicted == 8 &&
              queue.pop_with_restore_reservation(value, stamp, 0) && value == 9,
          "reserve the replacement");
  const auto original = stamp;
  for (int attempt = 0; attempt < 3; ++attempt)
    require(queue.restore_reserved_front(std::move(value), stamp) &&
                queue.pop_with_restore_reservation(value, stamp, 0) && value == 9 &&
                stamp == original,
            "loan retry must preserve the original enqueue time");
  require(queue.release_restore_reservation(stamp) && !queue.pop(value, 0) && queue.try_push(10) &&
              queue.pop_with_restore_reservation(value, stamp, 0),
          "hold an old-window item across the boundary");
  epoch->active.store(false, std::memory_order_release);
  const auto first = queue.detach_timing(*epoch);
  require(first && first->count == 2 && queue.push_count() == 4,
          "only the initial pop and the committed retry count");

  const auto next = std::make_shared<QueueTimingEpoch>();
  queue.attach_timing(next, true);
  next->start = std::chrono::steady_clock::now();
  next->active.store(true, std::memory_order_release);
  require(!queue.detach_timing(*epoch), "a stale detach cannot clear the current queue window");
  queue.close();
  require(queue.restore_reserved_front(std::move(value), stamp),
          "a closed queue must accept an outstanding reservation");
  require(queue.pop(value, 0) && value == 10 && !queue.pop(value, 0) && !queue.try_push(11),
          "closing drains existing entries without admitting a new one");
  next->active.store(false, std::memory_order_release);
  const auto second = queue.detach_timing(*next);
  const auto lifetime = queue.stats();
  require(second && second->count == 0 && lifetime.residence_count == 3 &&
              lifetime.max_residence_ns >= first->max_ns && !lifetime.timing_enabled,
          "stale enqueue and failed operations are excluded from the new window, not lifetime");
}

void queue_overlapping_reservations() {
  using namespace simaai::neat::graph::runtime;
  BlockingQueue<int> queue(2);
  const auto epoch = std::make_shared<QueueTimingEpoch>();
  queue.attach_timing(epoch, true);
  epoch->start = std::chrono::steady_clock::now();
  epoch->active.store(true);
  int first = 0, second = 0;
  std::chrono::steady_clock::time_point a, b;
  require(queue.try_push(1) && queue.pop_with_restore_reservation(first, a, 0),
          "reserve first item");
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(queue.try_push(2) && queue.pop_with_restore_reservation(second, b, 0) && b > a,
          "outstanding reservations must have independent timestamps");
  require(queue.release_restore_reservation(b) && queue.release_restore_reservation(a),
          "commit reservations in reverse order");
  const auto window = queue.detach_timing(*epoch);
  require(window && window->count == 2 && window->samples_ns[0] < window->samples_ns[1],
          "the earlier insertion committed last must have the longer residence");
}

void graph_measurement_window_isolation() {
  using namespace simaai::neat;
  auto run = make_measured_named_graph();
  auto options = make_fast_measure_options();
  options.include_edge_latency = true;
  require(run.push("in", TensorList{make_rgb_input(0)}), "warm-up push must succeed");
  require_measured_output(run.pull("out", kTimeoutMs), "warm-up pull");
  {
    auto empty = run.start_measurement(options);
    require(!run.pull("out", 0), "empty timed poll must not return a frame");
    const auto report = empty.stop();
    require(report.frame_gap.count == 0 && report.counters.outputs_ready == 0 &&
                report.input.push_count == 0 && report.edge_latency.empty(),
            "warm-up and empty poll must not leak into a later window");
  }
  std::optional<MeasureScope> abandoned{run.start_measurement(options)};
  auto first = run.start_measurement(options);
  abandoned.reset();
  require(run.push("in", TensorList{make_rgb_input(1)}), "first measured push must succeed");
  wait_for_measured_sink(run);
  auto moved = std::move(first);
  require(first.stopped(), "the moved-from scope must not own the window");
  const auto ready = moved.stop();
  require(
      ready.input.push_count == 1 && ready.counters.outputs_ready == 1 &&
          ready.counters.outputs_pulled == 0 && ready.frame_gap.count == 0 &&
          !ready.edge_latency.empty(),
      "ready count must include queued output; old scope destruction must leave this scope armed");

  auto next = run.start_measurement(options);
  require(moved.stop().counters.outputs_ready == 1, "cached stop must not touch the next window");
  require_measured_output(run.pull(kTimeoutMs), "drain previous-window publication");
  require(!run.pull(0), "drained output must not repeat");
  run.close_input();
  require(!run.try_push("in", TensorList{make_rgb_input(2)}), "closed input must reject push");
  run.close();
  const auto drained = next.stop();
  require(drained.counters.outputs_ready == 0 && drained.counters.outputs_pulled == 1 &&
              drained.input.push_count == 0 && drained.input.avg_push_us == 0.0 &&
              drained.frame_gap.count == 0 && drained.edge_latency.empty(),
          "warm backlog and failed admission must not become new ready or queue samples");
}

bool terminal_queue_timing(const simaai::neat::Run& run) {
  const auto& sinks = simaai::neat::run_internal::core(run)->graph_execution().sinks;
  require(sinks.size() == 1, "expected one terminal queue");
  return sinks.begin()->second->stats().timing_enabled;
}

void submit_measured_frame(simaai::neat::Run& run, int frame) {
  using namespace simaai::neat;
  require(run.push("in", TensorList{make_rgb_input(frame)}), "replacement-window push failed");
  require_measured_output(run.pull("out", kTimeoutMs), "replacement-window pull");
}

void require_retired_window(const simaai::neat::MeasureReport& report, const std::string& title,
                            std::size_t count, int logical_batch_size = 1) {
  const bool warned =
      std::any_of(report.warnings.begin(), report.warnings.end(),
                  [](const auto& w) { return w.find("superseded") != std::string::npos; });
  require(report.options.title == title && report.edge_latency.empty() &&
              report.edge_latency_unattributed.empty() && report.plugin_latency.empty() &&
              report.plugin_latency_unattributed.empty() && report.node_metrics.empty() &&
              report.end_to_end.count == 0 && report.frame_gap.count == 0 &&
              !report.latency_samples_collected && !report.path_timing.available && warned,
          "superseded scope must not report observations and must warn about supersession");
  require(report.outputs == count && report.counters.inputs_enqueued == count &&
              report.counters.inputs_pushed == count && report.counters.outputs_ready == count &&
              report.counters.outputs_pulled == count && report.counters.inputs_dropped == 0 &&
              report.counters.outputs_dropped == 0 &&
              report.options.logical_batch_size == logical_batch_size,
          "superseded scope must retain its own counter deltas through stop");
  require(std::isfinite(report.elapsed_s) && report.elapsed_s > 0.0,
          "superseded scope must retain elapsed time");
  const double batches = static_cast<double>(count) / report.elapsed_s;
  require_near(report.throughput_batches_per_s, batches, "superseded batch throughput");
  require_near(report.throughput_inferences_per_s, batches * logical_batch_size,
               "superseded inference throughput");
}

void require_two_frame_window(const simaai::neat::MeasureReport& report, bool edges) {
  require(report.counters.inputs_pushed == 2 && report.counters.outputs_ready == 2 &&
              report.counters.outputs_pulled == 2 && report.frame_gap.count == 1 &&
              report.edge_latency.empty() == !edges,
          "successor must retain both pushes/publications/pulls, one gap and only requested edges");
}

void graph_replaces_measurement_observers(bool successor_edges) {
  auto run = make_measured_named_graph();
  auto edges = make_fast_measure_options(3);
  edges.title = "outgoing";
  edges.include_edge_latency = true;
  auto next = make_fast_measure_options();
  next.include_edge_latency = successor_edges;
  auto old = run.start_measurement(edges);
  require(terminal_queue_timing(run), "edge window did not attach queue timing");
  submit_measured_frame(run, 0);
  auto replacement = run.start_measurement(next);
  const bool timing_before_stale_stop = terminal_queue_timing(run);
  submit_measured_frame(run, 1);
  const auto stale = old.stop();
  submit_measured_frame(run, 2);
  const auto current = replacement.stop();
  run.close();
  require(timing_before_stale_stop == successor_edges,
          "replacement must disarm an omitted queue observer before the old scope stops");
  require_retired_window(stale, "outgoing", 2, 3);
  require_two_frame_window(current, successor_edges);
  const auto cached = old.stop();
  require(cached.warnings == stale.warnings && cached.elapsed_s == stale.elapsed_s &&
              cached.counters.outputs_pulled == stale.counters.outputs_pulled,
          "stale stop must be cached");
}

simaai::neat::Sample submit_keyed_linear_frame(simaai::neat::Run& run, int frame) {
  using namespace simaai::neat;
  const auto core = run_internal::core(run);
  const auto before = core->inputs_pushed.load();
  require(run.push(TensorList{make_rgb_input(frame)}), "linear measurement push failed");
  auto output = run.pull(kTimeoutMs);
  require_measured_output(output, "linear measurement pull");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
  while (core->inputs_pushed.load() == before) {
    require(std::chrono::steady_clock::now() < deadline, "linear push accounting did not complete");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return std::move(*output);
}

void submit_linear_frame(simaai::neat::Run& run, int frame) {
  (void)submit_keyed_linear_frame(run, frame);
}

void linear_replaces_measurement_observers() {
  using namespace simaai::neat;
  auto run = make_benchmark_style_rgb_run(make_rgb_input(0));
  const auto core = run_internal::core(run);
  require(core && !core->graph_execution_, "fixture must use the linear runtime");
  submit_linear_frame(run, 0);
  auto options = make_fast_measure_options(3);
  options.title = "outgoing linear";
  auto old = run.start_measurement(options);
  submit_linear_frame(run, 1);
  auto replacement = run.start_measurement(make_fast_measure_options());
  submit_linear_frame(run, 2);
  const auto stale = old.stop();
  submit_linear_frame(run, 3);
  const auto current = replacement.stop();
  run.close();
  require_retired_window(stale, "outgoing linear", 2, 3);
  require_two_frame_window(current, false);
}

void graph_move_assigns_default_window() {
  auto run = make_measured_named_graph();
  auto edges = make_fast_measure_options();
  edges.include_edge_latency = true;
  auto scope = run.start_measurement(edges);
  auto replacement = run.start_measurement(make_fast_measure_options());
  const bool timing_before_move = terminal_queue_timing(run);
  submit_measured_frame(run, 1);
  scope = std::move(replacement);
  submit_measured_frame(run, 2);
  const auto current = scope.stop();
  run.close();
  require(!timing_before_move, "incoming default window is active before old scope assignment");
  require_two_frame_window(current, false);
}

void graph_message_only_keeps_queue_wait_without_rows() {
  using namespace simaai::neat;
  auto run = make_measured_named_graph();
  auto message = make_fast_measure_options();
  message.include_message_latency = true;
  message.message_latency_source = MetricsTraceSource::Off;
  auto window = run.start_measurement(message);
  require(terminal_queue_timing(run), "message-only request must retain the queue timing path");
  submit_measured_frame(run, 1);
  const auto report = window.stop();
  require(!terminal_queue_timing(run) && report.outputs == 1 && report.edge_latency.empty(),
          "message-only timing must detach and must not report queue distributions");
  run.close();
}

struct PrivateTraceDirectory {
  const std::filesystem::path path = sima_test::make_temp_dir("unit_measurement_trace_commands");
  ~PrivateTraceDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

// No real commands may be resolved: PATH contains just the two owned stubs.
class PrivateTraceCommands {
public:
  explicit PrivateTraceCommands(std::string source = "auto")
      : source_("SIMA_NEAT_METRICS_TRACE_SOURCE", source) {
    require_env("SIMA_NEAT_METRICS_TRACE_SOURCE", source);
    require(directory_.path.is_absolute() &&
                directory_.path.string().find(':') == std::string::npos,
            "trace stub path must be one absolute PATH entry");
    for (const auto* name : {"lttng", "babeltrace2"}) {
      const auto executable = directory_.path / name;
      std::ofstream script(executable, std::ios::binary);
      script << "#!/bin/sh\nprintf '%s\\n' '" << name << "' >> \"$SIMA_NEAT_TEST_TRACE_MARKER\"\n"
             << R"sh(
dir=${0%/*}
if [ "${0##*/}" = babeltrace2 ] && [ -f "$dir/events" ]; then
  /bin/cat "$dir/events"
fi
if [ "$1" = stop ] && [ -f "$dir/fail-stop" ]; then exit 1; fi
if [ "$1" = start ]; then
  [ ! -f "$dir/fail" ] || exit 1
  if [ -f "$dir/gate" ]; then
    : > "$dir/started"
    n=0
    while [ ! -f "$dir/ack" ]; do
      n=$((n+1))
      [ "$n" -lt 2000 ] || exit 2
      /bin/sleep 0.01
    done
  fi
fi
exit 0
)sh";
      script.close();
      require(script.good(), "could not write private trace stub");
      std::filesystem::permissions(executable, std::filesystem::perms::owner_all);
      require(!std::filesystem::is_symlink(executable) && ::access(executable.c_str(), X_OK) == 0,
              "private trace stub is not executable");
    }
    require_env("PATH", directory_.path.string());
    require_env("SIMA_NEAT_METRICS_TRACE_DIR", directory_.path.string());
    require_env("SIMA_NEAT_METRICS_RETAIN_TRACE", "0");
    require_env("SIMA_NEAT_LTTNG_ENABLE_REMOTE_CORE", "0");
    require_env("SIMA_NEAT_TEST_TRACE_MARKER", marker_.string());
  }

  const std::filesystem::path& directory() const {
    return directory_.path;
  }
  std::string calls() const {
    std::ifstream stream(marker_);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  }

private:
  static void require_env(const char* key, const std::string& expected) {
    const char* current = std::getenv(key);
    require(current && expected == current, std::string("could not pin private trace env ") + key);
  }

  sima_test::ScopedEnvVar source_;
  PrivateTraceDirectory directory_;
  const std::filesystem::path marker_ = directory_.path / "commands.log";
  sima_test::ScopedEnvVar path_{"PATH", directory_.path.string()};
  sima_test::ScopedEnvVar trace_dir_{"SIMA_NEAT_METRICS_TRACE_DIR", directory_.path.string()};
  sima_test::ScopedEnvVar keep_{"SIMA_NEAT_METRICS_RETAIN_TRACE", "0"};
  sima_test::ScopedEnvVar remote_{"SIMA_NEAT_LTTNG_ENABLE_REMOTE_CORE", "0"};
  sima_test::ScopedEnvVar marker_env_{"SIMA_NEAT_TEST_TRACE_MARKER", marker_.string()};
};

void exclude_trace_startup(bool named) {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  Graph graph;
  graph.add(named ? nodes::Input("in") : nodes::Input());
  graph.add(nodes::VideoConvert());
  graph.add(nodes::CapsRaw("BGR", 16, 16));
  const auto output = OutputOptions::EveryFrame(8);
  graph.add(named ? nodes::Output("out", output) : nodes::Output(output));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  auto run = graph.build(TensorList{make_rgb_input(0)}, options);
  require(bool(run_internal::core(run)->graph_execution_) == named, "wrong measurement runtime");
  auto trace = make_fast_measure_options();
  trace.include_plugin_latency = true;
  std::ofstream(fixture.directory() / "gate").close();
  auto opening = std::async(std::launch::async, [&] { return run.start_measurement(trace); });
  const auto submit = named ? submit_measured_frame : submit_linear_frame;
  {
    struct Release {
      std::filesystem::path ack;
      ~Release() {
        std::ofstream(ack).close();
      }
    } release{fixture.directory() / "ack"};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
    while (!std::filesystem::exists(fixture.directory() / "started")) {
      require(std::chrono::steady_clock::now() < deadline, "trace startup did not reach gate");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    submit(run, 0);
  }
  auto scope = opening.get();
  submit(run, 1);
  submit(run, 2);
  const auto report = scope.stop();
  run.close();
  std::uint64_t conversions = 0;
  for (const auto& node : report.node_metrics) {
    for (const auto& element : node.elements) {
      if (element.name.find("videoconvert") != std::string::npos)
        conversions += element.latency.samples;
    }
  }
  require(report.input.push_count == 2 && report.outputs == 2 && conversions == 2,
          "warmup leaked into measurement: pushes=" + std::to_string(report.input.push_count) +
              " outputs=" + std::to_string(report.outputs) +
              " conversion=" + std::to_string(conversions));
  require_two_frame_window(report, false);
  require_near(report.throughput_batches_per_s, 2.0 / report.elapsed_s, "post-setup throughput");
  require_near(report.throughput_inferences_per_s, 2.0 / report.elapsed_s,
               "post-setup inference rate");
}

trace_fixture::ProbeState& add_trace_probe(const simaai::neat::Run& run) {
  const auto& pipes = simaai::neat::run_internal::core(run)->graph_execution().pipelines;
  require(pipes.size() == 1 && pipes.front()->run_core, "expected a live pipeline segment");
  auto* pipeline = pipes.front()->run_core->pipeline.stream.pipeline_handle();
  auto* probe = reinterpret_cast<trace_fixture::TraceProbe*>(
      g_object_new(trace_fixture::trace_probe_get_type(), "name", "probe", nullptr));
  require(gst_bin_add(GST_BIN(pipeline), GST_ELEMENT(probe)), "could not install trace probe");
  return *probe->state;
}

// A frame published while trace identities are switched off is outside the window: its
// plugin span must not be selected for the linear measurement.
void linear_trace_teardown_excludes_late_frame() {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_benchmark_style_rgb_run(make_rgb_input(0));
  const auto core = run_internal::core(run);
  require(core && !core->graph_execution_, "fixture must use the linear runtime");
  auto* element = reinterpret_cast<trace_fixture::TraceProbe*>(
      g_object_new(trace_fixture::trace_probe_get_type(), "name", "probe", nullptr));
  require(gst_bin_add(GST_BIN(core->pipeline.stream.pipeline_handle()), GST_ELEMENT(element)),
          "could not install trace probe");
  auto& probe = *element->state;
  auto options = make_fast_measure_options();
  options.include_plugin_latency = true;
  auto scope = run.start_measurement(options);
  require(probe.enabled && !probe.committed.empty(), "trace identity was not applied");
  const auto identity = probe.committed.back();
  const auto measured = submit_keyed_linear_frame(run, 1);
  const auto span = [&](std::ostream& out, const Sample& sample, int type, int at_ms) {
    out << "[1." << (100 + at_ms) << "] sima_neat_plugin:plugin_span: { event_type = " << type
        << ", run_id_hash = " << identity.run << ", graph_id_hash = " << identity.graph
        << ", stream_id = \"" << sample.stream_id
        << "\", orig_input_seq = " << sample.orig_input_seq << ", input_seq = " << sample.input_seq
        << ", frame_id = " << sample.frame_id << ", pipeline_segment_id = " << identity.segment
        << ", runtime_node_id = 0, plugin_instance_id = \"" << identity.instance << "\" }\n";
  };
  // Publish while tracing is switched off, then record complete spans for both frames.
  probe.on_disable = std::packaged_task<void()>([&] {
    const auto late = submit_keyed_linear_frame(run, 2);
    std::ofstream events(fixture.directory() / "events");
    span(events, measured, 0, 1);
    span(events, measured, 1, 2);
    span(events, late, 0, 3);
    span(events, late, 1, 4);
  });
  auto teardown = probe.on_disable.get_future();
  const auto report = scope.stop();
  run.close();
  require(teardown.wait_for(std::chrono::seconds(0)) == std::future_status::ready,
          "trace teardown did not publish the late frame");
  teardown.get();
  std::uint64_t calls = 0;
  for (const auto* rows : {&report.plugin_latency, &report.plugin_latency_unattributed}) {
    for (const auto& row : *rows)
      calls += row.calls;
  }
  require(calls == 1, "linear plugin selection must keep only the in-window frame: calls=" +
                          std::to_string(calls) + " status=" + report.plugin_latency_status);
}

void graph_message_trace_window() {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  const auto& execution = run_internal::core(run)->graph_execution();
  auto& probe = add_trace_probe(run);
  // Complete a handoff synchronously after the element commits its identity, before activation.
  probe.on_enable = std::packaged_task<void()>([&] {
    submit_measured_frame(run, 0);
    require(!execution.message_trace_epoch.load(), "message trace admitted pre-window work");
  });
  auto warmup = probe.on_enable.get_future();
  auto options = make_fast_measure_options();
  options.include_message_latency = true;
  auto scope = run.start_measurement(options);
  require(probe.enabled && warmup.wait_for(std::chrono::seconds(0)) == std::future_status::ready,
          "identity setup did not run the warmup");
  warmup.get();
  require(execution.message_trace_epoch.load(), "message gate closed during measurement");
  submit_measured_frame(run, 1);
  const auto report = scope.stop();
  require(report.outputs == 1 && !execution.message_trace_epoch.load(),
          "message gate must close with the one-frame window");
  run.close();
}

void blocked_trace_offer(bool during_setup, bool accept) {
  using namespace simaai::neat;
  using namespace simaai::neat::runtime;
  using Event = TraceGraphMessageEventType;
  constexpr auto timeout = std::chrono::seconds(15);
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  auto& probe = add_trace_probe(run);
  auto options = make_fast_measure_options();
  options.include_message_latency = true;
  options.message_latency_source = MetricsTraceSource::Auto;
  auto old = run.start_measurement(options);
  EdgeRouter router(run_internal::core(run)->graph_execution());
  DownstreamTarget stage{.edge_index = 0};
  std::promise<void> entered, resume;
  auto release = resume.get_future();
  EdgeRouterCallbacks callbacks;
  callbacks.dispatch_to_stage_group = [&](auto, auto, Sample&&, auto) {
    entered.set_value();
    require(release.wait_for(timeout) == std::future_status::ready, "offer was not released");
    return accept;
  };
  auto offer = std::async(std::launch::async, [&] {
    require(router.dispatch_to_target(stage, Sample{}, {}, callbacks) == accept,
            "unexpected stage dispatch outcome");
    return last_edge_event;
  });
  // Destroy the release promise before joining the worker if replacement throws.
  auto signal = std::move(resume);
  const auto finish = [&] {
    signal.set_value();
    require(offer.wait_for(timeout) == std::future_status::ready, "offer did not finish");
    require(offer.get() == static_cast<unsigned>(Event::EdgeSrcPush),
            "old offer emitted a queue or drop event in the replacement window");
  };
  require(entered.get_future().wait_for(timeout) == std::future_status::ready,
          "offer did not reach stage dispatch");
  std::future<void> setup;
  if (during_setup) {
    probe.on_enable = std::packaged_task<void()>(finish);
    setup = probe.on_enable.get_future();
  }
  auto current = run.start_measurement(options);
  if (during_setup) {
    require(setup.wait_for(timeout) == std::future_status::ready, "missing replacement setup");
    setup.get();
  } else {
    finish();
  }
  callbacks.dispatch_to_stage_group = [=](auto, auto, Sample&&, auto) { return accept; };
  last_edge_event = UINT32_MAX;
  require(router.dispatch_to_target(stage, Sample{}, {}, callbacks) == accept &&
              last_edge_event == static_cast<unsigned>(accept ? Event::QueueIn : Event::Drop),
          "in-window offer must emit its outcome");
  (void)current.stop();
  run.close();
}

// Two pulls hold reserved frames of one output. The first hands its frame on while a trace is
// active, and each allocation of that hand-off fails in turn: the slot is settled before the
// trace, so the failure cannot release the second pull's slot or lose its frame.
void commit_trace_failure_keeps_other_reservation() {
  using namespace simaai::neat;
  using namespace simaai::neat::runtime;
  using Clock = std::chrono::steady_clock;
  constexpr graph::NodeId kSink = 3;
  for (long index = 0;; ++index) {
    require(index < 1000, "a hand-off kept allocating");
    const auto core = RunCore::create_graph_compat();
    const auto sink = std::make_shared<GraphSinkQueue>(0, nullptr, GraphSinkQueue::Delivery::Owned);
    auto& execution = core->graph_execution();
    execution.sinks.emplace(kSink, sink);
    for (const std::int64_t frame_id : {1, 2}) {
      RuntimeSinkQueueMsg message;
      message.sample.frame_id = frame_id;
      message.sample.stream_id = std::string(128, 's'); // longer than any small-string buffer
      message.edge_index = 0;
      require(sink->push(std::move(message), 0), "the output rejected a frame");
    }
    Clock::time_point first_stamp;
    Clock::time_point second_stamp;
    auto first = core->graph_pull_msg(kSink, 0, &first_stamp);
    auto second = core->graph_pull_msg(kSink, 0, &second_stamp);
    require(first.has_value() && second.has_value(), "could not reserve both frames");
    execution.message_trace_epoch.store(1);
    last_edge_event = UINT32_MAX;
    allocation_failed = false;
    {
      ReservedSinkFrame reserved(*core, kSink, first_stamp);
      allocations_before_failure = index;
      try {
        reserved.commit(*first);
      } catch (const std::bad_alloc&) {
      }
      allocations_before_failure = -1;
    }
    execution.message_trace_epoch.store(0);
    require(core->graph_restore_reserved_sink_front(kSink, std::move(*second), second_stamp),
            "a failed hand-off released the other pull's reservation");
    RuntimeSinkQueueMsg back;
    require(sink->pop(back, 0) && back.sample.frame_id == 2 && sink->size() == 0U,
            "the other pull's frame was lost");
    if (!allocation_failed) {
      // The last hand-off ran the traced path of this binary's adapter to its end.
      require(index > 0 && last_edge_event ==
                               static_cast<unsigned>(TraceGraphMessageEventType::EdgeSinkRecv),
              "the hand-off was not traced, so no trace allocation was failed");
      std::cout << "hand-off allocations failed in turn: " << index << '\n';
      return;
    }
  }
}

void trace_stream_after_offer(const std::string& id, bool refuse) {
  using namespace simaai::neat;
  using namespace simaai::neat::runtime;
  GraphSinkQueue queue(1);
  RuntimeSinkQueueMsg reserved;
  std::chrono::steady_clock::time_point stamp;
  if (refuse) {
    require(queue.try_push(RuntimeSinkQueueMsg{}) &&
                queue.pop_with_restore_reservation(reserved, stamp, 0),
            "could not reserve the sole Latest slot");
  }
  Sample sample;
  sample.stream_id = id;
  ExecutionGraphRuntime execution;
  execution.message_trace_epoch.store(1);
  const auto args = trace_graph_message_push(&execution, 0, sample);
  require(args.has_value(), "missing active trace snapshot");
  const bool borrowed = args->stream_id.data() == sample.stream_id.data();
  {
    RuntimeSinkQueueMsg message{std::move(sample), 0};
    const auto result =
        enqueue_graph_sink_output(queue, OutputOptions::Latest(), std::move(message), 0);
    if (refuse) {
      require(result == FusedEncodedOutputEnqueueResult::DroppedIncoming, "expected refusal");
      queue.release_restore_reservation(stamp);
    } else {
      require(result == FusedEncodedOutputEnqueueResult::Enqueued && queue.pop(message, 0),
              "expected immediate consumption");
    }
  }
  // Never read a borrowed ID after the queued or refused message has been destroyed.
  require(!borrowed && args->stream_id == id, "trace stream ID did not survive the queue offer");
}

void graph_message_spans(bool plugins) {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  auto& probe = add_trace_probe(run);
  auto options = make_fast_measure_options();
  options.include_message_latency = true;
  options.include_plugin_latency = plugins;
  auto scope = run.start_measurement(options);
  submit_measured_frame(run, 1);
  const auto& entries = run_internal::core(run)->measurement_graph_entries;
  require(probe.enabled && entries && entries->size() == 1, "missing selected trace identities");
  const auto& key = entries->front();
  const auto& identity = probe.current;
  std::ostringstream fields;
  fields << ", run_id_hash = " << identity.run << ", graph_id_hash = " << identity.graph
         << ", stream_id = \"" << key.stream_id << "\", message_id = " << key.value
         << ", frame_id = 1";
  std::ofstream events(fixture.directory() / "events");
  events << "[1.000] sima_neat_edge:message: { event_type = 5" << fields.str() << " }\n";
  for (int type : {0, 1}) {
    events << "[1.00" << (type + 1) << "] sima_neat_plugin:plugin_span: { event_type = " << type
           << fields.str() << ", pipeline_segment_id = " << identity.segment
           << ", runtime_node_id = 0, plugin_instance_id = \"" << identity.instance << "\" }\n";
  }
  events.close();
  const auto result = scope.stop_with_plugin_percentiles();
  const auto& report = result.report;
  require(report.message_latency_status == "collected" &&
              report.path_timing.node_arrival.size() == 1,
          "message path timing must retain selected plugin spans");
  if (plugins) {
    require(report.plugin_latency_status == "collected" &&
                result.plugin_latency.size() + result.plugin_latency_unattributed.size() == 1,
            "explicit plugin tracing must publish the selected span");
  } else {
    require(report.plugin_latency_status == "off" && report.plugin_latency_source == "none" &&
                report.plugin_latency.empty() && report.plugin_latency_unattributed.empty() &&
                result.plugin_latency.empty() && result.plugin_latency_unattributed.empty(),
            "message-only tracing published disabled plugin latency or percentiles");
  }
  run.close();
}

void graph_replaces_trace_with_auto(bool plugins) {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  const auto core = run_internal::core(run);
  auto trace = make_fast_measure_options();
  trace.include_message_latency = true;
  auto old = run.start_measurement(trace);
  const auto epoch = core->measurement_epoch;
  trace.message_latency_source = MetricsTraceSource::Auto;
  if (plugins) {
    trace.include_plugin_latency = true;
    trace.plugin_latency_source = MetricsTraceSource::Auto;
  }
  auto current = run.start_measurement(trace);
  submit_measured_frame(run, 1);
  const auto stale = old.stop();
  const auto& execution = core->graph_execution();
  require(execution.message_trace_epoch.load() == core->measurement_epoch &&
              execution.trace_run_id_hash.load() != 0 && core->measurement_epoch != epoch &&
              fixture.calls().find("babeltrace2") == std::string::npos,
          "Auto replacement must own a new active trace after stale stop");
  require_retired_window(stale, trace.title, 1);
  require(run.push("in", TensorList{make_rgb_input(2)}), "unpulled trace input");
  require(core->measurement_graph_entries && core->measurement_graph_entries->size() == 2,
          "selection must include the unpulled admission");
  const auto report = current.stop();
  require(!core->measurement_graph_entries, "stop must release the selected keys");
  (void)current.stop();
  const auto calls = fixture.calls();
  require(calls.find("babeltrace2") != std::string::npos &&
              calls.find("babeltrace2") == calls.rfind("babeltrace2") &&
              report.message_latency_source == "lttng" &&
              report.plugin_latency_source == (plugins ? "lttng" : "none"),
          "only the successor should parse once");
  run.close();
}

void graph_optional_trace_unavailable(bool occupied) {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  auto other = make_measured_named_graph();
  auto trace = make_fast_measure_options();
  trace.include_message_latency = true;
  std::optional<MeasureScope> owner;
  if (occupied)
    owner.emplace(other.start_measurement(trace));
  else
    std::ofstream(fixture.directory() / "fail").close();
  trace.message_latency_source = MetricsTraceSource::Auto;
  auto scope = run.start_measurement(trace);
  submit_measured_frame(run, 1);
  require(!run_internal::core(run)->measurement_graph_entries,
          "unavailable trace retained input keys");
  const auto report = scope.stop();
  require(report.outputs == 1 && report.message_latency_status == "unavailable" &&
              report.message_latency_source == "none" && report.plugin_latency_status == "off" &&
              !report.warnings.empty() &&
              report.warnings.front().starts_with("LTTng metrics unavailable: "),
          "disabled plugin request must not require tracing");
  if (owner)
    require(run_internal::core(other)->graph_execution().message_trace_epoch.load(),
            "another Run must keep its collector");
  owner.reset();
  require(!run_internal::core(other)->measurement_graph_entries, "abandoned trace retained keys");
  run.close();
  other.close();
}

void graph_plugin_only_trace_failure() {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  auto options = make_fast_measure_options();
  options.include_plugin_latency = true;
  options.plugin_latency_source = MetricsTraceSource::Auto;
  auto previous = run.start_measurement(options);
  auto next = run.start_measurement(options);
  previous = std::move(next);
  std::ofstream(fixture.directory() / "fail-stop").close();
  const auto report = previous.stop();
  require(report.plugin_latency_status == "failed" && report.message_latency_status == "off" &&
              report.message_latency_source == "none",
          "collector failure must not enable message tracing");
  run.close();
}

void graph_auto_trace_off() {
  using namespace simaai::neat;
  PrivateTraceCommands fixture("off");
  auto run = make_measured_named_graph();
  auto trace = make_fast_measure_options();
  trace.include_message_latency = true;
  trace.message_latency_source = MetricsTraceSource::Auto;
  auto scope = run.start_measurement(trace);
  require(terminal_queue_timing(run), "Off must preserve message queue timing");
  const auto report = scope.stop();
  require(fixture.calls().empty() && report.message_latency_status == "off" &&
              report.options.message_latency_source == MetricsTraceSource::Auto,
          "Off must suppress Auto without changing report options");
  run.close();
}

void graph_latest_measurement() {
  using namespace simaai::neat;
  Graph graph;
  graph.add(nodes::Input("in"));
  graph.add(nodes::Output("out", OutputOptions::Latest()));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  auto run = graph.build(TensorList{make_rgb_input(0)}, options);
  auto measure = make_fast_measure_options();
  measure.include_edge_latency = true;
  auto scope = run.start_measurement(measure);
  for (int i = 0; i < kWindowFrames; ++i) {
    require(run.push("in", make_keyed_sample(i)), "Latest push");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
    while (run_internal::stats(run).outputs_ready < static_cast<std::uint64_t>(i + 1)) {
      require(std::chrono::steady_clock::now() < deadline, "Latest publication timed out");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  const auto newest = run.pull("out", kTimeoutMs);
  require(newest && newest->frame_id == kWindowFrames - 1, "Latest must retain the newest frame");
  const auto report = scope.stop();
  const auto exported = nlohmann::json::parse(run_to_json(run, report));
  run.close();
  require(report.counters.outputs_ready == kWindowFrames && report.outputs == 1 &&
              report.counters.outputs_dropped == kWindowFrames - 1 &&
              exported.at("run").at("measurement").at("survivor_biased") == true,
          "Latest must report terminal losses, got " +
              std::to_string(report.counters.outputs_dropped));
  const auto sink =
      std::find_if(report.edge_latency.begin(), report.edge_latency.end(),
                   [](const auto& e) { return e.attribution_source == "graph_sink_queue"; });
  require(sink != report.edge_latency.end() && sink->samples == 1, "evictions are not handoffs");
}

void graph_two_output_cadence() {
  using namespace simaai::neat;
  Graph graph;
  auto input = nodes::Input("in");
  for (const auto* name : {"a", "b"})
    graph.connect(input, nodes::Output(name, OutputOptions::EveryFrame(8)));
  auto run = graph.build(TensorList{make_rgb_input(0)});
  auto scope = run.start_measurement(make_fast_measure_options());
  for (int i = 0; i < kWindowFrames; ++i) {
    require(run.push("in", TensorList{make_rgb_input(i)}), "fanout push");
    for (const auto* name : {"a", "b"})
      require_measured_output(run.pull(name, kTimeoutMs), "fanout pull");
  }
  const auto report = scope.stop();
  run.close();
  require(report.outputs == 2 * kWindowFrames && report.frame_gap.count == 2 * kWindowFrames - 1,
          "gaps must span outputs, including two pulls for one input");
}

void graph_replaces_private_trace(bool check_contention) {
  using namespace simaai::neat;
  PrivateTraceCommands fixture;
  auto run = make_measured_named_graph();
  const auto& execution = run_internal::core(run)->graph_execution();
  auto trace = make_fast_measure_options();
  trace.include_message_latency = true;
  trace.message_latency_source = MetricsTraceSource::Lttng;
  trace.title = "outgoing trace";
  auto old = run.start_measurement(trace);
  require(execution.message_trace_epoch.load() && execution.trace_run_id_hash.load() != 0 &&
              execution.trace_graph_id_hash.load() != 0 && !fixture.calls().empty(),
          "explicit private trace must start with valid message identities");
  if (check_contention) {
    const auto first_run_hash = execution.trace_run_id_hash.load();
    for (int attempt = 0; attempt < 2; ++attempt) {
      std::string refusal;
      try {
        auto contender = run.start_measurement(trace);
      } catch (const std::runtime_error& error) {
        refusal = error.what();
      }
      require_contains(refusal, "already active",
                       "a required trace must not evict the current owner");
      require(execution.message_trace_epoch.load() &&
                  execution.trace_run_id_hash.load() == first_run_hash,
              "an unsuccessful start must not disarm the active trace");
    }
    (void)old.stop();
    run.close();
    return;
  }
  auto replacement = run.start_measurement(make_fast_measure_options());
  const bool still_armed = execution.message_trace_epoch.load() ||
                           execution.trace_run_id_hash.load() != 0 ||
                           execution.trace_graph_id_hash.load() != 0;
  submit_measured_frame(run, 1);
  const auto stale = old.stop();
  const bool parsed = fixture.calls().find("babeltrace2\n") != std::string::npos;
  submit_measured_frame(run, 2);
  const auto current = replacement.stop();
  run.close();
  require(!still_armed && !parsed,
          std::string("replacement must disable stale trace without parsing it; armed=") +
              (still_armed ? "yes" : "no") + " parser=" + (parsed ? "yes" : "no"));
  require_retired_window(stale, "outgoing trace", 1);
  require_two_frame_window(current, false);
}

void private_trace_collector_slot(bool old_cleanup) {
  using namespace simaai::neat::pipeline_internal;
  PrivateTraceCommands fixture;
  InternalMetricsTraceOptions options;
  options.trace_dir = fixture.directory().string();
  std::optional<LttngMetricsCollector> owner{std::in_place, options, TraceIdentityContext{}};
  std::string error;
  require(owner->start(&error), "private trace owner failed: " + error);
  LttngMetricsCollector successor(options, {});
  if (old_cleanup) {
    require(owner->stop_and_destroy(&error), "private owner stop failed: " + error);
    require(successor.start(&error), "private successor failed: " + error);
    owner->cleanup_noexcept();
    owner.reset();
  } else {
    LttngMetricsCollector refused(options, {});
    require(!refused.start(&error), "private contender unexpectedly acquired the owned slot");
    require_contains(error, "already active", "fixture requires the real active-collector refusal");
  }
  LttngMetricsCollector third(options, {});
  require(!third.start(&error), "non-owner cleanup released another private collector's slot");
  require_contains(error, "already active",
                   "active trace owner must still exclude a third request");
  require((old_cleanup ? successor : *owner).stop_and_destroy(&error),
          "private active stop failed");
  require(third.start(&error) && third.stop_and_destroy(&error),
          "the rightful owner's stop must release the private test slot");
}

void graph_unmatched_pulls_keep_cadence() {
  using namespace simaai::neat;
  graph::Graph g;
  const auto pass = g.add(make_graph_pass_node("unmatched-pass"));
  auto run = graph::build(std::move(g));
  const auto output = run.output(pass);
  auto options = make_fast_measure_options();
  options.include_edge_latency = true;
  auto scope = run.start_measurement(options);
  auto unkeyed = sample_from_tensors(TensorList{make_rgb_input(0)});
  unkeyed.frame_id = unkeyed.input_seq = unkeyed.orig_input_seq = -1;
  require(run.push(pass, Sample{unkeyed}) && run.push(pass, Sample{unkeyed}),
          "unkeyed inputs must be admitted");
  auto ambiguous = make_keyed_sample(1);
  require(run.push(pass, Sample{ambiguous}) && run.push(pass, Sample{ambiguous}),
          "ambiguous identity does not prevent input admission");
  for (int i = 0; i < 4; ++i) {
    require_measured_output(output.pull(kTimeoutMs), "unmatched output");
  }
  const auto report = scope.stop();
  run.stop();
  require(report.counters.outputs_ready == 4 && report.outputs == 4 &&
              report.input.push_count == 4 && report.input.avg_push_us > 0.0 &&
              report.frame_gap.count == 3 && report.end_to_end.count == 0 &&
              report.graph_sample_timing_unkeyed == 2 && report.graph_sample_timing_misses == 4,
          "unmatched frames must count for cadence and admission without inventing correlation");
}

void model_benchmark_projection_uses_same_window_reports() {
  using namespace simaai::neat;

  // Both windows ran past num_samples to satisfy the minimum duration. Each output is one batch
  // of four inferences.
  constexpr int kLatencyBatches = 2 * kSamples;
  MeasureReport latency = make_complete_measure_report(kLatencyBatches, /*logical_batch_size=*/4);
  latency.end_to_end.avg_ms = 7.5;
  latency.end_to_end.p50_ms = 7.0;
  latency.end_to_end.p95_ms = 9.0;
  latency.end_to_end.p99_ms = 11.0;
  latency.throughput_batches_per_s = 1.0;
  latency.throughput_inferences_per_s = 4.0;

  constexpr int kThroughputBatches = 3 * kSamples;
  MeasureReport throughput =
      make_complete_measure_report(kThroughputBatches, /*logical_batch_size=*/4);
  throughput.elapsed_s = 31.5;
  throughput.throughput_batches_per_s = 12.5;
  throughput.throughput_inferences_per_s = 50.0;
  throughput.end_to_end.avg_ms = 99.0;

  Telemetry telemetry;
  telemetry.status = "ok";
  telemetry.samples = 3;
  telemetry.power_som_watts.samples = 3;
  telemetry.power_som_watts.mean = 8.25;
  telemetry.power_som_watts.maximum = 9.5;

  const BenchmarkReport report = internal::build_benchmark_report_from_measurements(
      latency, throughput, kSamples, kLatencyBatches, kThroughputBatches, telemetry);

  require(report.latency_ms == 7.5,
          "Model::benchmark projection must publish latency from latency measurement window");
  require(report.latency_p50_ms == 7.0 && report.latency_p95_ms == 9.0 &&
              report.latency_p99_ms == 11.0,
          "Model::benchmark projection must publish latency percentiles from the same window");
  require(report.fps == 50.0,
          "Model::benchmark projection must publish logical inferences/s from throughput window");
  require(report.throughput_samples == 4 * kThroughputBatches,
          "Model::benchmark projection must publish the measured throughput inference count; "
          "got " +
              std::to_string(report.throughput_samples));
  require_near(report.throughput_duration_ms, 31500.0, "throughput window length");
  require(report.avg_power_watts == 8.25 && report.peak_power_watts == 9.5,
          "Model::benchmark projection must publish Sentinel SoM power mean and peak");
  // Energy covers num_samples inferences at the measured inference rate, not the longer
  // window: 8.25 W * 4 inferences / 50 inferences/s.
  require_near(report.energy_joules, 0.66, "energy for num_samples inferences");
  require(report.telemetry.status == "ok" && report.telemetry.samples == 3,
          "Model::benchmark projection must carry the Sentinel telemetry");

  require(throws_benchmark_projection_error(latency, throughput, kSamples, kThroughputBatches,
                                            "latency measured output count"),
          "Model::benchmark projection must check the latency window against its own count");
  require(throws_benchmark_projection_error(latency, throughput, kLatencyBatches, kSamples,
                                            "throughput measured output count"),
          "Model::benchmark projection must check the throughput window against its own count");
}

void model_benchmark_projection_counts_inferences_for_odd_num_samples() {
  using namespace simaai::neat;

  // num_samples=3 at batch 2 needs two whole batches; the throughput window ran on to seven.
  constexpr int kNumSamples = 3;
  const MeasureReport latency = make_complete_measure_report(2, /*logical_batch_size=*/2);
  const MeasureReport throughput = make_complete_measure_report(7, /*logical_batch_size=*/2);
  Telemetry telemetry;
  telemetry.status = "ok";
  telemetry.power_som_watts.samples = 2;
  telemetry.power_som_watts.mean = 6.0;
  telemetry.power_som_watts.maximum = 6.5;

  const BenchmarkReport report = internal::build_benchmark_report_from_measurements(
      latency, throughput, kNumSamples, 2, 7, telemetry);
  require(report.fps == 20.0, "batch-2 FPS must be twice the batch rate");
  require(report.throughput_samples == 14,
          "batch-2 throughput_samples must count inferences; got " +
              std::to_string(report.throughput_samples));
  // 6 W * 3 inferences / 20 inferences/s.
  require_near(report.energy_joules, 0.9, "batch-2 energy for num_samples inferences");
  require_near(report.energy_joules * report.fps / (report.avg_power_watts * kNumSamples), 1.0,
               "batch-2 energy and FPS must use the same unit");

  const MeasureReport one = make_complete_measure_report(kSamples, /*logical_batch_size=*/1);
  telemetry.power_som_watts.mean = 5.0;
  const BenchmarkReport batch_one = internal::build_benchmark_report_from_measurements(
      one, one, kSamples, kSamples, kSamples, telemetry);
  require(batch_one.throughput_samples == kSamples && batch_one.fps == 10.0,
          "batch-1 counts and FPS must not change");
  // 5 W * 4 inferences / 10 inferences/s.
  require_near(batch_one.energy_joules, 2.0, "batch-1 energy for num_samples inferences");
}

void model_benchmark_projection_without_power_keeps_kpis() {
  using namespace simaai::neat;

  const MeasureReport latency = make_complete_measure_report(kSamples, /*logical_batch_size=*/1);
  const MeasureReport throughput = make_complete_measure_report(kSamples, /*logical_batch_size=*/1);
  Telemetry telemetry;
  telemetry.status = "Sentinel is not reachable";

  const BenchmarkReport report = internal::build_benchmark_report_from_measurements(
      latency, throughput, kSamples, kSamples, kSamples, telemetry);
  require(report.latency_ms > 0.0 && report.fps > 0.0,
          "missing telemetry must not hide latency or FPS");
  require(report.avg_power_watts == 0.0 && report.peak_power_watts == 0.0 &&
              report.energy_joules == 0.0,
          "missing telemetry must leave the power fields at zero");
  require(report.telemetry.status == "Sentinel is not reachable",
          "missing telemetry must report its reason");
}

void model_benchmark_projection_rejects_unreliable_correlation() {
  using namespace simaai::neat;

  MeasureReport latency = make_complete_measure_report(kSamples, /*logical_batch_size=*/2);
  MeasureReport throughput = make_complete_measure_report(kSamples, /*logical_batch_size=*/2);
  latency.graph_sample_timing_misses = 1;
  require(throws_benchmark_projection_error(latency, throughput, kSamples, "unreliable"),
          "Model::benchmark projection must reject latency windows with correlation misses");

  latency = make_complete_measure_report(kSamples, /*logical_batch_size=*/2);
  throughput.graph_sample_timing_unkeyed = 1;
  require(throws_benchmark_projection_error(latency, throughput, kSamples, "unreliable"),
          "Model::benchmark projection must reject throughput windows with unkeyed samples");
}

void model_benchmark_projection_rejects_bad_batch_arithmetic() {
  using namespace simaai::neat;

  MeasureReport latency = make_complete_measure_report(kSamples, /*logical_batch_size=*/4);
  MeasureReport throughput = make_complete_measure_report(kSamples, /*logical_batch_size=*/4);
  throughput.throughput_inferences_per_s = throughput.throughput_batches_per_s;
  require(throws_benchmark_projection_error(latency, throughput, kSamples, "logical batch size"),
          "Model::benchmark projection must reject batches/s reported as logical inferences/s");
}

void measurement_boolean_flags_make_profiling_explicit() {
  using namespace simaai::neat;

  const MeasureOptions default_opt;
  require(!default_opt.include_plugin_latency,
          "default MeasureOptions must not enable plugin profiling");
  require(!default_opt.include_edge_latency,
          "default MeasureOptions must not enable graph queue/edge diagnostics");
  require(!default_opt.include_message_latency,
          "default MeasureOptions must not enable message tracing");
  require(!default_opt.include_power,
          "default MeasureOptions must not start measurement-local power monitoring");
  require(default_opt.logical_batch_size == 0,
          "default MeasureOptions must request the automatic logical batch size (0); got " +
              std::to_string(default_opt.logical_batch_size));

  const Tensor seed = make_rgb_input(0);
  Run run = make_benchmark_style_rgb_run(seed);
  MeasureScope scope = run.start_measurement();
  require(run.push(TensorList{make_rgb_input(1)}), "e2e-only measured push should succeed");
  require_measured_output(run.pull(kTimeoutMs), "e2e-only measured pull");
  const MeasureReport report = scope.stop();
  run.close();
  require(report.plugin_latency_status == "off" && report.plugin_latency_source == "none",
          "e2e-only measurement must report plugin latency off/none");
  require(report.plugin_latency.empty() && report.plugin_latency_unattributed.empty(),
          "e2e-only measurement must not collect plugin latency rows");
  require(report.message_latency_status == "off" && report.message_latency_source == "none",
          "e2e-only measurement must report message tracing off/none");
  require(report.options.logical_batch_size == 1 &&
              report.throughput_inferences_per_s == report.throughput_batches_per_s,
          "a Run built without a model must count one inference per output by default");

  MeasureOptions plugin_opt;
  plugin_opt.include_plugin_latency = true;
  require(plugin_opt.include_plugin_latency,
          "plugin latency must be a simple explicit boolean in MeasureOptions");
}

} // namespace

RUN_TEST(
    "unit_benchmark_measurement_contract_test", ([] {
      std::vector<std::string> failures;
      const auto run_case = [&](std::string name, const std::function<void()>& fn) {
        try {
          fn();
        } catch (const std::exception& e) {
          failures.push_back(std::move(name) + ": " + e.what());
        }
      };

      run_case("linear_trace_start", [] { exclude_trace_startup(false); });
      run_case("linear_trace_teardown", linear_trace_teardown_excludes_late_frame);
      run_case("graph_trace_start", [] { exclude_trace_startup(true); });
      run_case("message_window", graph_message_trace_window);
      for (bool refuse : {false, true}) {
        const std::string outcome = refuse ? "drop" : "queue_in";
        run_case(outcome + "_during_setup", [=] { blocked_trace_offer(true, !refuse); });
        run_case(outcome + "_after_activation", [=] { blocked_trace_offer(false, !refuse); });
        run_case(outcome + "_short", [=] { trace_stream_after_offer("cam", refuse); });
        run_case(outcome + "_long",
                 [=] { trace_stream_after_offer(std::string(128, 's'), refuse); });
      }
      run_case("message_only_spans", [] { graph_message_spans(false); });
      run_case("message_and_plugin_spans", [] { graph_message_spans(true); });
      run_case("both_auto", [] { graph_replaces_trace_with_auto(true); });
      run_case("message_auto", [] { graph_replaces_trace_with_auto(false); });
      run_case("another_trace", [] { graph_optional_trace_unavailable(true); });
      run_case("failed_trace", [] { graph_optional_trace_unavailable(false); });
      run_case("plugin_only_failure", graph_plugin_only_trace_failure);
      run_case("auto_off", graph_auto_trace_off);
      run_case("latest_measurement", graph_latest_measurement);
      run_case("two_outputs", graph_two_output_cadence);
      run_case("refused_collector_keeps_owner", [] { private_trace_collector_slot(false); });
      run_case("retired_collector_keeps_successor", [] { private_trace_collector_slot(true); });
      run_case("graph_replaces_private_trace", [] { graph_replaces_private_trace(false); });
      run_case("graph_failed_trace_start_keeps_owner", [] { graph_replaces_private_trace(true); });
      run_case("process_cpu_window", process_cpu_window_reports_cost_separately_from_utilization);
      run_case("benchmark_style_tensorlist_latency",
               benchmark_style_tensorlist_push_must_collect_latency_for_every_output);
      run_case("keyed_sample_latency_control",
               keyed_sample_push_is_a_control_that_collects_exact_latency_samples);
      run_case("model_runner_pull_is_singular",
               model_runner_pull_returns_one_ready_output_at_a_time);
      run_case("logical_batch_throughput", logical_batch_size_controls_inference_throughput);
      run_case("graph_sample_timing_counter_deltas",
               graph_sample_timing_counters_are_measurement_window_deltas);
      run_case("composite_close_preserves_active_measurement_node_metrics",
               composite_close_preserves_active_measurement_node_metrics);
      run_case("internal_graph_run_measurement",
               internal_graph_run_measurement_collects_e2e_latency_and_throughput);
      run_case("graph_edge_latency_window", graph_edge_latency_window);
      run_case("graph_measurement_boundaries", graph_measurement_boundaries);
      run_case("edge_latency_window_math", edge_latency_window_math);
      run_case("overlapping_reservations", queue_overlapping_reservations);
      run_case("commit_trace_failure_keeps_other_reservation",
               commit_trace_failure_keeps_other_reservation);
      run_case("queue_timing_window_transitions", queue_timing_window_transitions);
      run_case("graph_measurement_window_isolation", graph_measurement_window_isolation);
      run_case("graph_edge_to_default_replacement",
               [] { graph_replaces_measurement_observers(false); });
      run_case("graph_edge_to_edge_replacement",
               [] { graph_replaces_measurement_observers(true); });
      run_case("linear_measurement_replacement", linear_replaces_measurement_observers);
      run_case("graph_measurement_move_assignment", graph_move_assigns_default_window);
      run_case("graph_message_only_wait", graph_message_only_keeps_queue_wait_without_rows);
      run_case("graph_unmatched_pulls_keep_cadence", graph_unmatched_pulls_keep_cadence);
      run_case("model_benchmark_projection", model_benchmark_projection_uses_same_window_reports);
      run_case("model_benchmark_projection_counts_inferences_for_odd_num_samples",
               model_benchmark_projection_counts_inferences_for_odd_num_samples);
      run_case("model_benchmark_projection_without_power",
               model_benchmark_projection_without_power_keeps_kpis);
      run_case("model_benchmark_projection_rejects_unreliable_correlation",
               model_benchmark_projection_rejects_unreliable_correlation);
      run_case("model_benchmark_projection_rejects_bad_batch_arithmetic",
               model_benchmark_projection_rejects_bad_batch_arithmetic);
      run_case("measurement_boolean_flags_make_profiling_explicit",
               measurement_boolean_flags_make_profiling_explicit);
      run_case("benchmark_options_api_is_additive", benchmark_options_api_is_additive);
      run_case("synthetic_benchmark_rejects_planar_images",
               synthetic_benchmark_rejects_planar_images);
      run_case("many_synthetic_inputs_validate_specs_before_allocating",
               many_synthetic_inputs_validate_specs_before_allocating);
      run_case("synthetic_inputs_beyond_the_memory_slot_limit_share_one_device_allocation",
               synthetic_inputs_beyond_the_memory_slot_limit_share_one_device_allocation);
      run_case("provided_image_inputs_need_one_tensor_with_image_format",
               provided_image_inputs_need_one_tensor_with_image_format);
      run_case("provided_tensor_inputs_match_ingress_contracts",
               provided_tensor_inputs_match_ingress_contracts);
      run_case("provided_tensor_inputs_follow_multi_ingress_order",
               provided_tensor_inputs_follow_multi_ingress_order);
      run_case("provided_image_geometry_rejects_conflicting_original_size",
               provided_image_geometry_rejects_conflicting_original_size);
      run_case("provided_image_supplies_boxdecode_source_geometry",
               provided_image_supplies_boxdecode_source_geometry);
      run_case("provided_tensor_keeps_its_preprocess_metadata",
               provided_tensor_keeps_its_preprocess_metadata);
      run_case("benchmark_build_options_prefer_runtime_metadata",
               benchmark_build_options_prefer_runtime_metadata);
      run_case("benchmark_preprocess_meta_defaults",
               benchmark_preprocess_meta_defaults_to_model_geometry);
      run_case("benchmark_image_input_uses_requested_source_size",
               benchmark_image_input_uses_requested_source_size);
      run_case("benchmark_image_input_defaults_to_model_size",
               benchmark_image_input_defaults_to_model_size);
      run_case("benchmark_tensor_input_keeps_model_shape",
               benchmark_tensor_input_keeps_model_shape);
      run_case("benchmark_preprocess_meta_matches_allocated_image_size",
               benchmark_preprocess_meta_matches_allocated_image_size);
      run_case("benchmark_disabled_resize_keeps_decode_recipe_geometry",
               benchmark_disabled_resize_keeps_decode_recipe_geometry);
      run_case("benchmark_preprocess_meta_explicit_geometry",
               benchmark_preprocess_meta_supports_explicit_geometry);
      run_case("benchmark_preprocess_meta_invalid_options",
               benchmark_preprocess_meta_rejects_invalid_options);

      require(failures.empty(), join_failures(failures));
    }));
