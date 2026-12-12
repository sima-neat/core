#include "pipeline/internal/sima/BoxDecodeKernelAdmission.h"
#include "support/legacy_input_memory_policy.h"
#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "graph/Graph.h"
#include "graph/GraphBuild.h"
#include "graph/StageExecutor.h"
#include "graph/nodes/StageNode.h"
#include "model/internal/ModelInternal.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Run.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "support/cold_contract_gst_init.h"
#include "test_main.h"
#include "perf/process_cpu_metrics.h"
#include "test_utils.h"

#include <gst/allocators/gstdmabuf.h>
#include <gst/gst.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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

void model_benchmark_projection_uses_same_window_reports() {
  using namespace simaai::neat;

  // Both windows ran past num_samples to satisfy the minimum duration.
  constexpr int kLatencySamples = 2 * kSamples;
  MeasureReport latency = make_complete_measure_report(kLatencySamples, /*logical_batch_size=*/4);
  latency.end_to_end.avg_ms = 7.5;
  latency.end_to_end.p50_ms = 7.0;
  latency.end_to_end.p95_ms = 9.0;
  latency.end_to_end.p99_ms = 11.0;
  latency.throughput_batches_per_s = 1.0;
  latency.throughput_inferences_per_s = 4.0;

  constexpr int kThroughputSamples = 3 * kSamples;
  MeasureReport throughput =
      make_complete_measure_report(kThroughputSamples, /*logical_batch_size=*/4);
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
      latency, throughput, kSamples, kLatencySamples, kThroughputSamples, telemetry);

  require(report.latency_ms == 7.5,
          "Model::benchmark projection must publish latency from latency measurement window");
  require(report.latency_p50_ms == 7.0 && report.latency_p95_ms == 9.0 &&
              report.latency_p99_ms == 11.0,
          "Model::benchmark projection must publish latency percentiles from the same window");
  require(report.fps == 50.0,
          "Model::benchmark projection must publish logical inferences/s from throughput window");
  require(report.throughput_samples == kThroughputSamples,
          "Model::benchmark projection must publish the measured throughput input count");
  require_near(report.throughput_duration_ms, 31500.0, "throughput window length");
  require(report.avg_power_watts == 8.25 && report.peak_power_watts == 9.5,
          "Model::benchmark projection must publish Sentinel SoM power mean and peak");
  // Energy covers num_samples batches at the measured batch rate, not logical inferences/s
  // and not the longer window: 8.25 W * 4 batches / 12.5 batches/s.
  require_near(report.energy_joules, 2.64, "energy for num_samples inputs");
  require(report.telemetry.status == "ok" && report.telemetry.samples == 3,
          "Model::benchmark projection must carry the Sentinel telemetry");

  require(throws_benchmark_projection_error(latency, throughput, kSamples, kThroughputSamples,
                                            "latency measured output count"),
          "Model::benchmark projection must check the latency window against its own count");
  require(throws_benchmark_projection_error(latency, throughput, kLatencySamples, kSamples,
                                            "throughput measured output count"),
          "Model::benchmark projection must check the throughput window against its own count");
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

  MeasureOptions plugin_opt;
  plugin_opt.include_plugin_latency = true;
  require(plugin_opt.include_plugin_latency,
          "plugin latency must be a simple explicit boolean in MeasureOptions");
}

} // namespace

RUN_TEST("unit_benchmark_measurement_contract_test", ([] {
           std::vector<std::string> failures;
           const auto run_case = [&](std::string name, const std::function<void()>& fn) {
             try {
               fn();
             } catch (const std::exception& e) {
               failures.push_back(std::move(name) + ": " + e.what());
             }
           };

           run_case("process_cpu_window",
                    process_cpu_window_reports_cost_separately_from_utilization);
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
           run_case("model_benchmark_projection",
                    model_benchmark_projection_uses_same_window_reports);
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
