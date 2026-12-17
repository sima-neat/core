#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/gst/InputStreamInternal.h"
#include "model/Model.h"
#include "pipeline/NeatError.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "nodes/io/Input.h"
#include "nodes/common/Output.h"
#include "test_main.h"
#include "test_utils.h"
#include <opencv2/core.hpp>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#include "support/legacy_input_memory_policy.h"

namespace {
thread_local bool count_tensor_admission_allocations = false;
thread_local unsigned tensor_admission_allocations = 0;
} // namespace

void* operator new(std::size_t size) {
  if (count_tensor_admission_allocations)
    ++tensor_admission_allocations;
  if (void* memory = std::malloc(size ? size : 1U))
    return memory;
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
using namespace simaai::neat;
template <class Fn> void rejects(Fn fn, const char* code) {
  try {
    fn();
  } catch (const NeatError& e) {
    require(e.report().error_code == code, "wrong structured rejection code");
    require(!e.report().repro_note.empty(), "rejection must carry diagnostic");
    return;
  }
  throw std::runtime_error("invalid input metadata was accepted");
}
void queue_contract() {
  Tensor seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x4A);
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::RGB;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.max_width = 96;
  options.max_height = 96;
  options.max_depth = 3;
  Graph graph;
  graph.add(nodes::Input(options));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));
  RunOptions run_options;
  run_options.queue_depth = 1;
  run_options.overflow_policy = OverflowPolicy::KeepLatest;
  run_options.advanced.copy_input = true;
  Run run = graph.build(TensorList{seed}, run_options);
  require(run.try_push(TensorList{seed}), "warm input refused");
  require(!run.pull_tensors(2000).empty(), "warm output missing");
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  std::unique_lock gate(core->latency_mu);
  require(run.try_push(TensorList{seed}), "gate input refused");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool parked = false;
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lock(core->pipeline.in_mu);
      parked = core->pipeline.in_queue.empty();
    }
    if (parked)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(parked, "worker did not reach gate");
  require(run.try_push(TensorList{seed}), "pending input refused");
  const auto enqueued = core->inputs_enqueued.load();
  const auto dropped = core->inputs_dropped.load();
  cv::Mat oversized(48, 97, CV_8UC3);
  auto short_tensor = seed;
  short_tensor.storage = make_cpu_owned_storage(1);
  rejects([&] { run.try_push(std::vector<cv::Mat>{oversized}); }, error_codes::kInputCapacity);
  rejects([&] { run.try_push(TensorList{short_tensor}); }, error_codes::kInputShape);
  rejects([&] { run.try_push(Sample{sample_from_tensors(TensorList{short_tensor})}); },
          error_codes::kInputShape);
  require(core->inputs_enqueued.load() == enqueued && core->inputs_dropped.load() == dropped,
          "rejected input consumed queue admission or evicted valid input");
  require(!core->stop_requested.load(), "caller rejection poisoned Run");
  {
    std::lock_guard lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1, "pending work lost");
  }
  gate.unlock();
  require(!run.pull_tensors(2000).empty(), "gate output missing after rejection");
  require(!run.pull_tensors(2000).empty(), "pending output missing after rejection");
  require(!run.run(TensorList{seed}, 2000).empty(), "same Run did not recover after rejection");
  run.stop();
}

void aggregate_queue_contract() {
  Tensor image =
      Tensor::from_vector(std::vector<std::uint8_t>(48 * 64, 7), {48, 64}, TensorMemory::CPU);
  image.layout = TensorLayout::HW;
  Tensor points =
      Tensor::from_vector(std::vector<std::int32_t>(128, 3), {64, 2}, TensorMemory::CPU);
  const TensorList seed{image, image, points};
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::UINT8;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.max_width = 64;
  options.max_height = 48;
  options.max_depth = 1;
  Graph graph;
  graph.add(nodes::Input(options));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));
  RunOptions run_options;
  run_options.queue_depth = 1;
  run_options.overflow_policy = OverflowPolicy::KeepLatest;
  Run run = graph.build(seed, run_options);
  const auto check_output = [](const TensorList& output) {
    require(output.size() == 3 && output[0].dtype == TensorDType::UInt8 &&
                output[1].dtype == TensorDType::UInt8 && output[2].dtype == TensorDType::Int32,
            "mixed input traversal lost independent member types");
  };
  require(run.try_push(seed), "mixed warm input refused");
  check_output(run.pull_tensors(2000));
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  std::unique_lock gate(core->latency_mu);
  require(run.try_push(seed), "mixed gate input refused");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool parked = false;
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lock(core->pipeline.in_mu);
      parked = core->pipeline.in_queue.empty();
    }
    if (parked)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(parked, "mixed worker did not reach gate");
  require(run.try_push(seed), "mixed pending input refused");
  const auto enqueued = core->inputs_enqueued.load();
  const auto dropped = core->inputs_dropped.load();
  auto invalid = seed;
  invalid.back().storage = make_cpu_owned_storage(1);
  rejects([&] { run.try_push(invalid); }, error_codes::kInputShape);
  rejects([&] { run.try_push(Sample{sample_from_tensors(invalid)}); }, error_codes::kInputShape);
  require(core->inputs_enqueued.load() == enqueued && core->inputs_dropped.load() == dropped &&
              !core->stop_requested.load(),
          "invalid later member altered queue or terminal state");
  {
    std::lock_guard lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1, "invalid later member evicted pending input");
  }
  gate.unlock();
  check_output(run.pull_tensors(2000));
  check_output(run.pull_tensors(2000));
  check_output(run.run(seed, 2000));
  run.stop();
}

void named_input_seed_capacity() {
  InputOptions options;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input("in", options));
  graph.add(nodes::Output());
  Run run = graph.build(TensorList{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB)});
  const Tensor wide = make_color_tensor(97, 48, ImageSpec::PixelFormat::RGB);
  const Tensor tall = make_color_tensor(64, 49, ImageSpec::PixelFormat::RGB);
  for (const Tensor& oversized : {wide, tall}) {
    require_neat_error([&] { run.push(TensorList{oversized}); }, error_codes::kInputCapacity);
    require_neat_error([&] { run.try_push(TensorList{oversized}); }, error_codes::kInputCapacity);
  }
  // A batch with one oversized frame is refused as a whole: nothing before it is queued.
  const Tensor batched = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x11);
  require_neat_error(
      [&] {
        run.push(make_bundle_sample(
            {sample_from_tensors(TensorList{batched}), sample_from_tensors(TensorList{wide})}));
      },
      error_codes::kInputCapacity);
  const Tensor valid = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x5C);
  require(run.push(TensorList{valid}), "Run refused a valid frame after a capacity rejection");
  const TensorList output = run.pull_tensors(2000);
  require(output.size() == 1 &&
              output.front().copy_dense_bytes_tight() == valid.copy_dense_bytes_tight(),
          "valid frame did not round-trip after a capacity rejection");
  run.stop();
}

void named_input_closed_capacity() {
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::RGB;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.max_width = 64;
  Graph graph;
  graph.add(nodes::Input("in", options));
  graph.add(nodes::Output());
  Run run = graph.build(TensorList{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB)});
  const TensorList oversized{make_color_tensor(65, 48, ImageSpec::PixelFormat::RGB)};
  require_neat_error([&] { run.push("in", oversized); }, error_codes::kInputCapacity);
  run.close_input();
  require(!run.push("in", oversized), "push should return false after close_input");
  require(!run.try_push("in", oversized), "try_push should return false after close_input");
  require_contains(run.last_error(), "input is closed", "late push should explain refusal");
  run.stop();
}

Tensor make_float_tensor(std::vector<std::int64_t> shape, float value) {
  std::size_t count = 1;
  for (const auto dim : shape)
    count *= static_cast<std::size_t>(dim);
  return Tensor::from_vector(std::vector<float>(count, value), std::move(shape), TensorMemory::CPU);
}

void named_encoded_capacity() {
  InputOptions options;
  options.payload_type = PayloadType::Encoded;
  options.format = FormatTag::ENCODED;
  options.caps_override = "image/jpeg,width=(int)16,height=(int)16,framerate=(fraction)30/1";
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input("in", options));
  graph.add(nodes::Output());
  RunOptions limits;
  limits.advanced.max_input_bytes = 4;
  const auto seed = make_encoded_sample({0xff, 0xd8, 0xff, 0xd9}, options.caps_override);
  const auto oversized = make_encoded_sample({0xff, 0xd8, 0x00, 0xff, 0xd9}, options.caps_override);
  Run run = graph.build(seed, limits);
  require_neat_error([&] { run.push("in", oversized); }, error_codes::kInputCapacity);
  require_neat_error([&] { run.try_push("in", oversized); }, error_codes::kInputCapacity);
  require(run.push("in", seed), "encoded input at capacity refused");
  require(run.pull(2000).has_value(), "encoded input did not reach output after refusal");
  run.stop();
}

void tensor_format_aliases() {
  const auto check = [](TensorDType dtype, const char* format, const char* alias) {
    auto tensor = make_float_tensor({1, 16, 16}, 0.25f);
    tensor.dtype = dtype;
    tensor.strides_bytes.clear();
    Sample plain = sample_from_tensors({tensor});
    plain.payload_tag = plain.format = format;
    Sample tagged = plain;
    tagged.payload_tag = tagged.format = alias;
    auto built = derive_sample_spec_or_throw(plain);
    built.format = format;
    auto other = built;
    other.format = alias;
    const auto validate = [&] {
      validate_built_tensor_input(tagged, built, {}, "Run::push");
      validate_built_tensor_input(plain, other, {}, "Run::push");
    };
    validate();
    tensor_admission_allocations = 0;
    count_tensor_admission_allocations = true;
    for (int i = 0; i < 100; ++i)
      validate();
    count_tensor_admission_allocations = false;
    require(tensor_admission_allocations == 0, "matching tensor format aliases allocated");
  };
  check(TensorDType::Int16, "INT16", "EVXX_INT16");
  check(TensorDType::Int32, "INT32", "EVXX_INT32");
  check(TensorDType::Float32, "FP32", "EVXX_FLOAT32");
  check(TensorDType::BFloat16, "BF16", "EVXX_BFLOAT16");
  check(TensorDType::Int8, "INT8", "EVXX_INT8");
}

void projected_tensor_admission() {
  const std::vector<std::int64_t> shape{8, 12, 3};
  auto bytes = Tensor::from_vector(std::vector<std::uint8_t>(8 * 12 * 3), shape, TensorMemory::CPU);
  bytes.layout = TensorLayout::HWC;
  const auto seed = sample_from_tensors({bytes});
  const auto built = derive_sample_spec_or_throw(seed);
  const auto validate = [&](const Sample& sample) {
    validate_built_tensor_input(sample, built, shape, "Run::try_push", "image");
  };
  validate(seed);
  require(built.tensor_envelope_transport,
          "tensor admission allocation probe requires the tensor envelope transport");
  Sample handbuilt_tensor_set;
  handbuilt_tensor_set.kind = SampleKind::TensorSet;
  handbuilt_tensor_set.tensors = {bytes};
  Sample handbuilt_tensor;
  handbuilt_tensor.kind = SampleKind::Tensor;
  handbuilt_tensor.tensor = bytes;
  auto tagged_tensor = handbuilt_tensor_set;
  tagged_tensor.format = "INT8";
  tagged_tensor.payload_tag = built.format;
  InputOptions fp32_input;
  fp32_input.payload_type = PayloadType::Tensor;
  fp32_input.format = FormatTag::FP32;
  Sample untagged;
  untagged.kind = SampleKind::Tensor;
  untagged.tensor = make_float_tensor({1, 16, 16}, 0.25f);
  const auto fp32_built = derive_sample_spec_or_throw(
      pipeline_internal::sample_from_tensors_for_input({*untagged.tensor}, fp32_input));
  require(fp32_built.format == "EVXX_FLOAT32", "expected the TensorList FP32 caps alias");
  // Warm each accepted hand-built representation before measuring so the
  // probe excludes any one-time runtime initialization.
  validate_built_tensor_input(handbuilt_tensor_set, built, shape, "Run::push");
  validate_built_tensor_input(handbuilt_tensor, built, shape, "Run::push");
  validate_built_tensor_input(tagged_tensor, built, shape, "Run::push");
  validate_built_tensor_input(untagged, fp32_built, {}, "Run::push");
  tensor_admission_allocations = 0;
  count_tensor_admission_allocations = true;
  for (int i = 0; i < 100; ++i) {
    validate_built_tensor_input(handbuilt_tensor_set, built, shape, "Run::push");
    validate_built_tensor_input(handbuilt_tensor, built, shape, "Run::push");
    validate_built_tensor_input(tagged_tensor, built, shape, "Run::push");
    validate_built_tensor_input(untagged, fp32_built, {}, "Run::push");
  }
  count_tensor_admission_allocations = false;
  require(tensor_admission_allocations == 0, "accepted hand-built tensor admission allocated");
  auto batch = bytes;
  batch.shape = {1, 8, 12, 3};
  batch.strides_bytes.clear();
  batch.layout = TensorLayout::Unknown;
  validate(sample_from_tensors({batch}));
  require_neat_error(
      [&] {
        validate(sample_from_tensors({make_color_tensor(12, 8, ImageSpec::PixelFormat::RGB)}));
      },
      error_codes::kInputShape, "received video/x-raw");
  const auto wrong =
      Tensor::from_vector(std::vector<std::int8_t>(8 * 12 * 3), shape, TensorMemory::CPU);
  require_neat_error([&] { validate(sample_from_tensors({wrong})); }, error_codes::kInputShape,
                     "Run::try_push input 'image'", "format (");
  auto changed = built;
  changed.tensor_envelope_transport = false;
  changed.caps_key = capkey_from_spec(changed);
  require_neat_error([&] { validate_built_tensor_input(seed, changed, shape, "Run::run"); },
                     error_codes::kInputShape, "tensor data (expected raw, received wrapped)");
  changed = built;
  changed.format = "MLA";
  require_neat_error([&] { validate_built_tensor_input(seed, changed, shape, "Run::push"); },
                     error_codes::kInputShape, "format (expected MLA");
}

void compare_tensor_admission_with_worker() {
  const std::vector<std::int64_t> projected{8, 12, 3};
  std::vector<Sample> samples;
  for (const auto layout : {TensorLayout::Unknown, TensorLayout::HWC, TensorLayout::CHW}) {
    for (const auto batch : {0, 1, 2}) {
      auto shape = projected;
      if (batch)
        shape.insert(shape.begin(), batch);
      auto tensor = make_float_tensor(shape, 0.25f);
      tensor.layout = layout;
      samples.push_back(sample_from_tensors({tensor}));
      if (batch) {
        tensor.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H,
                                 TensorAxisSemantic::W, TensorAxisSemantic::C};
        samples.push_back(sample_from_tensors({tensor}));
      }
    }
  }
  const auto jpeg =
      make_encoded_sample({0xff, 0xd8, 0xff, 0xd9}, "image/jpeg,width=(int)16,height=(int)16");
  const auto image = sample_from_tensors({make_color_tensor(12, 8, ImageSpec::PixelFormat::RGB)});
  for (const auto& model : {std::vector<std::int64_t>{}, projected}) {
    const auto worker = [&](const Sample& sample) {
      auto spec = derive_sample_spec_or_throw(
          pipeline_internal::canonicalize_tensor_transport_sample(sample));
      project_model_input_spec(spec, model);
      return spec;
    };
    // The input thread derives the spec and applies the stream's caps rule to it.
    const auto worker_accepts = [&](const SampleSpec& built, const Sample& sample) {
      InputStream::State stream;
      stream.current_key = built.caps_key;
      stream.current_tensor_spec = built;
      try {
        maybe_update_caps_for_spec(stream, worker(sample), "InputStream::try_push_message");
      } catch (const std::exception&) {
        return false;
      }
      return true;
    };
    for (const auto& seed : samples) {
      const auto built = worker(seed);
      for (const auto& input : samples) {
        auto formatted = input;
        formatted.format = built.format;
        auto tagged = formatted;
        tagged.format = "INT8";
        tagged.payload_tag = built.format;
        auto mistagged = input;
        mistagged.format = mistagged.payload_tag = "INT8";
        for (const auto* candidate :
             {&input, static_cast<const Sample*>(&formatted), static_cast<const Sample*>(&tagged),
              static_cast<const Sample*>(&mistagged), &jpeg, &image}) {
          bool accepted = true;
          try {
            validate_built_tensor_input(*candidate, built, model, "Run::push");
          } catch (const NeatError& e) {
            require(e.report().error_code == error_codes::kInputShape, "wrong admission error");
            accepted = false;
          }
          require(worker_accepts(built, *candidate) == accepted,
                  "tensor admission and worker disagree");
        }
      }
    }
  }
}

void unreadable_or_non_tensor_sample() {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::FP32;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.max_width = 64;
  options.max_height = 48;
  options.max_depth = 3;
  Graph graph;
  graph.add(nodes::Input(options));
  graph.add(nodes::Output(OutputOptions::EveryFrame(8)));
  RunOptions run_options;
  run_options.queue_depth = 1;
  run_options.overflow_policy = OverflowPolicy::KeepLatest;
  const Tensor seed = make_float_tensor({1, 48, 64, 3}, 0.5f);
  const Sample good = sample_from_tensors({seed});
  auto mistagged = good;
  mistagged.payload_tag = mistagged.format = "INT8";
  const auto jpeg =
      make_encoded_sample({0xff, 0xd8, 0xff, 0xd9}, "image/jpeg,width=(int)16,height=(int)16");
  const std::pair<const Sample*, const char*> refused[] = {
      {&mistagged, "tensor format INT8 does not match dtype FP32"},
      {&jpeg, "media type (expected application/vnd.simaai.tensor, received image/jpeg)"}};
  Run run = graph.build(TensorList{seed}, run_options);
  require(!run.run(good, 2000).empty(), "warm input did not run");
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  std::unique_lock gate(core->latency_mu);
  require(run.try_push(good), "gate input refused");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool parked = false;
  while (!parked && std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lock(core->pipeline.in_mu);
      parked = core->pipeline.in_queue.empty();
    }
    if (!parked)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(parked, "worker did not reach gate");
  require(run.try_push(good), "pending input refused");
  const auto enqueued = core->inputs_enqueued.load();
  const auto dropped = core->inputs_dropped.load();
  for (const auto& [bad, reason] : refused) {
    Sample batch;
    batch.push_back(good);
    batch.push_back(*bad);
    require_neat_error([&] { run.try_push(*bad); }, error_codes::kInputShape, reason);
    require_neat_error([&] { run.try_push(batch); }, error_codes::kInputShape, reason);
    // The queue is full, so an admitted blocking push would wait for the worker.
    require_neat_error([&] { run.push(*bad); }, error_codes::kInputShape, reason);
    require_neat_error([&] { run.push(batch); }, error_codes::kInputShape, reason);
  }
  require(core->inputs_enqueued.load() == enqueued && core->inputs_dropped.load() == dropped,
          "a refused sample was queued or evicted a queued sample");
  {
    std::lock_guard lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1, "pending work lost");
  }
  gate.unlock();
  require(!run.pull_tensors(2000).empty(), "gate output missing after refusal");
  require(!run.pull_tensors(2000).empty(), "pending output missing after refusal");
  for (const auto& [bad, reason] : refused) {
    Sample batch;
    batch.push_back(good);
    batch.push_back(*bad);
    require_neat_error([&] { run.run(*bad, 2000); }, error_codes::kInputShape, reason);
    require_neat_error([&] { run.run(batch, 2000); }, error_codes::kInputShape, reason);
  }
  require(core->inputs_enqueued.load() == enqueued && !core->stop_requested.load(),
          "a refused run() queued its input or stopped the Run");
  require(!run.run(good, 2000).empty(), "same Run did not run a valid sample after refusal");
  require(run.push(good) && !run.pull_tensors(2000).empty(),
          "same Run did not accept a valid push after refusal");
  run.stop();
}

void encoded_input_beside_tensor_input() {
  InputOptions tensor_options;
  tensor_options.payload_type = PayloadType::Tensor;
  tensor_options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  InputOptions jpeg_options;
  jpeg_options.payload_type = PayloadType::Encoded;
  jpeg_options.format = FormatTag::ENCODED;
  jpeg_options.caps_override = "image/jpeg,width=(int)16,height=(int)16,framerate=(fraction)30/1";
  jpeg_options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph app("encoded_input_beside_tensor_input");
  app.connect(nodes::Input("tensor", tensor_options), nodes::Output("tensor_out"));
  app.connect(nodes::Input("jpeg", jpeg_options), nodes::Output("jpeg_out"));
  Run run = app.build(RunOptions{});
  const auto tensor = TensorList{make_float_tensor({8, 12, 3}, 0.25f)};
  const auto jpeg = make_encoded_sample({0xff, 0xd8, 0xff, 0xd9}, jpeg_options.caps_override);
  Sample output;
  require(run.push("tensor", tensor), "tensor input refused its first tensor");
  require(run.pull("tensor_out", 2000, output) == PullStatus::Ok, "missing tensor output");
  require_neat_error([&] { run.push("tensor", jpeg); }, error_codes::kInputShape,
                     "Run::push input 'tensor': tensor input differs in media type",
                     "This input was built for tensors.");
  for (int i = 0; i < 2; ++i) {
    require(run.push("jpeg", jpeg), "encoded input refused a JPEG beside a tensor input");
    require(run.pull("jpeg_out", 2000, output) == PullStatus::Ok, "missing JPEG output");
  }
  require(run.push("tensor", tensor), "tensor input refused a valid tensor after a JPEG");
  require(run.pull("tensor_out", 2000, output) == PullStatus::Ok,
          "missing tensor output after a refused JPEG");
  run.stop();
}

void runner_tensor_shape() {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::FP32;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  options.max_width = 64;
  options.max_height = 48;
  options.max_depth = 3;
  Graph graph;
  graph.add(nodes::Input(options));
  graph.add(nodes::Output());
  const Tensor seed = make_float_tensor({1, 48, 64, 3}, 0.5f);
  const TensorList small{make_float_tensor({1, 24, 32, 3}, 0.25f)};
  Run run = graph.build(TensorList{seed});
  auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  Model::Runner runner(std::move(run));
  require(runner.run(TensorList{seed}, 2000).size() == 1, "warm run failed");
  const auto enqueued = core->inputs_enqueued.load();
  require_neat_error([&] { runner.run(small, 2000); }, error_codes::kInputShape,
                     "tensor input differs in shape");
  require_neat_error([&] { runner.push(small); }, error_codes::kInputShape);
  const auto ints = Tensor::from_vector(std::vector<std::int32_t>(48 * 64 * 3), {1, 48, 64, 3},
                                        TensorMemory::CPU);
  require_neat_error([&] { runner.push(TensorList{ints}); }, error_codes::kInputShape);
  require_neat_error([&] { runner.try_push(small); }, error_codes::kInputShape);
  require_neat_error([&] { runner.try_push(sample_from_tensors(small)); },
                     error_codes::kInputShape);
  Sample batch;
  batch.push_back(sample_from_tensors(TensorList{make_float_tensor({1, 48, 64, 3}, 0.125f)}));
  batch.push_back(sample_from_tensors(small));
  require_neat_error([&] { runner.run(batch, 2000); }, error_codes::kInputShape);
  require_neat_error([&] { runner.push(batch); }, error_codes::kInputShape);
  require_neat_error([&] { runner.try_push(batch); }, error_codes::kInputShape);
  // A batch sample over the declared capacity keeps the code a single push gives.
  const TensorList wide{make_float_tensor({1, 48, 96, 3}, 0.25f)};
  Sample wide_batch;
  wide_batch.push_back(sample_from_tensors(TensorList{make_float_tensor({1, 48, 64, 3}, 0.125f)}));
  wide_batch.push_back(sample_from_tensors(wide));
  require_neat_error([&] { runner.push(wide); }, error_codes::kInputCapacity);
  require_neat_error([&] { runner.push(wide_batch); }, error_codes::kInputCapacity);
  require(core->inputs_enqueued.load() == enqueued && !core->stop_requested.load(),
          "a refused tensor shape was queued or stopped the Runner");
  const Tensor valid = make_float_tensor({1, 48, 64, 3}, 0.75f);
  const TensorList output = runner.run(TensorList{valid}, 2000);
  require(output.size() == 1 &&
              output.front().copy_dense_bytes_tight() == valid.copy_dense_bytes_tight(),
          "valid input did not run after a refused tensor shape");
  runner.close();
}

void named_input_tensor_shape() {
  InputOptions options;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input("in", options));
  graph.add(nodes::Output());
  Run run = graph.build(TensorList{make_float_tensor({1, 48, 64, 3}, 0.5f)});
  const Tensor small = make_float_tensor({1, 24, 32, 3}, 0.25f);
  const Tensor ints = Tensor::from_vector(std::vector<std::int32_t>(48 * 64 * 3, 1), {1, 48, 64, 3},
                                          TensorMemory::CPU);
  for (const Tensor& bad : {small, ints}) {
    require_neat_error([&] { run.push(TensorList{bad}); }, error_codes::kInputShape,
                       "tensor input differs in");
    require_neat_error([&] { run.try_push("in", TensorList{bad}); }, error_codes::kInputShape,
                       "Run::try_push input 'in'");
    require_neat_error([&] { run.run(TensorList{bad}, 2000); }, error_codes::kInputShape,
                       "Run::run");
  }
  const Tensor valid = make_float_tensor({1, 48, 64, 3}, 0.75f);
  const auto core = run_internal::core(run);
  const auto enqueued = core->inputs_enqueued.load();
  Sample batch;
  batch.push_back(sample_from_tensors({valid}));
  batch.push_back(sample_from_tensors({small}));
  require_neat_error([&] { run.push("in", batch); }, error_codes::kInputShape,
                     "Run::push input 'in'");
  require(core->inputs_enqueued.load() == enqueued, "graph queued part of a refused batch");
  require(run.push(TensorList{valid}), "Run refused a valid tensor after a shape rejection");
  const TensorList output = run.pull_tensors(2000);
  require(output.size() == 1 &&
              output.front().copy_dense_bytes_tight() == valid.copy_dense_bytes_tight(),
          "valid tensor did not round-trip after a shape rejection");
  const TensorList ran = run.run(TensorList{valid}, 2000);
  require(ran.size() == 1 && ran.front().copy_dense_bytes_tight() == valid.copy_dense_bytes_tight(),
          "valid run did not return its tensor after a shape rejection");
  run.stop();
}

void named_multi_input_tensor_shapes() {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  Graph app("named_multi_input_tensor_shapes");
  app.connect(nodes::Input("left", options), nodes::Output("left_out"));
  app.connect(nodes::Input("right", options), nodes::Output("right_out"));
  Run run = app.build(RunOptions{});

  const Tensor left_seed = make_float_tensor({8, 12, 3}, 0.25f);
  const Tensor right_seed = make_float_tensor({6, 10, 3}, 0.5f);
  require(run.push("left", TensorList{left_seed}), "left endpoint refused its initial tensor");
  require(run.push("right", TensorList{right_seed}), "right endpoint refused its initial tensor");
  Sample output;
  require(run.pull("left_out", 2000, output) == PullStatus::Ok, "missing left seed output");
  require(run.pull("right_out", 2000, output) == PullStatus::Ok, "missing right seed output");
  const Tensor left_mismatch = make_float_tensor({7, 12, 3}, 0.75f);
  const Tensor right_mismatch = make_float_tensor({6, 9, 3}, 0.75f);
  require_neat_error([&] { run.push("left", TensorList{left_mismatch}); }, error_codes::kInputShape,
                     "Run::push input 'left'", "shape");
  require_neat_error([&] { run.push("right", TensorList{right_mismatch}); },
                     error_codes::kInputShape, "Run::push input 'right'", "shape");
  run.stop();
}

void queued_copy_without_batch_axis() {
  InputOptions options;
  options.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  const auto build = [&](const RunOptions& run_options, bool named = false) {
    Tensor seed = make_float_tensor({48, 64, 3}, 0.5f);
    seed.layout = TensorLayout::HWC;
    Graph graph;
    if (named)
      graph.add(nodes::Input("in", options));
    else
      graph.add(nodes::Input(options));
    graph.add(nodes::Output());
    return graph.build(TensorList{seed}, run_options);
  };
  RunOptions producer_options;
  producer_options.output_memory = OutputMemory::ZeroCopy;
  Run producer = build(producer_options);
  Tensor value = make_float_tensor({48, 64, 3}, 0.75f);
  value.layout = TensorLayout::HWC;
  require(producer.push(TensorList{value}), "producer refused its input");
  TensorList pulled = producer.pull_tensors(2000);
  require(pulled.size() == 1 && pulled.front().storage &&
              pulled.front().storage->kind == StorageKind::GstSample,
          "producer did not return a zero-copy tensor");
  // copy_input clones this tensor in the queue, and the clone loses the batch axis.
  Tensor batched = pulled.front();
  batched.shape = {1, 48, 64, 3};
  batched.strides_bytes.clear();
  batched.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W,
                            TensorAxisSemantic::C};
  const auto built = derive_sample_spec_or_throw(sample_from_tensors({value}));
  for (const bool copy_input : {false, true}) {
    const auto original = sample_from_tensors({batched});
    auto queued = original;
    if (copy_input)
      run_internal::force_copy_sample_if_zero_copy(queued, false);
    const auto received = derive_sample_spec_or_throw(queued);
    const bool matches =
        tensor_spec_matches(built, received) && built.caps_key == received.caps_key;
    bool accepted = true;
    try {
      validate_built_tensor_input(original, built, {}, "Run::push", {}, copy_input);
    } catch (const NeatError& e) {
      require(e.report().error_code == error_codes::kInputShape, "wrong copied tensor error");
      accepted = false;
    }
    require(matches == accepted, "GstSample admission and queued tensor disagree");
  }
  auto pressure_copy = sample_from_tensors({batched});
  run_internal::force_copy_sample_if_zero_copy(pressure_copy, true);
  require(pressure_copy.tensors.front().axis_semantics == batched.axis_semantics,
          "queue pressure changed the admitted tensor shape");
  const auto bundle = make_bundle_sample({sample_from_tensors({batched})});
  const auto batch = make_bundle_sample({bundle});
  Sample single;
  single.kind = SampleKind::Tensor;
  single.tensor = batched;
  const auto mixed = make_bundle_sample({bundle, make_bundle_sample({single})});
  for (const bool named : {false, true}) {
    Run direct = build(RunOptions{}, named);
    require_neat_error([&] { direct.push(TensorList{batched}); }, error_codes::kInputShape,
                       "received 1,48,64,3");
    require_neat_error([&] { direct.try_push(batch); }, error_codes::kInputShape,
                       "received 1,48,64,3");
    direct.stop();
    RunOptions consumer_options;
    consumer_options.advanced.copy_input = true;
    Run consumer = build(consumer_options, named);
    require(consumer.push(TensorList{batched}), "Run refused a tensor its queued copy matches");
    const TensorList output = consumer.pull_tensors(2000);
    require(output.size() == 1 &&
                output.front().copy_dense_bytes_tight() == value.copy_dense_bytes_tight(),
            "tensor with a batch axis did not round-trip through the queued copy");
    // Graph handoff turns single Tensor fields into TensorSets before the queue copy.
    const auto& accepted = named ? mixed : batch;
    require(consumer.push(accepted), "Run refused a copied Bundle");
    for (std::size_t i = 0; i < accepted.size(); ++i) {
      const auto result = consumer.pull_tensors(2000);
      require(result.size() == 1 &&
                  result.front().copy_dense_bytes_tight() == value.copy_dense_bytes_tight(),
              "queued Bundle did not round-trip its copied tensor");
    }
    if (!named) {
      // The linear queue leaves single Tensor fields alone, even inside a Bundle.
      const auto core = run_internal::core(consumer);
      const auto before = core->inputs_enqueued.load();
      require_neat_error([&] { consumer.try_push(mixed); }, error_codes::kInputShape,
                         "received 1,48,64,3");
      require(core->inputs_enqueued == before, "partially queued a mismatched Bundle batch");
    }
    consumer.stop();
  }
  producer.stop();
}

} // namespace
RUN_TEST("unit_input_metadata_admission_test", ([] {
           queue_contract();
           aggregate_queue_contract();
           named_input_seed_capacity();
           named_input_closed_capacity();
           named_encoded_capacity();
           tensor_format_aliases();
           projected_tensor_admission();
           compare_tensor_admission_with_worker();
           unreadable_or_non_tensor_sample();
           encoded_input_beside_tensor_input();
           runner_tensor_shape();
           named_input_tensor_shape();
           named_multi_input_tensor_shapes();
           queued_copy_without_batch_axis();
         }));
