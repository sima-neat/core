#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/NeatError.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "nodes/io/Input.h"
#include "nodes/common/Output.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/TensorAdapters.h"
#include "pipeline/internal/SampleUtil.h"
#include "dmabuf_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include <opencv2/core.hpp>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#include "support/legacy_input_memory_policy.h"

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
// The input worker has taken every queued frame and waits for the test's latency_mu.
bool worker_parks(runtime::RunCore& core) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lock(core.pipeline.in_mu);
      if (core.pipeline.in_queue.empty())
        return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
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
  require(worker_parks(*core), "worker did not reach gate");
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
  require(worker_parks(*core), "mixed worker did not reach gate");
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
  options.memory_policy = InputMemoryPolicy::SystemMemory;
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
  options.memory_policy = InputMemoryPolicy::SystemMemory;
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

// Device frame for metadata and queue checks: nothing may map its payload.
Tensor device_image() {
  std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> buffer(
      sima_test::make_bookkeeping_dmabuf(64 * 48 * 3), gst_buffer_unref);
  std::unique_ptr<GstCaps, decltype(&gst_caps_unref)> caps(
      gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "width", G_TYPE_INT, 64,
                          "height", G_TYPE_INT, 48, nullptr),
      gst_caps_unref);
  std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(
      gst_sample_new(buffer.get(), caps.get(), nullptr, nullptr), gst_sample_unref);
  return from_gst_sample(sample.get());
}

InputOptions device_only_input() {
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::RGB;
  options.memory_policy = sima_test::legacy_input_policy::Cma;
  return options;
}

void rejects_cpu_storage(const std::function<void()>& push, bool copy_input) {
  try {
    push();
  } catch (const NeatError& error) {
    const std::string& note = error.report().repro_note;
    require(error.report().error_code == error_codes::kRuntimePush,
            "a storage refusal must be a runtime.push error");
    require_contains(note, "CPU-backed Tensor", "refusal must name the pushed storage");
    require_contains(note, "InputMemoryPolicy::Ev74", "refusal must name the C++ policy");
    require_contains(note, "InputMemoryPolicy.Ev74", "refusal must name the Python policy");
    require_contains(
        note, std::string("RunOptions.advanced.copy_input=") + (copy_input ? "true" : "false"),
        "refusal must name the copy setting");
    require_contains(note, "tensor.dsp()", "refusal must explain the transfer");
    return;
  }
  throw std::runtime_error("a device-only input accepted a CPU Tensor");
}

// A device-only input refuses a CPU Tensor in push() itself and keeps the Run usable.
void device_input_refuses_cpu_storage(bool named, bool copy_input) {
  Graph graph;
  graph.add(named ? nodes::Input("in", device_only_input()) : nodes::Input(device_only_input()));
  graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
  RunOptions run_options;
  run_options.advanced.copy_input = copy_input;
  run_options.startup_preflight = false;
  const TensorList cpu{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x21)};
  const TensorList device{device_image()};
  Run run = graph.build(device, run_options);
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  const auto refuse_every_form = [&] {
    const auto enqueued = core->inputs_enqueued.load();
    const auto sequence = core->next_public_graph_input_seq.load();
    rejects_cpu_storage([&] { run.push(cpu); }, copy_input);
    rejects_cpu_storage([&] { run.try_push(cpu); }, copy_input);
    rejects_cpu_storage([&] { run.push(Sample{sample_from_tensors(cpu)}); }, copy_input);
    rejects_cpu_storage([&] { run.try_push(Sample{sample_from_tensors(cpu)}); }, copy_input);
    if (named) {
      // The valid first frame of a refused batch is not queued either.
      rejects_cpu_storage(
          [&] {
            run.push(make_bundle_sample({sample_from_tensors(device), sample_from_tensors(cpu)}));
          },
          copy_input);
    }
    require(core->inputs_enqueued.load() == enqueued && core->inputs_dropped.load() == 0 &&
                core->next_public_graph_input_seq.load() == sequence,
            "a refused frame changed queue accounting");
    require(!core->stop_requested.load() && run.last_error().empty(),
            "a refused frame changed the Run's terminal state");
  };
  refuse_every_form();
  // The bookkeeping frame has no mappable payload, so only the zero-copy route can deliver it.
  if (!copy_input) {
    for (int i = 0; i < 2; ++i) {
      require(run.push(device), "a device frame was refused after a CPU refusal");
      require(run.pull_tensors(2000).size() == 1, "a device frame was not delivered");
      refuse_every_form();
    }
  }
  if (named) {
    run.close_input();
    require(!run.push(cpu), "a closed input must report the closed state first");
  }
  run.stop();
}

// The refusal runs before overflow handling: it neither evicts nor counts a pending frame.
void device_input_refusal_keeps_pending_frame() {
  Graph graph;
  graph.add(nodes::Input(device_only_input()));
  graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
  RunOptions run_options;
  run_options.queue_depth = 1;
  run_options.overflow_policy = OverflowPolicy::KeepLatest;
  const TensorList device{device_image()};
  Run run = graph.build(device, run_options);
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));
  std::unique_lock gate(core->latency_mu);
  require(run.try_push(device), "gate frame refused");
  require(worker_parks(*core), "device worker did not reach gate");
  require(run.try_push(device), "pending frame refused");
  const TensorList cpu{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x21)};
  rejects_cpu_storage([&] { run.try_push(cpu); }, false);
  {
    std::lock_guard lock(core->pipeline.in_mu);
    require(core->pipeline.in_queue.size() == 1 && core->inputs_dropped.load() == 0,
            "a refused frame evicted pending work");
  }
  gate.unlock();
  require(run.pull_tensors(2000).size() == 1 && run.pull_tensors(2000).size() == 1,
          "a refused frame cost an accepted one");
  run.stop();
}

// A forced copy of a tensor envelope lands in system memory, which a device-only input refuses.
void device_input_refuses_copied_envelope(bool named) {
  auto options = device_only_input();
  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::UINT8;
  Graph graph;
  graph.add(named ? nodes::Input("in", options) : nodes::Input(options));
  graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
  RunOptions run_options;
  run_options.advanced.copy_input = true;
  run_options.startup_preflight = false;
  Tensor tensor = device_image();
  tensor.semantic.image.reset();
  const TensorList envelope{tensor};
  Run run = graph.build(envelope, run_options);
  for (const bool block : {true, false}) {
    try {
      (void)(block ? run.push(envelope) : run.try_push(envelope));
      throw std::runtime_error("a device-only input accepted a copied tensor envelope");
    } catch (const NeatError& error) {
      const std::string& note = error.report().repro_note;
      require(error.report().error_code == error_codes::kRuntimePush, "wrong refusal code");
      require_contains(note, "system memory", "refusal must explain where the copy lands");
      require_contains(note, "InputMemoryPolicy::Ev74", "refusal must name the policy");
      require_contains(note, "RunOptions.advanced.copy_input", "refusal must name the setting");
      require(note.find("CPU-backed") == std::string::npos,
              "a device Tensor must not be reported as CPU-backed");
    }
  }
  require(run.last_error().empty(), "a refused envelope changed the Run's terminal state");
  run.stop();
}

// Admission inspects the memory each Tensor selects, in every member of the pushed Sample, and
// leaves the cases it cannot decide to the stream.
void device_input_checks_every_selected_memory() {
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(4);
  gst_buffer_append_memory(buffer, gst_allocator_alloc(nullptr, 4, nullptr));
  GstSample* carrier = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  gst_buffer_unref(buffer);
  Tensor view;
  view.storage = pipeline_internal::make_gst_sample_storage(carrier);
  gst_sample_unref(carrier);
  view.dtype = TensorDType::UInt8;
  view.shape = {4};
  Tensor device = view;
  device.route.memory_index = 0;
  Tensor cpu = view;
  cpu.route.memory_index = 1;
  Tensor h264 = Tensor::from_vector(std::vector<std::uint8_t>(4, 1), {4}, TensorMemory::CPU);
  h264.semantic.encoded = EncodedSpec{EncodedSpec::Codec::H264};
  Sample encoded = make_tensor_sample("in", h264);
  encoded.caps_string = "video/x-h264,stream-format=byte-stream,alignment=au";
  Sample mixed = sample_from_tensors({cpu, h264});
  mixed.caps_string = encoded.caps_string;
  Sample inherited;
  inherited.kind = SampleKind::Tensor;
  inherited.tensor = view;
  inherited.memory_index = 1;
  struct Case {
    const char* label;
    Sample sample;
    bool accepted;
    bool accepted_with_copy;
  };
  const Case cases[] = {
      {"selected DMA view", sample_from_tensors({device}), true, false},
      {"selected CPU view", sample_from_tensors({cpu}), false, false},
      {"later CPU member", sample_from_tensors({device, cpu}), false, false},
      {"nested CPU member",
       make_bundle_sample(
           {make_bundle_sample({sample_from_tensors({device}), sample_from_tensors({cpu})})}),
       false, false},
      {"inherited CPU index", inherited, true, true},
      {"encoded CPU payload", encoded, true, true},
      {"envelope with an encoded member", mixed, true, true},
  };
  for (const auto& test : cases) {
    for (const bool copy_input : {false, true}) {
      auto core = std::make_shared<runtime::RunCore>();
      core->pipeline.supports_push = true;
      core->opt.queue_depth = 4;
      core->opt.advanced.copy_input = copy_input;
      core->pipeline.stream_opt.require_device_visible_input = true;
      const bool accepted = copy_input ? test.accepted_with_copy : test.accepted;
      if (accepted) {
        require(core->push_samples(test.sample, false),
                std::string(test.label) + " must be admitted");
      } else {
        require_neat_error([&] { core->push_samples(test.sample, false); },
                           error_codes::kRuntimePush);
      }
      require(core->pipeline.in_queue.size() == (accepted ? 1U : 0U),
              std::string(test.label) + " changed the queue unexpectedly");
    }
  }
}

// Compressed data is exempt from the device requirement, so copy_input must still copy it inside
// push(): the caller may recycle the buffer as soon as push() returns.
void device_input_snapshots_encoded_payload() {
  const std::string caps = "video/x-h264,stream-format=byte-stream,alignment=au";
  const std::vector<std::uint8_t> bytes{0, 0, 1, 0x67};
  auto options = device_only_input();
  options.payload_type = PayloadType::Encoded;
  options.format = FormatTag::Auto;
  options.caps_override = caps;
  Graph graph;
  graph.add(nodes::Input(options));
  graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
  RunOptions run_options;
  run_options.advanced.copy_input = true;
  run_options.startup_preflight = false;
  Run run = graph.build(make_encoded_sample(bytes, caps), run_options);
  const auto core = std::const_pointer_cast<runtime::RunCore>(run_internal::core(run));

  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, bytes.size(), nullptr);
  gst_buffer_fill(buffer, 0, bytes.data(), bytes.size());
  GstMemory* memory = gst_buffer_peek_memory(buffer, 0);
  GstSample* carrier = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  gst_buffer_unref(buffer);
  Sample sample = make_encoded_sample(bytes, caps);
  sample.tensors.front().storage = pipeline_internal::make_gst_sample_storage(carrier);
  gst_sample_unref(carrier);

  // Hold the worker so that the caller always recycles the buffer before the stream reads it.
  std::unique_lock gate(core->latency_mu);
  require(run.push(sample), "compressed data was refused");
  GstMapInfo map{};
  require(gst_memory_map(memory, &map, GST_MAP_READ), "map the caller's buffer");
  std::memset(map.data, 0xEE, map.size);
  gst_memory_unmap(memory, &map);
  gate.unlock();
  const auto output = run.pull(2000);
  require(output.has_value(), "compressed data was not delivered");
  const Mapping delivered = output->tensors.front().map(MapMode::Read);
  require(delivered.size_bytes == bytes.size() &&
              std::memcmp(delivered.data, bytes.data(), bytes.size()) == 0,
          "copy_input must copy compressed data before push() returns");
  run.stop();
}

class DeviceOnlyStage final : public Node {
public:
  std::string kind() const override {
    return "CastTess";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Dynamic;
  }
  std::string backend_fragment(int node_index) const override {
    return "identity name=n" + std::to_string(node_index) + "_device_stage";
  }
  std::vector<std::string> element_names(int node_index) const override {
    return {"n" + std::to_string(node_index) + "_device_stage"};
  }
};

// A requirement inferred from the next node is checked by the built stream. Its refusal reaches
// the caller with the original error code and advice, not as a generic push failure.
void inferred_device_input_keeps_refusal_detail() {
  auto options = device_only_input();
  options.memory_policy = InputMemoryPolicy::Auto;
  Graph graph;
  graph.add(nodes::Input("in", options));
  graph.add(std::make_shared<DeviceOnlyStage>());
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(4)));
  Run run = graph.build(RunOptions{});
  const TensorList cpu{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x21)};
  try {
    require(run.push(cpu), "an inferred requirement must not refuse before the stream is built");
    (void)run.pull_tensors(5000);
    throw std::runtime_error("an inferred device-only input delivered a CPU Tensor");
  } catch (const NeatError& error) {
    require(error.report().error_code == error_codes::kRuntimePush,
            "the stream's refusal code was replaced: " + std::string(error.what()));
    require_contains(error.report().repro_note, "CPU-backed Tensor",
                     "the stream's refusal detail was replaced");
    require_contains(error.report().repro_note, "tensor.dsp()", "the stream's advice was lost");
    require(error.report().repro_note.find("InputMemoryPolicy") == std::string::npos,
            "the refusal must not name a policy the caller did not set");
  }
  run.stop();
}

} // namespace
RUN_TEST("unit_input_metadata_admission_test", ([] {
           queue_contract();
           aggregate_queue_contract();
           named_input_seed_capacity();
           named_input_closed_capacity();
           for (const bool named : {true, false}) {
             for (const bool copy_input : {false, true})
               device_input_refuses_cpu_storage(named, copy_input);
             device_input_refuses_copied_envelope(named);
           }
           device_input_refusal_keeps_pending_frame();
           device_input_checks_every_selected_memory();
           device_input_snapshots_encoded_payload();
           inferred_device_input_keeps_refusal_detail();
         }));
