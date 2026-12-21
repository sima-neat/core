#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/sima/InternalEdgeContractResolver.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/runtime/RunInternal.h"
#include "graph/GraphBuild.h"
#include "graph/internal/GraphRunState.h"
#include "graph/nodes/FanOut.h"
#include "graph/StageExecutor.h"
#include "graph/nodes/StageNode.h"
#include "graph/nodes/JoinBundle.h"
#include "dmabuf_test_utils.h"
#include "owned_output_test_utils.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/Graph.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/TensorAdapters.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/EdgeRouter.h"
#include "pipeline/runtime/RunCore.h"
#include "test_main.h"
#include "test_utils.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/common/Caps.h"
#include "graphs/Fragments.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/HttpSource.h"
#include "nodes/io/Input.h"
#include "support/legacy_input_memory_policy.h"

#include <gst/gst.h>
#include <simaai/scheduler/client/frame_layout.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <cstring>
#include <future>
#include <initializer_list>
#include <iostream>
#include <latch>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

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

std::shared_ptr<simaai::neat::runtime::RunCore>
make_balanced_zero_copy_core(bool public_output_contract) {
  simaai::neat::RunOptions opt;
  opt.preset = simaai::neat::RunPreset::Balanced;
  opt.output_memory = simaai::neat::OutputMemory::ZeroCopy;

  simaai::neat::InputStreamOptions stream_opt;
  stream_opt.copy_output = false;
  stream_opt.public_output_contract = public_output_contract;

  return simaai::neat::runtime::RunCore::start_single_pipeline(
      simaai::neat::InputStream{}, opt, stream_opt, simaai::neat::RunMode::Async);
}

simaai::neat::Sample sample_from_buffer(GstBuffer* buffer) {
  require(buffer != nullptr, "test GstBuffer allocation should succeed");
  GstSample* sample = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  require(sample != nullptr, "test GstSample allocation should succeed");
  simaai::neat::Tensor tensor;
  tensor.storage = simaai::neat::pipeline_internal::make_gst_sample_storage(sample);
  gst_sample_unref(sample);
  tensor.dtype = simaai::neat::TensorDType::UInt8;
  tensor.shape = {static_cast<std::int64_t>(gst_buffer_get_size(buffer))};
  tensor.read_only = true;

  simaai::neat::Sample out;
  out.kind = simaai::neat::SampleKind::TensorSet;
  out.tensors.push_back(std::move(tensor));
  return out;
}

simaai::neat::Sample make_legacy_device_gst_sample(int id) {
  gst_init(nullptr, nullptr);
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 1, nullptr);
  auto sample = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  sample.frame_id = id;
  sample.tensors.front().device.type = simaai::neat::DeviceType::DSP;
  sample.tensors.front().storage->device.type = simaai::neat::DeviceType::DSP;
  return sample;
}

class ScopedEnv {
public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prior = std::getenv(name)) {
      prior_ = std::string(prior);
    }
    if (value) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (prior_) {
      setenv(name_.c_str(), prior_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

private:
  std::string name_;
  std::optional<std::string> prior_;
};

void set_retention_layout(simaai::neat::pipeline_internal::sima::StageStaticSpec& stage,
                          simaai::scheduler::client::FrameOwnership ownership,
                          simaai::scheduler::client::AllocationPolicy policy =
                              simaai::scheduler::client::AllocationPolicy::RequireCma) {
  auto layout = std::make_shared<simaai::scheduler::client::FrameLayout>();
  layout->ownership = ownership;
  layout->allocations.push_back({4096U, 0U, policy});
  stage.frame_layout = std::move(layout);
}

// Six logical edges are six regions of one retained native frame, not six
// independently budgeted output carriers. Names deliberately do not identify
// the allocation role; the container node name is not needed by this policy.
simaai::neat::BuildResult make_retention_build() {
  using namespace simaai::neat;
  namespace sima = pipeline_internal::sima;
  BuildResult build;
  build.appsink_name = "mysink";
  build.pipeline_string = "appsrc name=input ! neatkernelrunner name=actual_preproc ! "
                          "neatprocessmla name=actual_mla num-buffers=1 multi-pipeline=false ! "
                          "neatkernelrunner name=actual_detess ! "
                          "identity name=adapter ! queue max-size-buffers=1 ! appsink name=mysink";
  build.prepared_manifest.emplace();
  for (int i = 0; i < 3; ++i) {
    sima::StageStaticSpec stage;
    stage.element_name = i == 0 ? "actual_preproc" : i == 1 ? "actual_mla" : "actual_detess";
    stage.logical_stage_id = "logical_" + std::to_string(i);
    stage.plugin_kind = i == 1 ? "neatprocessmla" : "neatprocesscvu";
    set_retention_layout(stage, i == 0 ? simaai::scheduler::client::FrameOwnership::Allocate
                                       : simaai::scheduler::client::FrameOwnership::ReuseInput);
    for (int head = 0; head < 6; ++head) {
      sima::PhysicalBufferStaticSpec physical;
      physical.physical_index = head;
      physical.size_bytes = 64U;
      stage.physical_outputs.push_back(physical);
      sima::LogicalTensorStaticSpec output;
      output.logical_index = head;
      output.physical_index = head;
      output.size_bytes = 64U;
      stage.logical_outputs.push_back(output);
      if (i > 0) {
        stage.physical_inputs.push_back(physical);
        sima::LogicalInputStaticSpec input;
        input.logical_index = head;
        input.physical_index = head;
        stage.logical_inputs.push_back(input);
        sima::InputBindingStaticSpec binding;
        binding.sink_pad_index = 0;
        binding.local_logical_input_index = head;
        binding.src_stage_index = i - 1;
        binding.src_stage_id = "logical_" + std::to_string(i - 1);
        binding.src_logical_output_index = head;
        binding.src_physical_output_index = head;
        stage.input_bindings.push_back(binding);
      }
    }
    build.prepared_manifest->stages.push_back(std::move(stage));
  }
  return build;
}

// Match the selector-free compiler projection: one preproc handoff, six MLA
// logical heads over physical parent zero, then six independently named CVU
// regions. Local source physical ordinals are not global producer identities.
simaai::neat::BuildResult make_value_bound_retention_build() {
  auto build = make_retention_build();
  auto& stages = build.prepared_manifest->stages;
  auto& preproc = stages[0];
  preproc.logical_outputs.resize(1U);
  preproc.physical_outputs.resize(1U);
  preproc.logical_outputs[0].logical_name = "output_tessellated_image";
  preproc.logical_outputs[0].segment_name = "tessellate_quantize_0/transform";
  preproc.logical_outputs[0].shape = {1, 640, 640, 3};
  auto& mla = stages[1];
  mla.logical_inputs.resize(1U);
  mla.physical_inputs.resize(1U);
  mla.input_bindings.resize(1U);
  mla.logical_inputs[0].shape = {640, 640, 3};
  mla.physical_outputs.resize(1U);
  mla.physical_outputs[0].segment_name = "MLA_0";
  mla.physical_outputs[0].size_bytes = 6U * 64U;
  for (std::size_t head = 0; head < mla.logical_outputs.size(); ++head) {
    auto& output = mla.logical_outputs[head];
    output.logical_name = "MLA_0_ofm_unpack_transform_" + std::to_string(head);
    output.backend_name = output.logical_name;
    output.segment_name = "MLA_0";
    output.physical_index = 0;
    output.byte_offset = head * 64U;
    auto& binding = stages[2].input_bindings[head];
    binding.cm_input_name = output.logical_name;
    binding.source_segment_name = "value_" + std::to_string(head + 4U);
  }
  mla.input_bindings[0].cm_input_name = preproc.logical_outputs[0].segment_name;
  mla.input_bindings[0].source_segment_name = preproc.logical_outputs[0].segment_name;
  for (auto& stage : stages) {
    for (auto& binding : stage.input_bindings) {
      binding.src_stage_index = -1;
      binding.src_stage_id.clear();
    }
  }
  return build;
}

void require_native_retention_pool_policy() {
  using namespace simaai::neat;
  namespace sima = pipeline_internal::sima;
  namespace client = simaai::scheduler::client;
  const auto check = [](const BuildResult& build, const std::string& pipeline,
                        const std::string& owner, int depth = 1, int floor = 2) {
    std::size_t floors = 0U;
    bool runtime_owner = false;
    for (const auto& element : sima::parse_pipeline_elements(pipeline)) {
      if (element.plugin == "neatkernelrunner") {
        require(element.fragment.find("num-buffers=") == std::string::npos &&
                    element.fragment.find("output-pool-min-buffers=") == std::string::npos,
                "Runtime pool budgets must not become unsupported element properties");
        runtime_owner = runtime_owner || element.element_name == owner;
      }
      if (element.plugin == "neatprocessmla") {
        require(element.fragment.find("num-buffers=" + std::to_string(depth)) != std::string::npos,
                "retention storage must not change execution depth or trigger sync prefill");
      }
      if (element.fragment.find("output-pool-min-buffers=") != std::string::npos) {
        ++floors;
        require(element.element_name == owner &&
                    element.fragment.find("output-pool-min-buffers=" + std::to_string(floor)) !=
                        std::string::npos,
                "only the exact typed Allocate owner should receive a pool-only floor");
      }
    }
    require(floors == (owner.empty() || runtime_owner ? 0U : 1U),
            "one cached carrier must be budgeted only once");
    if (runtime_owner) {
      require(build.kernel_runner_output_pool_capacity == static_cast<std::size_t>(floor),
              "exact Runtime Allocate owner must retain its typed pool floor");
    }
    require(pipeline.find("max-size-buffers=1") != std::string::npos,
            "retention policy must preserve the serial queue limit");
  };
  const auto reject = [](BuildResult& build, const std::string& reason) {
    bool failed = false;
    try {
      (void)session_build_clamp_sync_build_result(build, 1);
    } catch (const std::exception& error) {
      failed = std::string(error.what()).find(reason) != std::string::npos;
    }
    require(failed, "ambiguous native carrier ownership must fail with an actionable diagnostic");
  };

  auto value_bound = make_value_bound_retention_build();
  check(value_bound, session_build_clamp_sync_build_result(value_bound, -1), "actual_preproc");
  auto mixed = make_value_bound_retention_build();
  auto& mixed_stage = mixed.prepared_manifest->stages.back();
  auto external_physical = mixed_stage.physical_inputs.front();
  external_physical.physical_index = 6;
  external_physical.address_source = sima::PhysicalAddressSource::RuntimePhysicalBinding;
  mixed_stage.physical_inputs.push_back(external_physical);
  auto external_logical = mixed_stage.logical_inputs.front();
  external_logical.logical_index = 6;
  external_logical.physical_index = 6;
  mixed_stage.logical_inputs.push_back(external_logical);
  auto external_binding = mixed_stage.input_bindings.front();
  external_binding.local_logical_input_index = 6;
  external_binding.sink_pad_index = 1;
  external_binding.cm_input_name = "external_tensor";
  external_binding.source_segment_name = "external_tensor";
  mixed_stage.input_bindings.push_back(external_binding);
  check(mixed, session_build_clamp_sync_build_result(mixed, -1), "actual_preproc");
  auto caps_bound = make_value_bound_retention_build();
  caps_bound.pipeline_string.insert(caps_bound.pipeline_string.find("identity name=adapter"),
                                    "video/x-raw(memory:DMABuf),format=(string)BGR ! ");
  check(caps_bound, session_build_clamp_sync_build_result(caps_bound, -1), "actual_preproc");
  std::string edge_error;
  const auto edges = sima::edgecontract::resolve_consumer_edge_contracts_exact(
      *value_bound.prepared_manifest, 2U, &edge_error);
  require(edge_error.empty() && edges.size() == 6U,
          "authored head identities must resolve six selector-free packed-parent edges");
  for (std::size_t head = 0; head < edges.size(); ++head) {
    require(
        edges[head].producer_stage_index == 1U &&
            edges[head].producer_logical_output->logical_index == static_cast<int>(head) &&
            edges[head].producer_physical_output->physical_index == 0 &&
            edges[head].binding == &value_bound.prepared_manifest->stages[2].input_bindings[head],
        "exact producer resolution must preserve each logical head, backing parent and binding");
  }
  std::swap(value_bound.prepared_manifest->stages[0], value_bound.prepared_manifest->stages[2]);
  check(value_bound, session_build_clamp_sync_build_result(value_bound, -1), "actual_preproc");
  value_bound = make_value_bound_retention_build();
  value_bound.prepared_manifest->stages[0].logical_outputs[0].logical_name =
      "MLA_0_ofm_unpack_transform_0";
  reject(value_bound, "ambiguous authored producer value");
  value_bound = make_value_bound_retention_build();
  value_bound.prepared_manifest->stages[2].input_bindings[0].cm_input_name = "missing_value";
  reject(value_bound, "no producer for authored value");

  auto build = make_retention_build();
  const auto clamped = session_build_clamp_sync_build_result(build, 1);
  check(build, clamped, "actual_preproc");
  build.pipeline_string = clamped;
  require(session_build_clamp_sync_build_result(build, 1) == clamped,
          "retention floor and both legacy clamp exclusions must be idempotent");
  build.kernel_runner_output_pool_capacity = 7;
  build.kernel_runner_output_pool_minimum = 7;
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_preproc", 1, 7);
  build = make_retention_build();
  check(build, session_build_clamp_sync_build_result(build, 4), "", 4);
  build.prepared_manifest->stages[2].input_bindings[0].src_stage_index = 0;
  build.prepared_manifest->stages[2].input_bindings[0].src_stage_id = "logical_0";
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_preproc");

  build = make_retention_build();
  build.name_transform.prefix = "branch_";
  build.appsink_name = "branch_mysink";
  build.pipeline_string =
      "appsrc name=branch_input ! neatkernelrunner name=branch_actual_preproc ! "
      "neatprocessmla name=branch_actual_mla num-buffers=1 ! "
      "neatkernelrunner name=branch_actual_detess ! "
      "identity name=adapter ! queue max-size-buffers=1 ! appsink name=branch_mysink";
  for (auto& stage : build.prepared_manifest->stages) {
    stage.element_name = apply_name_transform(build.name_transform, stage.element_name);
    stage.logical_stage_id = apply_name_transform(build.name_transform, stage.logical_stage_id);
    for (auto& binding : stage.input_bindings)
      binding.src_stage_id = apply_name_transform(build.name_transform, binding.src_stage_id);
  }
  check(build, session_build_clamp_sync_build_result(build, 1), "branch_actual_preproc");

  build = make_retention_build();
  set_retention_layout(build.prepared_manifest->stages[1], client::FrameOwnership::Allocate);
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_mla");
  set_retention_layout(build.prepared_manifest->stages[2], client::FrameOwnership::Allocate);
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_detess");
  build.pipeline_string = "appsrc name=input ! neatkernelrunner name=actual_preproc ! "
                          "neatprocessmla name=actual_mla num-buffers=1 ! "
                          "queue max-size-buffers=1 ! appsink name=mysink";
  build.prepared_manifest->stages.pop_back();
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_mla");

  build = make_retention_build();
  set_retention_layout(build.prepared_manifest->stages[0], client::FrameOwnership::ReuseInput,
                       client::AllocationPolicy::PreserveImported);
  check(build, session_build_clamp_sync_build_result(build, 1), "");
  build.prepared_manifest->stages[0].input_bindings.push_back(
      sima::InputBindingStaticSpec{.cm_input_name = "external_value"});
  check(build, session_build_clamp_sync_build_result(build, 1), "");

  build = make_retention_build();
  build.pipeline_string = "appsrc name=input ! neatprocessmla name=actual_mla num-buffers=1 ! "
                          "neatkernelrunner name=actual_detess ! queue max-size-buffers=1 ! "
                          "appsink name=mysink";
  build.prepared_manifest->stages.erase(build.prepared_manifest->stages.begin());
  set_retention_layout(build.prepared_manifest->stages[0], client::FrameOwnership::ReuseInput);
  build.prepared_manifest->stages[0].input_bindings[0].src_stage_index = -1;
  build.prepared_manifest->stages[0].input_bindings[0].src_stage_id.clear();
  for (auto& binding : build.prepared_manifest->stages[1].input_bindings) {
    binding.src_stage_index = 0;
    binding.src_stage_id = "logical_1";
  }
  check(build, session_build_clamp_sync_build_result(build, 1), "");

  build = make_retention_build();
  build.prepared_manifest->stages[2].input_bindings[0].src_stage_index = -1;
  build.prepared_manifest->stages[2].input_bindings[0].src_stage_id.clear();
  reject(build, "omits an explicit producer");
  build = make_retention_build();
  build.prepared_manifest->stages[2].input_bindings[0].src_stage_id = "logical_0";
  reject(build, "conflicting producer");
  build = make_retention_build();
  build.prepared_manifest->stages[0].logical_stage_id = "logical_1";
  reject(build, "ambiguous producer");
  build = make_retention_build();
  build.prepared_manifest->stages[0].element_name = "actual_mla";
  reject(build, "duplicate typed element");
  build = make_retention_build();
  build.pipeline_string.insert(0, "identity name=actual_preproc ! ");
  reject(build, "not uniquely rendered");
  build = make_retention_build();
  for (auto& binding : build.prepared_manifest->stages[1].input_bindings) {
    binding.src_stage_index = 2;
    binding.src_stage_id = "logical_2";
  }
  reject(build, "cycle at stage");
  build = make_retention_build();
  set_retention_layout(build.prepared_manifest->stages[1], client::FrameOwnership::Allocate);
  auto& split_binding = build.prepared_manifest->stages[2].input_bindings[0];
  split_binding.src_stage_index = 0;
  split_binding.src_stage_id = "logical_0";
  reject(build, "different carrier origins");
  split_binding.sink_pad_index = 1;
  check(build, session_build_clamp_sync_build_result(build, 1), "actual_mla");
  build = make_retention_build();
  build.pipeline_string += " ! appsink name=second_sink";
  reject(build, "expected exactly");
  build = make_retention_build();
  build.pipeline_string.insert(0, "tee name=t ! t.src_0 ! ");
  reject(build, "nonlinear");
  build = make_retention_build();
  build.pipeline_string.insert(0, "( identity name=in_bin ) ! ");
  reject(build, "nonlinear");
  build = make_retention_build();
  build.pipeline_string.insert(0, "identity name=other_chain ; ");
  reject(build, "nonlinear");
  build = make_retention_build();
  build.pipeline_string.replace(
      build.pipeline_string.find("appsink name=mysink"), std::string("appsink name=mysink").size(),
      "tee name=t ! t.src_0 ! neatobjectdecode name=decoded num-buffers=1 ! "
      "appsink name=mysink");
  const auto materialized = session_build_clamp_sync_build_result(build, 1);
  require(materialized.find("decoded num-buffers=2") != std::string::npos &&
              materialized.find("output-pool-min-buffers=") == std::string::npos,
          "unrelated native topology must not reject a non-native terminal materializer");
  build = make_retention_build();
  build.prepared_manifest.reset();
  const auto untyped = session_build_clamp_sync_build_result(build, 1);
  for (const auto& element : sima::parse_pipeline_elements(untyped)) {
    if (element.plugin == "neatkernelrunner") {
      require(element.fragment.find("num-buffers=") == std::string::npos &&
                  element.fragment.find("output-pool-min-buffers=") == std::string::npos,
              "untyped runner must not acquire legacy execution properties");
    }
  }
  require(build.kernel_runner_capacity == 1 && build.kernel_runner_output_pool_capacity == 2,
          "untyped routes must retain only the baseline synchronous budget");
}

void require_shared_arena_budget() {
  using namespace simaai::neat;
  ScopedEnv output_default("SIMA_OUTPUT_MEMORY_DEFAULT", nullptr);
  for (const int depth : {1, 4, 8}) {
    RunOptions options;
    options.queue_depth = depth;
    BuildResult build;
    session_build_initialize_kernel_runner_budget(&build, nullptr);
    const auto base_pool_capacity = build.kernel_runner_output_pool_capacity;
    auto stream = session_build_make_stream_options(options, RunMode::Async);
    session_build_reserve_kernel_runner_outputs(build, stream);
    require(build.kernel_runner_capacity == 4,
            "retained arenas must not increase execution concurrency");
    require(build.kernel_runner_output_pool_capacity == static_cast<std::size_t>(depth + 7),
            "source and input graphs must reserve the same retained arena window");
    build.kernel_runner_output_pool_capacity += 2;
    session_build_reserve_kernel_runner_outputs(build, stream);
    require(build.kernel_runner_output_pool_capacity == static_cast<std::size_t>(depth + 9),
            "retention budgeting must preserve a larger explicit pool");
    build.kernel_runner_output_pool_capacity = base_pool_capacity;
    options.output_memory = OutputMemory::Owned;
    stream = session_build_make_stream_options(options, RunMode::Async);
    session_build_reserve_kernel_runner_outputs(build, stream);
    require(build.kernel_runner_output_pool_capacity == base_pool_capacity,
            "owned output must not reserve zero-copy retention slots");
  }
}

void require_output_policy_matrix() {
  using namespace simaai::neat;
  ScopedEnv detess("SIMA_DETESS_ZERO_COPY", nullptr);
  for (const char* override : {static_cast<const char*>(nullptr), "owned", "zerocopy"}) {
    ScopedEnv output_default("SIMA_OUTPUT_MEMORY_DEFAULT", override);
    for (const auto mode : {RunMode::Sync, RunMode::Async}) {
      for (const auto preset : {RunPreset::Reliable, RunPreset::Balanced, RunPreset::Realtime}) {
        for (const auto memory :
             {OutputMemory::Auto, OutputMemory::ZeroCopy, OutputMemory::Owned}) {
          RunOptions options;
          options.preset = preset;
          options.output_memory = memory;
          const auto resolved = session_build_resolve_build_opt(mode, options);
          require(resolved.output_memory == memory,
                  "build resolution must preserve caller output-memory intent");
          auto stream = session_build_make_stream_options(resolved, mode);
          for (const bool reserved : {false, true}) {
            auto no_op = resolved;
            no_op.advanced.prepare_output_cpu_visible = reserved;
            const auto unchanged = session_build_make_stream_options(no_op, mode);
            require(unchanged.copy_output == stream.copy_output &&
                        unchanged.preserve_framework_output == stream.preserve_framework_output &&
                        unchanged.holder_loan_credits == stream.holder_loan_credits,
                    "reserved CPU-visibility option must not change output memory policy");
          }
          const bool auto_owned = override && std::string(override) == "owned";
          const bool auto_zero_copy = override && std::string(override) == "zerocopy";
          const bool preserve_dma = memory == OutputMemory::Auto && !auto_owned;
          const bool zero_copy = memory == OutputMemory::ZeroCopy ||
                                 (memory == OutputMemory::Auto && !auto_owned &&
                                  (auto_zero_copy || (mode != RunMode::Sync &&
                                                      resolved.preset != RunPreset::Reliable)));
          require(stream.preserve_framework_output == preserve_dma,
                  "Auto must retain DMA unless the caller deliberately selects owned output");
          require(stream.copy_output == !zero_copy,
                  "ordinary CPU and legacy output must keep their preset/mode copy policy");
          session_build_finalize_public_zero_copy_holder_loan_credits(stream);
          require((stream.holder_loan_credits > 0) == (zero_copy || preserve_dma),
                  "DMA-preserving Auto must reserve public loan credits in every mode");
        }
      }
    }
  }
  for (const auto mode : {RunMode::Sync, RunMode::Async}) {
    ScopedEnv output_default("SIMA_OUTPUT_MEMORY_DEFAULT", nullptr);
    RunOptions options;
    options.preset = RunPreset::Reliable;
    options.output_memory = OutputMemory::Auto;
    runtime::RunCoreStartOptions start;
    start.run_options = options;
    start.mode = mode;
    start.graph_options = runtime::graph_runtime_options_from_run_options(options);
    auto core = runtime::RunCore::start(runtime::ExecutionGraphPlan{}, std::move(start));
    require(core->pipeline.stream_opt.copy_output &&
                core->pipeline.stream_opt.preserve_framework_output && core->holder_loan_gate &&
                core->holder_loan_gate->enabled(),
            "graph Auto must retain a loan gate even when ordinary output defaults to owned");
    core->stop();
  }
  ScopedEnv detess_override("SIMA_DETESS_ZERO_COPY", "1");
  const auto detess_options = session_build_resolve_build_opt(RunMode::Sync, RunOptions{});
  require(detess_options.output_memory == OutputMemory::ZeroCopy,
          "existing synchronous detess zero-copy override must remain explicit");
}

void require_device_preferred_input_ownership() {
  using namespace simaai::neat;
  using pipeline_internal::InputMemoryTarget;
  ScopedEnv cap("SIMA_GRAPH_ZERO_COPY_BACKPRESSURE_CAP", "1");
  for (const auto allocation :
       {InputMemoryTarget::Cma, InputMemoryTarget::Dms0, InputMemoryTarget::SystemMemory}) {
    for (const bool dma : {false, true}) {
      for (const bool copy_input : {false, true}) {
        // No streaming worker: inspect ownership at queue admission. Only an
        // explicit compatibility copy may map the payload.
        auto core = std::make_shared<runtime::RunCore>();
        core->pipeline.supports_push = true;
        core->opt.queue_depth = 4;
        core->opt.advanced.copy_input = copy_input;
        core->pipeline.tensor_input_opt_for_cv =
            runtime::PipelineIngress{InputOptions{}, allocation};
        // Also cover the strict requirement when cached allocation is not device.
        core->pipeline.stream_opt.require_device_visible_input =
            allocation == InputMemoryTarget::SystemMemory;
        require(core->push_sample_policy == runtime::PushSamplePolicy::PublicCompatibility,
                "device preference must not require graph-internal sample policy");

        const bool copy_at_admission =
            copy_input && !core->pipeline.stream_opt.require_device_visible_input;
        std::uint8_t borrowed[4] = {0x31, 0x32, 0x33, 0x34};
        GstBuffer* buffer =
            dma ? (copy_at_admission ? sima_test::allocate_cma_dmabuf(4)
                                     : sima_test::make_bookkeeping_dmabuf(4))
                : gst_buffer_new_wrapped_full(GST_MEMORY_FLAG_READONLY, borrowed, sizeof(borrowed),
                                              0, sizeof(borrowed), nullptr, nullptr);
        Sample sample = sample_from_buffer(buffer);
        gst_buffer_unref(buffer);
        auto& tensor = sample.tensors.front();
        tensor.layout = TensorLayout::HW;
        tensor.shape = {2, 2};
        tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::GRAY8, ""};
        const auto storage = tensor.storage;
        const auto before = pipeline_internal::snapshot_tensor_io_stats();
        for (int i = 0; i < 2; ++i) {
          require(core->push_samples(sample, false), "device-preferred sample must enqueue");
          const auto& queued = core->pipeline.in_queue.back();
          require(queued.kind == QueuedInputKind::Message &&
                      (queued.msg.tensors.front().storage == storage) != copy_at_admission,
                  "device preference must preserve storage unless an admissible copy is requested");
        }
        const auto after = pipeline_internal::snapshot_tensor_io_stats();
        if (!copy_at_admission) {
          require(after.tensor_copy_count == before.tensor_copy_count &&
                      after.gst_memory_map_calls == before.gst_memory_map_calls,
                  "device preference must not materialize images or clone under queue pressure");
        } else if (!dma) {
          borrowed[0] = 0xff;
          const auto mapping =
              core->pipeline.in_queue.front().msg.tensors.front().map(MapMode::Read);
          require(mapping.data && *static_cast<const std::uint8_t*>(mapping.data) == 0x31,
                  "explicit input copy must isolate caller mutations before the worker runs");
        }
      }
    }
  }
}

void require_cpu_admissible_input_preserves_dmabuf_images() {
  using namespace simaai::neat;
  using pipeline_internal::InputMemoryTarget;
  ScopedEnv cap("SIMA_GRAPH_ZERO_COPY_BACKPRESSURE_CAP", "1");
  for (const auto allocation : {InputMemoryTarget::Unspecified, InputMemoryTarget::SystemMemory}) {
    // Allocation preference must not materialize storage that the caller already
    // owns. Keep strict device admission disabled to exercise public compatibility.
    auto core = std::make_shared<runtime::RunCore>();
    core->pipeline.supports_push = true;
    core->opt.queue_depth = 4;
    core->opt.advanced.copy_input = false;
    core->pipeline.tensor_input_opt_for_cv = runtime::PipelineIngress{InputOptions{}, allocation};
    core->pipeline.stream_opt.require_device_visible_input = false;
    require(core->push_sample_policy == runtime::PushSamplePolicy::PublicCompatibility,
            "DMA image preservation must not require an internal sample policy");

    // No streaming worker: this bookkeeping DMA-BUF must never be mapped or
    // submitted to hardware, even when queue pressure reaches the copy threshold.
    GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(4);
    Sample sample = sample_from_buffer(buffer);
    gst_buffer_unref(buffer);
    auto& tensor = sample.tensors.front();
    tensor.layout = TensorLayout::HW;
    tensor.shape = {2, 2};
    tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::GRAY8, ""};
    const auto storage = tensor.storage;
    const auto before = pipeline_internal::snapshot_tensor_io_stats();
    for (int i = 0; i < 2; ++i) {
      require(core->push_samples(sample, false), "CPU-admissible DMA image must enqueue");
      const auto& queued = core->pipeline.in_queue.back();
      require(queued.kind == QueuedInputKind::Message &&
                  queued.msg.tensors.front().storage == storage,
              "CPU allocation preference must retain the DMA image rather than a Mat copy");
    }
    const auto after = pipeline_internal::snapshot_tensor_io_stats();
    require(after.tensor_copy_count == before.tensor_copy_count &&
                after.gst_memory_map_calls == before.gst_memory_map_calls,
            "DMA image compatibility admission must not map or copy its payload");
  }
}

// The export loan tests below keep only weak snapshots of storage and holders, so the test itself
// never pins a credit or makes a descriptor look shared.
bool same_holder_object(const std::weak_ptr<void>& before, const std::shared_ptr<void>& now) {
  return !before.owner_before(now) && !now.owner_before(before) && !before.expired();
}

simaai::neat::Sample sample_from_bookkeeping_dmabuf(std::size_t size) {
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(size);
  auto sample = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  return sample;
}

// A fan-out hands copies of one Sample to several branches. They share one TensorBuffer, which
// the other branches' threads read without a lock, so exporting one branch must not write it.
void require_fanout_export_writes_no_shared_storage() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  Sample left = sample_from_bookkeeping_dmabuf(128);
  Sample right = left;
  const std::weak_ptr<Storage> shared = right.tensors.front().storage;
  const std::weak_ptr<void> shared_holder = right.tensors.front().storage->holder;

  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(left, gate, &error),
          "first fan-out branch must take a loan: " + error);
  require(gate->inflight() == 1, "first fan-out branch must take one loan credit");
  require(right.tensors.front().storage == shared.lock() &&
              same_holder_object(shared_holder, right.tensors.front().storage->holder),
          "exporting one fan-out branch rewrote the storage another branch still reads");
  require(left.tensors.front().storage.get() == right.tensors.front().storage.get(),
          "the exported branch must keep the same storage descriptor");

  require(pipeline_internal::attach_zero_copy_loan_to_sample(right, gate, &error),
          "second fan-out branch must share the first branch's loan: " + error);
  require(gate->inflight() == 1, "fan-out branches of one frame consumed more than one credit");
  left = Sample{};
  require(gate->inflight() == 1, "the loan ended while another exported branch holds the frame");
  right = Sample{};
  require(gate->inflight() == 0 && gate->released() == 1U && shared.expired(),
          "the last exported branch must return the shared credit exactly once");
}

// Two output heads projected from one buffer share its holder. An application that keeps one head
// of each frame must hold one credit per kept head, not both heads' credits.
void require_kept_projected_head_holds_only_its_credit() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  constexpr int kWindow = 3;
  constexpr int kHeads = 2;
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(kWindow * kHeads);
  auto make_frame = [] {
    GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(64);
    GstBuffer* second = sima_test::make_bookkeeping_dmabuf(64);
    gst_buffer_append_memory(buffer, gst_memory_ref(gst_buffer_peek_memory(second, 0)));
    gst_buffer_unref(second);
    Sample base = sample_from_buffer(buffer);
    gst_buffer_unref(buffer);
    Sample frame = base;
    frame.tensors.clear();
    for (int head = 0; head < kHeads; ++head) {
      frame.tensors.push_back(
          pipeline_internal::tensor_view_from_sample_memory(base.tensors.front(), head, true));
    }
    require(frame.tensors[0].storage != frame.tensors[1].storage &&
                frame.tensors[0].storage->holder == frame.tensors[1].storage->holder,
            "projected heads must be distinct storages sharing one holder");
    return frame;
  };
  std::vector<Tensor> kept;
  std::string error;
  for (int frame_index = 0; frame_index <= kWindow; ++frame_index) {
    Sample frame = make_frame();
    require(pipeline_internal::attach_zero_copy_loan_to_sample(frame, gate, &error),
            "frame " + std::to_string(frame_index) + " must get its credits: " + error);
    kept.push_back(frame.tensors.front());
    frame = Sample{};
    require(gate->inflight() == frame_index + 1,
            "a kept head must hold its own credit only, not its sibling's");
  }
  kept.clear();
  require(gate->inflight() == 0, "releasing the kept heads must return every credit");
}

// A stage may keep the backing holder of a frame it saw before the export. That copy must not
// hold the exported frame's credit once the application released the exported Sample.
void require_pre_export_holder_copy_holds_no_credit() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  Sample exported = sample_from_bookkeeping_dmabuf(64);
  std::shared_ptr<void> stage_copy = exported.tensors.front().storage->holder;
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(exported, gate, &error),
          "export must take a loan: " + error);
  exported = Sample{};
  require(gate->inflight() == 0,
          "a holder copied before the export kept the credit after the Sample was released");
  stage_copy.reset();
}

// Application code may fill a GstSample TensorBuffer by hand with its own holder.
void require_hand_built_holder_exports_without_write() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(64);
  GstSample* gst_sample = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  gst_buffer_unref(buffer);
  auto storage = std::make_shared<Storage>();
  storage->kind = StorageKind::GstSample;
  storage->device = {DeviceType::DSP, 0};
  storage->size_bytes = 64;
  storage->holder = std::shared_ptr<void>(
      gst_sample, [](void* p) { gst_sample_unref(static_cast<GstSample*>(p)); });
  Tensor tensor;
  tensor.storage = std::move(storage);
  tensor.device = {DeviceType::DSP, 0};
  tensor.dtype = TensorDType::UInt8;
  tensor.shape = {64};
  Sample exported = sample_from_tensors(TensorList{std::move(tensor)});
  const Sample branch = exported;
  const std::weak_ptr<void> holder = branch.tensors.front().storage->holder;
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(exported, gate, &error),
          "a hand-built device holder must export: " + error);
  require(gate->inflight() == 1 &&
              same_holder_object(holder, branch.tensors.front().storage->holder),
          "exporting a hand-built holder rewrote the shared storage");
  exported = Sample{};
  require(gate->inflight() == 0, "the hand-built export must return its credit");
}

// Stages and models may project a view from an exported tensor. The view keeps the export's credit
// after the exported Sample is gone, through a Mapping or a zero-copy envelope that outlives it.
void require_view_of_exported_tensor_keeps_credit(bool through_envelope) {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 64, nullptr);
  Sample exported = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  exported.tensors.front().device.type = DeviceType::DSP;
  exported.tensors.front().storage->device.type = DeviceType::DSP;
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(exported, gate, &error),
          "export must take a loan: " + error);
  Tensor view =
      pipeline_internal::tensor_view_from_sample_memory(exported.tensors.front(), 0, true);
  exported = Sample{};
  require(gate->inflight() == 1, "a view of an exported tensor lost the export's credit");
  if (through_envelope) {
    std::shared_ptr<void> envelope = pipeline_internal::make_sample_holder_from_bundle(
        sample_from_tensors(TensorList{view}), &error);
    require(envelope != nullptr, "the view must repack into a zero-copy envelope: " + error);
    view = Tensor{};
    require(gate->inflight() == 1, "the zero-copy envelope of a view lost the export's credit");
    envelope.reset();
  } else {
    Mapping mapping = view.map_read();
    require(mapping.data != nullptr, "the view must map");
    view = Tensor{};
    require(gate->inflight() == 1, "a Mapping of the view lost the export's credit");
  }
  require(gate->inflight() == 0 && gate->released() == 1U,
          "releasing the last holder of the view must return the credit once");
}

// A view exported by a second output carries its own credit and the first export's. An envelope
// built from it must keep both until it is destroyed.
void require_envelope_of_reexported_view_keeps_both_credits() {
  using namespace simaai::neat;
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 64, nullptr);
  Sample first = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  first.tensors.front().device.type = DeviceType::DSP;
  first.tensors.front().storage->device.type = DeviceType::DSP;
  auto first_gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  auto second_gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(first, first_gate, &error),
          "the first export must take a loan: " + error);
  Sample second = sample_from_tensors(TensorList{
      pipeline_internal::tensor_view_from_sample_memory(first.tensors.front(), 0, true)});
  second.tensors.front().device.type = DeviceType::DSP;
  second.tensors.front().storage->device.type = DeviceType::DSP;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(second, second_gate, &error),
          "the second export must take a loan: " + error);
  std::shared_ptr<void> envelope =
      pipeline_internal::make_sample_holder_from_bundle(second, &error);
  require(envelope != nullptr, "the exported view must repack into an envelope: " + error);
  first = Sample{};
  second = Sample{};
  require(first_gate->inflight() == 1, "the envelope lost the first export's credit");
  require(second_gate->inflight() == 1, "the envelope lost the second export's credit");
  envelope.reset();
  require(first_gate->inflight() == 0 && first_gate->released() == 1U &&
              second_gate->inflight() == 0 && second_gate->released() == 1U,
          "destroying the envelope must return both credits once");
}

// A stage may return two views of one mixed carrier with one TensorBuffer: memory 0 is DMA,
// memory 1 is system memory. Keeping either exported view must keep that storage's credit.
void require_every_tensor_of_an_exported_storage_keeps_credit() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(64);
  gst_buffer_append_memory(buffer, gst_allocator_alloc(nullptr, 64, nullptr));
  Sample exported = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  exported.tensors.front().shape = {64};
  exported.tensors.push_back(exported.tensors.front());
  exported.tensors[0].route.memory_index = 0;
  exported.tensors[1].route.memory_index = 1;
  require(pipeline_internal::sample_has_device_gstsample_holder(
              sample_from_tensors(TensorList{exported.tensors[0]})) &&
              !pipeline_internal::sample_has_device_gstsample_holder(
                  sample_from_tensors(TensorList{exported.tensors[1]})),
          "only the DMA view of the mixed carrier may be eligible on its own");
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(exported, gate, &error),
          "export must take a loan: " + error);
  require(exported.tensors[0].storage == exported.tensors[1].storage,
          "both views must keep one storage after the export");
  Tensor system_view = exported.tensors[1];
  exported = Sample{};
  require(gate->inflight() == 1,
          "the system-memory view of an exported storage returned the credit it still pins");
  system_view = Tensor{};
  require(gate->inflight() == 0 && gate->released() == 1U,
          "releasing the last view must return the credit once");
}

// Two application threads pull two branches of the same frame at once.
void require_simultaneous_branch_exports_take_one_credit() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(2);
  for (int frame_index = 0; frame_index < 200; ++frame_index) {
    Sample left = sample_from_bookkeeping_dmabuf(64);
    Sample right = left;
    std::atomic<int> arrived{0};
    bool left_ok = false;
    bool right_ok = false;
    auto export_branch = [&](Sample& branch, bool& ok) {
      arrived.fetch_add(1);
      while (arrived.load() < 2) {
        std::this_thread::yield();
      }
      ok = pipeline_internal::attach_zero_copy_loan_to_sample(branch, gate);
    };
    std::thread other(export_branch, std::ref(right), std::ref(right_ok));
    export_branch(left, left_ok);
    other.join();
    require(left_ok && right_ok, "both branches of one frame must export");
    require(gate->inflight() == 1, "two branches exported at once took two credits for one frame");
    left = Sample{};
    right = Sample{};
    require(gate->inflight() == 0, "both branches released must return the frame's credit");
  }
}

// A sample [S, T] is refused on T while another branch exports S at the same time. The refusal
// must leave the sample unchanged and must not release the credit the other branch now holds.
void require_failed_admission_keeps_shared_credit() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  for (int frame_index = 0; frame_index < 200; ++frame_index) {
    auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
    Sample branch = sample_from_bookkeeping_dmabuf(64);
    Sample refused = branch;
    refused.tensors.push_back(sample_from_bookkeeping_dmabuf(64).tensors.front());
    const std::weak_ptr<Storage> first = refused.tensors[0].storage;
    const std::weak_ptr<Storage> second = refused.tensors[1].storage;
    std::atomic<int> arrived{0};
    bool branch_ok = false;
    bool refused_ok = true;
    auto wait_both = [&] {
      arrived.fetch_add(1);
      while (arrived.load() < 2) {
        std::this_thread::yield();
      }
    };
    std::thread other([&] {
      wait_both();
      refused_ok = pipeline_internal::attach_zero_copy_loan_to_sample(refused, gate);
    });
    wait_both();
    branch_ok = pipeline_internal::attach_zero_copy_loan_to_sample(branch, gate);
    other.join();
    require(branch_ok, "the branch must export: it can always share or take the frame's credit");
    require(!refused_ok, "a sample needing two credits must be refused with one");
    for (std::size_t i = 0; i < refused.tensors.size(); ++i) {
      const auto& storage = refused.tensors[i].storage;
      const std::weak_ptr<Storage>& before = i == 0 ? first : second;
      require(!before.owner_before(storage) && !storage.owner_before(before) &&
                  std::get_deleter<pipeline_internal::ExportedStorage>(storage) == nullptr,
              "a refused export must leave the sample's storage and its owner unchanged");
    }
    require(gate->inflight() == 1, "a refused export released the credit another branch holds");
    branch = Sample{};
    refused = Sample{};
    require(gate->inflight() == 0, "all credits must return once both samples are released");
  }
}

void require_dmabuf_loans_and_pressure_preserve_storage() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  // memfd wrapped as standard DMA-BUF proves metadata/ownership only. These
  // cases must not map or submit it to a device; either would be a test error.
  GstBuffer* buffer = sima_test::make_bookkeeping_dmabuf(128);
  const auto identity = sima_test::dmabuf_span(buffer);
  auto sample = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  require(sample.tensors.front().device.type == DeviceType::CPU &&
              sample.tensors.front().storage->device.type == DeviceType::CPU &&
              sample.tensors.front().storage->sima_mem_target_flags == 0,
          "standard DMA fixture must not depend on legacy placement flags");
  require(pipeline_internal::sample_has_dmabuf_memory(sample) &&
              pipeline_internal::sample_has_device_gstsample_holder(sample),
          "standard DMA-BUF must be recognized from retained memory");
  // Multiple views of the same retained storage consume one credit, not one
  // credit per plane or output field.
  sample.tensors.push_back(sample.tensors.front());
  require(pipeline_internal::count_distinct_device_gstsample_holders(sample) == 1,
          "shared DMA views must count as one retained holder");
  auto gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::string error;
  require(pipeline_internal::attach_zero_copy_loan_to_sample(sample, gate, &error),
          "DMA sample must acquire one public loan");
  require(gate->inflight() == 1, "shared DMA views consumed more than one loan");

  for (const char* cap_name :
       {"SIMA_GRAPH_ZERO_COPY_BACKPRESSURE_CAP", "SIMA_GRAPH_ZERO_COPY_MAX_INFLIGHT"}) {
    ScopedEnv cap("SIMA_GRAPH_ZERO_COPY_BACKPRESSURE_CAP", nullptr);
    ScopedEnv legacy_cap("SIMA_GRAPH_ZERO_COPY_MAX_INFLIGHT", nullptr);
    ScopedEnv enabled(cap_name, "1");
    const auto before = pipeline_internal::snapshot_tensor_io_stats();
    run_internal::maybe_force_copy_for_backpressure(sample, 2, "dma-test", false);
    run_internal::maybe_force_copy_for_backpressure(sample.tensors.front(), 2, "dma-test", false);
    graph::maybe_force_copy_for_backpressure(sample, 2, "dma-test", 0U);
    const auto after = pipeline_internal::snapshot_tensor_io_stats();
    require(after.tensor_copy_count == before.tensor_copy_count &&
                after.gst_memory_map_calls == before.gst_memory_map_calls,
            "optional pressure helpers must not copy or map standard DMA storage");
    GstBuffer* retained =
        pipeline_internal::buffer_from_tensor_holder(sample.tensors.front().storage->holder);
    require(retained != nullptr, "pressure helpers lost the original DMA holder");
    const auto retained_identity = sima_test::dmabuf_span(retained);
    gst_buffer_unref(retained);
    require(retained_identity == identity, "pressure helpers replaced the DMA allocation/view");
  }
  sample = Sample{};
  require(gate->inflight() == 0, "final DMA view release must return its one credit");

  auto core = std::make_shared<runtime::RunCore>();
  core->pipeline.supports_pull = true;
  core->holder_loan_gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  std::vector<sima_test::DmaBufSpan> queued_identities;
  for (int i = 0; i < 2; ++i) {
    GstBuffer* queued_buffer = sima_test::make_bookkeeping_dmabuf(128);
    queued_identities.push_back(sima_test::dmabuf_span(queued_buffer));
    core->pipeline.out_queue.push_back(sample_from_buffer(queued_buffer));
    gst_buffer_unref(queued_buffer);
  }
  Sample first;
  PullError pull_error;
  require(core->pull(0, first, &pull_error) == PullStatus::Ok &&
              core->holder_loan_gate->inflight() == 1,
          "standard DMA public pull must acquire the available loan");
  Sample next;
  require(core->pull(0, next, &pull_error) == PullStatus::Timeout &&
              core->pipeline.out_queue.size() == 1U && next.tensors.empty(),
          "DMA loan exhaustion must preserve the pending allocation for retry");
  first = Sample{};
  require(core->pull(1000, next, &pull_error) == PullStatus::Ok,
          "releasing an older DMA view must allow retry without copying");
  GstBuffer* retried =
      pipeline_internal::buffer_from_tensor_holder(next.tensors.front().storage->holder);
  require(retried != nullptr, "retried DMA sample lost its original holder");
  const auto retried_identity = sima_test::dmabuf_span(retried);
  gst_buffer_unref(retried);
  require(retried_identity == queued_identities.back(),
          "loan retry changed the queued DMA allocation or view");
  next = Sample{};
  require(core->holder_loan_gate->inflight() == 0, "DMA retry left an outstanding loan");

  GstBuffer* cpu_buffer = gst_buffer_new_allocate(nullptr, 128, nullptr);
  auto cpu_sample = sample_from_buffer(cpu_buffer);
  gst_buffer_unref(cpu_buffer);
  require(!pipeline_internal::sample_has_dmabuf_memory(cpu_sample) &&
              !pipeline_internal::sample_has_device_gstsample_holder(cpu_sample),
          "ordinary CPU storage must not consume a DMA holder credit");
  auto legacy_sample = make_legacy_device_gst_sample(1);
  require(!pipeline_internal::sample_has_dmabuf_memory(legacy_sample) &&
              pipeline_internal::sample_has_device_gstsample_holder(legacy_sample),
          "legacy device classification must remain distinct from standard DMA");
}

simaai::neat::Sample make_device_gst_sample_with_external_ref(GstSample** external_ref) {
  gst_init(nullptr, nullptr);
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 1, nullptr);
  GstSample* sample = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  gst_buffer_unref(buffer);
  require(sample != nullptr, "test GstSample allocation should succeed");
  if (external_ref) {
    *external_ref = gst_sample_ref(sample);
  }

  auto storage = simaai::neat::pipeline_internal::make_gst_sample_storage(sample);
  gst_sample_unref(sample);
  require(storage != nullptr, "test GstSample storage should be created");
  storage->device.type = simaai::neat::DeviceType::DSP;

  simaai::neat::Tensor tensor;
  tensor.device.type = simaai::neat::DeviceType::DSP;
  tensor.storage = std::move(storage);

  simaai::neat::Sample out;
  out.kind = simaai::neat::SampleKind::TensorSet;
  out.tensors.push_back(std::move(tensor));
  return out;
}

void require_child_holder_window_uses_parent_policy() {
  using namespace simaai::neat;
  ScopedEnv synchronous_teardown("SIMA_GST_TEARDOWN_DEFER_NO_FLUSH", "0");
  ScopedEnv no_async_teardown("SIMA_GST_TEARDOWN_ASYNC", "0");
  for (const bool source : {false, true}) {
    for (const std::size_t edge_queue : {1U, 3U, 12U}) {
      Graph graph;
      if (source) {
        graph.add(nodes::Custom("videotestsrc num-buffers=1 pattern=black ! "
                                "video/x-raw,format=RGB,width=32,height=24,framerate=30/1",
                                InputRole::Source));
      } else {
        graph.add(nodes::Input("image"));
      }
      graph.add(nodes::Output("output", OutputOptions::EveryFrame(3)));
      RunOptions options;
      options.queue_depth = 3;
      const auto seed =
          sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
      auto plan = runtime::compile_public_graph(graph, options,
                                                source ? std::nullopt : std::optional{seed});
      require(plan.pipeline_segments.size() == 1, "holder policy fixture requires one segment");
      const std::string segment_label =
          "graph segment " + std::to_string(plan.pipeline_segments.front().id);
      // Exercise the actual graph-owned source and seeded child startup paths,
      // not start_pipeline_segment called with hand-authored child options.
      plan.linear_compat = false;
      plan.pipeline_segments.front().boundary.graph_internal_output = true;
      runtime::RunCoreStartOptions start;
      start.run_options = options;
      start.graph_options = runtime::graph_runtime_options_from_run_options(options);
      start.graph_options.edge_queue = edge_queue;
      start.mode = RunMode::Async;
      start.allow_startup_preflight = false;
      if (!source)
        start.seed = seed;
      auto parent = runtime::RunCore::start(std::move(plan), std::move(start));
      require(parent->graph_execution_ && parent->graph_execution().pipelines.size() == 1,
              "holder policy fixture bypassed graph startup");
      const auto child = parent->graph_execution().pipelines.front()->run_core;
      require(child != nullptr, "graph did not publish its constructed child");
      const auto& stream = child->pipeline.stream_opt;
      require(stream.holder_loan_credits_auto && !stream.copy_output,
              "internal fixture did not select retained transport");
      const auto expected = static_cast<int>(std::max(std::size_t{5}, edge_queue));
      require(stream.holder_loan_sample_window == expected &&
                  stream.holder_loan_credits ==
                      expected * std::max(1, stream.holder_loan_per_sample_arity),
              "child used the default edge queue instead of its parent's retention policy");
      require(child->pipeline.loan_stall_label == segment_label,
              "loan-stall reports must name the source and seeded segment alike");
      parent->close();
      require(child->closed.load(), "parent did not normally close its child");
    }
  }
}

std::shared_ptr<simaai::neat::runtime::RunCore> start_terminal_transport_graph() {
  using namespace simaai::neat;
  Graph graph;
  graph.add(nodes::Input("image"));
  graph.add(nodes::Output("output", OutputOptions::EveryFrame(1)));
  RunOptions options;
  options.queue_depth = 1;
  options.output_memory = OutputMemory::ZeroCopy;
  const auto seed =
      sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
  auto plan = runtime::compile_public_graph(graph, options, seed);
  plan.linear_compat = false;
  runtime::RunCoreStartOptions start;
  start.run_options = options;
  start.graph_options = runtime::graph_runtime_options_from_run_options(options);
  start.mode = RunMode::Async;
  start.allow_startup_preflight = false;
  start.seed = seed;
  return runtime::RunCore::start(std::move(plan), std::move(start));
}

void require_terminal_transport_defers_public_loans() {
  using namespace simaai::neat;
  auto parent = start_terminal_transport_graph();
  const auto child = parent->graph_execution().pipelines.front()->run_core;
  std::vector<Sample> retained;
  std::vector<PullStatus> statuses;
  for (const int id : {1, 2}) {
    // Inject at the native pipeline's output boundary; the real graph worker
    // must forward each result while the application retains its predecessor.
    {
      std::lock_guard lock(child->pipeline.out_mu);
      child->pipeline.out_queue.push_back(make_legacy_device_gst_sample(id));
    }
    child->pipeline.out_cv.notify_all();
    Sample output;
    PullError error;
    statuses.push_back(parent->pull_named_output("output", 1000, output, &error));
    retained.push_back(std::move(output));
  }
  const int child_loans = child->holder_loan_gate->inflight();
  const int public_loans = parent->holder_loan_gate->inflight();
  parent->close();
  require(std::all_of(statuses.begin(), statuses.end(),
                      [](PullStatus status) { return status == PullStatus::Ok; }),
          "terminal forwarding must progress while an earlier public output is retained");
  require(child_loans == 0 && public_loans == 2,
          "the actual graph worker must defer terminal loan admission to the public pull");
}

void require_child_eos_drains_queued_output() {
  using namespace simaai::neat;
  const auto parent = start_terminal_transport_graph();
  auto& pipe = *parent->graph_execution().pipelines.front();
  const auto child = pipe.run_core;
  {
    // Make the push worker observe EOS while the pull worker still owes the parent this frame.
    std::lock_guard lock(child->pipeline.out_mu);
    child->pipeline.out_queue.push_back(make_legacy_device_gst_sample(42));
    require(gst_element_send_event(child->pipeline.stream.pipeline_handle(), gst_event_new_eos()),
            "failed to send EOS to child pipeline");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!child->stop_requested && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(child->stop_requested, "child must observe EOS before the next push");
    const auto input =
        sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
    require(parent->push_named_samples("image", input), "graph must admit the next input");
    while (!pipe.transport.push_done && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(pipe.transport.push_done, "child EOS must wake the graph push worker");
  }
  child->pipeline.out_cv.notify_all();
  Sample output;
  PullError error;
  const auto first = parent->pull_named_output("output", 5000, output, &error);
  const auto frame_id = output.frame_id;
  const auto last = parent->pull_named_output("output", 5000, output, &error);
  parent->close();
  require(first == PullStatus::Ok && frame_id == 42,
          "the graph must deliver the child's queued frame");
  require(last == PullStatus::Error && error.code == error_codes::kUnexpectedEos,
          "the next graph pull must report the child's unexpected EOS");
}

// Starts an Owned graph whose source segment also feeds a second branch, so the segment
// forwards zero-copy samples and Owned must copy them at the public pull.
std::shared_ptr<simaai::neat::runtime::RunCore> start_owned_branching_graph() {
  using namespace simaai::neat;
  gst_init(nullptr, nullptr);
  Graph source("source");
  source.add(nodes::Input("image"));
  source.add(nodes::Queue());
  Graph frames("frames");
  frames.add(nodes::Output("frames", OutputOptions::EveryFrame(1)));
  Graph other("other");
  other.add(nodes::Output("other", OutputOptions::Latest()));
  Graph graph;
  graph.connect(source, frames);
  graph.connect(source, other);
  RunOptions options;
  options.queue_depth = 1;
  options.output_memory = OutputMemory::Owned;
  const auto seed =
      sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
  auto plan = runtime::compile_public_graph(graph, options, seed);
  runtime::RunCoreStartOptions start;
  start.run_options = options;
  start.graph_options = runtime::graph_runtime_options_from_run_options(options);
  start.mode = RunMode::Async;
  start.allow_startup_preflight = false;
  start.seed = seed;
  return runtime::RunCore::start(std::move(plan), std::move(start));
}

// A zero-copy segment's appsink emits borrowed samples that reference its CMA buffer.
simaai::neat::Sample borrowed_cma_sample(int frame_id) {
  GstBuffer* buffer = sima_test::allocate_cma_dmabuf(64);
  auto sample = sample_from_buffer(buffer);
  gst_buffer_unref(buffer);
  sample.frame_id = frame_id;
  sample.owned = false;
  return sample;
}

// The producer frame is CMA DMA-BUF; an Owned copy is system memory.
bool holds_system_memory_copy(const simaai::neat::Tensor& tensor) {
  GstBuffer* buffer = simaai::neat::pipeline_internal::buffer_from_tensor_holder(
      tensor.storage ? tensor.storage->holder : nullptr);
  const bool copied = buffer && gst_buffer_n_memory(buffer) == 1 &&
                      sima_test::is_system_memory(gst_buffer_peek_memory(buffer, 0));
  if (buffer) {
    gst_buffer_unref(buffer);
  }
  return copied;
}

// A decoder-like segment feeding a branch is forced to zero-copy transport, so Owned must copy
// at the public pull. Otherwise each retained output keeps the segment's loan and the source stops.
void require_owned_internal_output_releases_producer_loans() {
  using namespace simaai::neat;
  auto parent = start_owned_branching_graph();
  std::shared_ptr<runtime::RunCore> producer;
  for (const auto& pipe : parent->graph_execution().pipelines) {
    if (pipe && pipe->seg.boundary.graph_internal_output) {
      producer = pipe->run_core;
    }
  }
  require(producer && producer->holder_loan_gate,
          "the branching segment must forward zero-copy outputs under a loan gate");

  const int retained_count = producer->holder_loan_gate->credit_limit() + 2;
  std::vector<Sample> retained;
  for (int id = 0; id < retained_count; ++id) {
    auto produced = borrowed_cma_sample(id);
    {
      std::lock_guard lock(producer->pipeline.out_mu);
      producer->pipeline.out_queue.push_back(std::move(produced));
    }
    producer->pipeline.out_cv.notify_all();
    Sample output;
    PullError error;
    const PullStatus status = parent->pull_named_output("frames", 1000, output, &error);
    if (status != PullStatus::Ok) {
      parent->close();
      require(false, "Owned output " + std::to_string(id) +
                         " stalled while earlier outputs were retained: " + error.message);
    }
    require(output.owned && holds_system_memory_copy(output.tensors.front()),
            "Owned output must be an independent copy");
    retained.push_back(std::move(output));
  }
  // The other branch's Latest queue still holds the newest frame; drain it before counting.
  for (Sample dropped; parent->pull_named_output("other", 0, dropped, nullptr) == PullStatus::Ok;) {
  }
  const int producer_loans = producer->holder_loan_gate->inflight();
  parent->close();
  require(producer_loans == 0, "retained Owned outputs must not hold producer loans");
}

// The public pull must find borrowed producer buffers wherever a sample keeps them: in the
// fields of a Combine bundle, under an outer Bundle that keeps the default owned flag, and in
// a single-Tensor sample. An output that is already an Owned copy is not copied again.
void require_owned_pull_copies_every_borrowed_tensor() {
  using namespace simaai::neat;
  auto parent = start_owned_branching_graph();
  const auto delivery =
      parent->graph_sink_delivery(parent->graph_execution().plan.named_outputs.at("frames").node);

  graph::nodes::JoinBundleOptions join_options;
  join_options.inputs = {"left", "right"};
  graph::nodes::JoinBundle join(join_options);
  graph::StagePorts ports;
  ports.in = {{"left", 0}, {"right", 1}};
  ports.out = {{"bundle", 2}};
  join.set_ports(ports);
  std::vector<graph::StageOutMsg> joined;
  join.on_input(graph::StageMsg{0, borrowed_cma_sample(7)}, joined);
  join.on_input(graph::StageMsg{1, borrowed_cma_sample(7)}, joined);
  require(joined.size() == 1 && !joined.front().sample.owned,
          "Combine must not mark a bundle of borrowed fields as owned");

  // make_bundle_sample() leaves the outer Bundle's owned flag at its default.
  Sample nested;
  nested.kind = SampleKind::Bundle;
  nested.fields.push_back(std::move(joined.front().sample));
  parent->graph_finish_sink_pull(nested, delivery);
  const Sample& bundle = nested.fields.front();
  require(bundle.owned && bundle.fields.size() == 2 &&
              holds_system_memory_copy(bundle.fields[0].tensors.front()) &&
              holds_system_memory_copy(bundle.fields[1].tensors.front()),
          "Owned must copy every borrowed field of a nested Combine bundle");

  Sample single = pipeline_internal::collapse_single_tensor_sample(borrowed_cma_sample(8));
  require(single.kind == SampleKind::Tensor, "fixture must be a single-Tensor sample");
  parent->graph_finish_sink_pull(single, delivery);
  require(single.owned && holds_system_memory_copy(*single.tensor),
          "Owned must copy a borrowed single-Tensor sample");

  const auto copy = single.tensor->storage;
  parent->graph_finish_sink_pull(single, delivery);
  parent->close();
  require(single.tensor->storage == copy, "Owned must not copy an output that is already a copy");
}

// Public helpers mark app-built samples owned without copying them. Owned must still copy an
// app-wrapped pool buffer and a device tensor; only its own copy passes through unchanged.
void require_owned_pull_copies_app_wrapped_storage() {
  using namespace simaai::neat;
  auto parent = start_owned_branching_graph();
  const auto delivery =
      parent->graph_sink_delivery(parent->graph_execution().plan.named_outputs.at("frames").node);

  GstBufferPool* pool = gst_buffer_pool_new();
  GstStructure* config = gst_buffer_pool_get_config(pool);
  gst_buffer_pool_config_set_params(config, nullptr, 64, 1, 1);
  require(gst_buffer_pool_set_config(pool, config) && gst_buffer_pool_set_active(pool, TRUE),
          "one-buffer test pool should start");
  GstBuffer* buffer = nullptr;
  require(gst_buffer_pool_acquire_buffer(pool, &buffer, nullptr) == GST_FLOW_OK,
          "test pool should lend its buffer");
  GstCaps* caps = gst_caps_from_string("video/x-raw,format=GRAY8,width=8,height=8");
  GstSample* gst_sample = gst_sample_new(buffer, caps, nullptr, nullptr);
  gst_caps_unref(caps);
  gst_buffer_unref(buffer);
  Sample wrapped = make_tensor_sample("frame", from_gst_sample(gst_sample));
  gst_sample_unref(gst_sample);
  require(wrapped.owned, "public helpers mark an app-wrapped sample owned");
  parent->graph_finish_sink_pull(wrapped, delivery);
  require(pipeline_internal::tensor_is_owned_copy(wrapped.tensors.front()),
          "Owned must copy an app-wrapped pool buffer");
  GstBufferPoolAcquireParams params{};
  params.flags = GST_BUFFER_POOL_ACQUIRE_FLAG_DONTWAIT;
  GstBuffer* returned = nullptr;
  require(gst_buffer_pool_acquire_buffer(pool, &returned, &params) == GST_FLOW_OK,
          "Owned output must give the app's pool buffer back");
  gst_buffer_unref(returned);
  gst_buffer_pool_set_active(pool, FALSE);
  gst_object_unref(pool);

  Sample device = make_tensor_sample(
      "frame", Tensor::from_vector(std::vector<float>{1, 2, 3, 4}, std::vector<std::int64_t>{4}));
  require(device.owned && device.tensors.front().device.type != DeviceType::CPU,
          "fixture must be an owned device tensor");
  parent->graph_finish_sink_pull(device, delivery);
  const Tensor& copied = device.tensors.front();
  require(copied.device.type == DeviceType::CPU && holds_system_memory_copy(copied),
          "Owned must copy a device tensor into system memory");

  const auto copy = copied.storage;
  parent->graph_finish_sink_pull(device, delivery);
  parent->close();
  require(device.tensors.front().storage == copy,
          "Owned must recognize its own copy and leave it unchanged");
}

// Owned outputs are CPU memory. A graph whose input must be device-visible, as
// Preproc, Quant, Tess and model fragments require, rejects them until
// Tensor::to() copies them to the device.
void require_owned_output_reenters_device_input_through_to() {
  using namespace simaai::neat;
  const std::vector<std::int64_t> shape{2, 3};
  const std::vector<float> values{1, 2, 3, 4, 5, 6};
  const auto build = [&](InputMemoryPolicy memory, OutputMemory output_memory) {
    InputOptions input;
    input.payload_type = PayloadType::Tensor;
    input.memory_policy = memory;
    Graph graph;
    graph.add(nodes::Input(input));
    graph.add(nodes::Output(OutputOptions::EveryFrame(4)));
    RunOptions options;
    options.output_memory = output_memory;
    return graph.build(TensorList{Tensor::from_vector(values, shape)}, options);
  };

  auto producer = build(sima_test::legacy_input_policy::SystemMemory, OutputMemory::Owned);
  require(producer.push(TensorList{Tensor::from_vector(values, shape, TensorMemory::CPU)}),
          "Owned producer push");
  const auto produced = producer.pull(5000);
  producer.close();
  require(produced && produced->owned && produced->tensors.size() == 1 &&
              produced->tensors[0].device.type == DeviceType::CPU,
          "producer must publish one Owned CPU tensor");
  const Tensor owned = produced->tensors[0];

  auto rejecting = build(sima_test::legacy_input_policy::Cma, OutputMemory::Auto);
  std::string error = "accepted";
  try {
    if (!rejecting.push(TensorList{owned})) {
      error = "push returned false";
    } else if (!rejecting.pull(2000)) {
      error = "no output and no error";
    }
  } catch (const std::exception& failure) {
    error = failure.what();
  }
  rejecting.close();
  require(error.find("device-visible") != std::string::npos,
          "device-visible input must reject an Owned CPU tensor, got: " + error);

  auto accepting = build(sima_test::legacy_input_policy::Cma, OutputMemory::Auto);
  require(accepting.push(TensorList{owned.to({DeviceType::DSP, 0})}),
          "device-visible input must accept an Owned tensor copied with Tensor::to");
  const auto delivered = accepting.pull(5000);
  accepting.close();
  require(delivered && delivered->tensors.size() == 1, "device-visible graph produced no output");
  const auto bytes = delivered->tensors[0].copy_dense_bytes_tight();
  require(bytes.size() == values.size() * sizeof(float) &&
              std::memcmp(bytes.data(), values.data(), bytes.size()) == 0,
          "Tensor::to changed the Owned payload");
}

struct CapturedStderr {
  std::ostringstream text;
  std::streambuf* previous = std::cerr.rdbuf(text.rdbuf());
  ~CapturedStderr() {
    std::cerr.rdbuf(previous);
  }
  int count(const std::string& needle) const {
    const std::string all = text.str();
    int found = 0;
    for (auto at = all.find(needle); at != std::string::npos; at = all.find(needle, at + 1)) {
      ++found;
    }
    return found;
  }
};

// The output queue of a linear Run with one zero-copy loan credit, holding these frames.
std::shared_ptr<simaai::neat::runtime::RunCore>
one_loan_linear_core(std::initializer_list<int> frame_ids) {
  using namespace simaai::neat;
  auto core = std::make_shared<runtime::RunCore>();
  core->pipeline.supports_pull = true;
  core->pipeline.stream_opt.holder_loan_sample_window = 1;
  core->holder_loan_gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  for (const int id : frame_ids) {
    core->pipeline.out_queue.push_back(make_legacy_device_gst_sample(id));
  }
  return core;
}

void require_loan_stall_warns_once_per_stall() {
  using namespace simaai::neat;
  const std::string warning =
      "[WARN] Run::pull (graph segment 3): zero-copy output loan credits exhausted";
  const std::string limits = "(sample_requires=1 holder, credit_limit=1, in_flight=1, "
                             "output_window=1); release older zero-copy outputs and retry";
  const std::string remedy =
      "Raising RunOptions.queue_depth also "
      "deepens input and edge queues. Use OutputMemory::Owned only when CPU copies are "
      "acceptable and no output needs DSP placement.";

  auto core = one_loan_linear_core({1, 2, 3});
  core->pipeline.loan_stall_warn_after = std::chrono::milliseconds(100);
  core->pipeline.loan_stall_label = "graph segment 3";
  CapturedStderr captured;
  PullError error;
  Sample held;
  require(core->pull(0, held, &error) == PullStatus::Ok, "first output must take the only loan");

  Sample blocked;
  require(core->pull(300, blocked, &error) == PullStatus::Timeout &&
              core->pipeline.out_queue.size() == 2U,
          "a loan stall must keep timing out without consuming the queued output");
  require(captured.count(warning) == 1, "a loan stall past the threshold must warn once");
  require(captured.count(limits) == 1 && captured.count(remedy) == 1,
          "the loan-stall warning must report the gate's limits and how to raise them");
  require(core->pull(300, blocked, &error) == PullStatus::Timeout && captured.count(warning) == 1,
          "a continuing loan stall must not warn again");

  held = Sample{};
  require(core->pull(1000, held, &error) == PullStatus::Ok,
          "releasing the held output must let the stalled pull recover");
  require(core->pull(300, blocked, &error) == PullStatus::Timeout && captured.count(warning) == 2,
          "a new loan stall after recovery must warn again");
}

void require_graph_output_loan_stall_warns_once_per_stall() {
  using namespace simaai::neat;
  const std::string warning = "[WARN] Run::pull: zero-copy output loan credits exhausted";
  constexpr graph::NodeId kSinkNode = 7;

  auto core = std::make_shared<runtime::RunCore>();
  core->graph_execution_ = std::make_unique<runtime::ExecutionGraphRuntime>();
  runtime::Endpoint endpoint;
  endpoint.kind = runtime::Endpoint::Kind::GraphSink;
  endpoint.node = kSinkNode;
  core->graph_execution_->plan.default_output = endpoint;
  auto sink = std::make_shared<runtime::GraphSinkQueue>();
  core->graph_execution_->sinks[kSinkNode] = sink;
  core->pipeline.loan_stall_warn_after = std::chrono::milliseconds(100);
  // ZeroCopy output: the app keeps the loaned sample instead of an owned copy.
  core->pipeline.stream_opt.copy_output = false;
  core->holder_loan_gate = std::make_shared<pipeline_internal::HolderLoanGate>(1);
  core->graph_execution_->plan.named_outputs.emplace("out", endpoint);
  MeasureOptions options;
  options.include_edge_latency = true;
  auto window = run_internal::start_measurement_on_core(core, options);
  for (const int id : {1, 2, 3}) {
    sink->push(runtime::RuntimeSinkQueueMsg{make_legacy_device_gst_sample(id)});
  }
  CapturedStderr captured;
  PullError error;
  Sample held;
  require(core->pull(0, held, &error) == PullStatus::Ok && core->holder_loan_gate->inflight() == 1,
          "first graph output must take the only loan");

  Sample blocked;
  require(core->pull(300, blocked, &error) == PullStatus::Timeout && sink->size() == 2U,
          "a graph output loan stall must keep timing out without consuming the queued output");
  require(captured.count(warning) == 1, "a graph output loan stall must warn once");
  require(core->pull(300, blocked, &error) == PullStatus::Timeout && captured.count(warning) == 1,
          "a continuing graph output loan stall must not warn again");

  held = Sample{};
  require(core->pull_named_output("out", 5000, held, &error) == PullStatus::Ok,
          "releasing the held graph output must let the stalled pull recover");
  const auto report = window.stop();
  const auto row =
      std::find_if(report.edge_latency.begin(), report.edge_latency.end(),
                   [](const auto& e) { return e.attribution_source == "graph_sink_queue"; });
  require(row != report.edge_latency.end(), "missing loan queue measurement");
  require(row->samples == 2 && row->max_ms >= 500 && report.outputs == 2 &&
              report.counters.outputs_ready == 3 && report.frame_gap.count == 1,
          "loan retries must span the wait but count once, got " + std::to_string(row->samples));
  require(core->pull(300, blocked, &error) == PullStatus::Timeout && captured.count(warning) == 2,
          "a new graph output loan stall after recovery must warn again");
}

void require_internal_loan_retry_counts_once() {
  using namespace simaai::neat;
  graph::Graph g;
  const auto node = g.add(graph::nodes::FanOutNode({"out"}));
  graph::GraphRunOptions opt;
  opt.pipeline.queue_depth = 1;
  opt.pipeline.output_memory = OutputMemory::ZeroCopy;
  auto run = graph::build(std::move(g), opt);
  const auto output = run.output(node);
  MeasureOptions measure;
  measure.include_edge_latency = true;
  auto scope = run.start_measurement(measure);
  std::vector<Sample> held;
  for (int id = 1; id <= 3; ++id) {
    require(run.push(node, make_legacy_device_gst_sample(id)), "internal loan input");
    held.push_back(output.pull_or_throw(5000));
  }
  require(run.push(node, make_legacy_device_gst_sample(4)), "internal stalled input");
  require(!output.pull(200) && !output.pull(200), "three held loans must stall the next pull");
  held.clear();
  require(output.pull_or_throw(5000).frame_id == 4, "internal retry lost its frame");
  const auto report = scope.stop();
  run.stop();
  const auto sink =
      std::find_if(report.edge_latency.begin(), report.edge_latency.end(),
                   [](const auto& e) { return e.attribution_source == "graph_sink_queue"; });
  require(sink != report.edge_latency.end() && sink->samples == 4 && report.outputs == 4 &&
              report.counters.outputs_ready == 4 && report.frame_gap.count == 3,
          "internal loan retries must not duplicate sink handoffs");
}

void require_owned_sibling_bypasses_dsp_loan_gate(int depth, int expected) {
  using namespace simaai::neat;
  ScopedEnv output_default("SIMA_OUTPUT_MEMORY_DEFAULT", "owned");
  runtime::ExecutionGraphPlan plan;
  for (const auto placement : {OutputPlacement::DSP, OutputPlacement::Auto}) {
    const auto id = static_cast<graph::NodeId>(plan.pipeline_segments.size());
    const std::string name = placement == OutputPlacement::DSP ? "dsp" : "owned";
    auto output = OutputOptions::EveryFrame(4);
    output.placement = placement;
    auto& segment = plan.pipeline_segments.emplace_back();
    segment.id = id;
    segment.nodes.push_back(nodes::Output(name, output));
    segment.node_ids.push_back(id);
    segment.boundary.direct_graph_sink = true;
    plan.named_outputs.emplace(name, runtime::Endpoint{runtime::Endpoint::Kind::GraphSink, id});
  }
  runtime::RunCoreStartOptions start;
  start.run_options.preset = RunPreset::Realtime;
  start.run_options.queue_depth = depth;
  start.graph_options = runtime::graph_runtime_options_from_run_options(start.run_options);
  auto core = runtime::RunCore::start(std::move(plan), std::move(start));
  const auto enqueue = [&](graph::NodeId sink, int frame_id) {
    require(
        core->graph_execution().sinks.at(sink)->try_push({make_legacy_device_gst_sample(frame_id)}),
        "fixture could not queue a distinct device holder");
  };

  require(core->holder_loan_gate && core->holder_loan_gate->credit_limit() == expected,
          "unexpected shared loan window on Realtime");
  PullError error;
  std::vector<Sample> held(expected);
  for (auto& sample : held) {
    enqueue(0, 1);
    require(core->pull_named_output("dsp", 0, sample, &error) == PullStatus::Ok,
            "DSP output should take an available loan");
  }
  require(core->holder_loan_gate->inflight() == expected, "DSP outputs must exhaust the loan gate");
  enqueue(0, 2);
  enqueue(1, 3);
  Sample owned;
  require(core->pull_named_output("owned", 0, owned, &error) == PullStatus::Ok &&
              owned.frame_id == 3 && owned.tensors.size() == 1 &&
              holds_system_memory_copy(owned.tensors.front()),
          "owned sibling must deliver a CPU copy while DSP loans are exhausted");
  Sample next;
  require(core->pull_named_output("dsp", 0, next, &error) == PullStatus::Timeout,
          "another DSP output must still wait for a loan");
  held.front() = {};
  require(core->pull_named_output("dsp", 0, next, &error) == PullStatus::Ok && next.frame_id == 2,
          "releasing a DSP loan must recover the queued output");
}

// Starts a graph whose producer fragments feed RealtimeLatestByStream links, then checks that the
// compiled topology keeps each producer a separate graph-internal segment with a loan gate.
struct RealtimeLoanGraph {
  enum class Producers {
    Inputs,  // Two pushed Input + Queue fragments joined into one Output.
    Mixed,   // A seeded Input + Queue and a self-driven videotestsrc + Queue, joined the same way.
    Combine, // Two videotestsrc + Queue fragments joined by a RoundRobin graphs::Combine.
    FanOut,  // One seeded Input + Queue fragment feeding "detections" and "preview".
  };

  static simaai::neat::GraphLinkOptions realtime(int per_stream = -1, int total = -1) {
    simaai::neat::GraphLinkOptions options;
    options.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
    options.max_inflight_per_stream = per_stream;
    options.max_inflight_total = total;
    return options;
  }

  struct Spec {
    simaai::neat::RunPreset preset = simaai::neat::RunPreset::Realtime;
    std::optional<int> depth{};
    simaai::neat::RunMode mode = simaai::neat::RunMode::Async;
    Producers producers = Producers::Inputs;
    // The first producer's edge, or the FanOut's "detections" branch.
    simaai::neat::GraphLinkOptions link = realtime();
    // The second producer's edge; defaults to link.
    std::optional<simaai::neat::GraphLinkOptions> second_link{};
    simaai::neat::OutputOptions preview = simaai::neat::OutputOptions::Latest();
    simaai::neat::GraphLinkOptions preview_link{};
  };

  ScopedEnv synchronous_teardown{"SIMA_GST_TEARDOWN_DEFER_NO_FLUSH", "0"};
  ScopedEnv no_async_teardown{"SIMA_GST_TEARDOWN_ASYNC", "0"};
  std::shared_ptr<simaai::neat::runtime::RunCore> parent;
  std::vector<std::shared_ptr<simaai::neat::runtime::RunCore>> producers;

  ~RealtimeLoanGraph() {
    if (parent)
      parent->close();
  }

  void start(const Spec& spec) {
    using namespace simaai::neat;
    using Kind = runtime::DownstreamTarget::Kind;
    constexpr auto latest = GraphLinkPolicy::RealtimeLatestByStream;
    gst_init(nullptr, nullptr);

    // Two sources joined directly into one Output are fused into one mux and leave no producer
    // segment, so each direct fan-in keeps a pushed producer.
    const auto make_producer = [&](const std::string& name, bool pushed) {
      Graph producer(name);
      if (pushed) {
        producer.add(nodes::Input(name));
      } else {
        producer.add(nodes::Custom("videotestsrc num-buffers=1 pattern=black ! "
                                   "video/x-raw,format=RGB,width=32,height=24,framerate=30/1",
                                   InputRole::Source));
      }
      producer.add(nodes::Queue());
      if (spec.producers == Producers::Combine)
        producer.add(nodes::Output(name));
      return producer;
    };

    Graph app;
    Graph detections("detections");
    if (spec.producers != Producers::Combine)
      detections.add(nodes::Output("detections", OutputOptions::EveryFrame(4)));
    const auto connect = [&](const Graph& from, const Graph& to, const GraphLinkOptions& link) {
      if (link.policy == GraphLinkPolicy::Default)
        app.connect(from, to);
      else
        app.connect(from, to, link);
    };
    const auto first = make_producer("left", spec.producers != Producers::Combine);
    if (spec.producers == Producers::FanOut) {
      Graph preview("preview");
      preview.add(nodes::Output("preview", spec.preview));
      connect(first, detections, spec.link);
      connect(first, preview, spec.preview_link);
    } else {
      const auto second = make_producer("right", spec.producers == Producers::Inputs);
      if (spec.producers == Producers::Combine)
        detections = graphs::Combine({"left", "right"}, "detections", CombinePolicy::RoundRobin);
      connect(first, detections, spec.link);
      connect(second, detections, spec.second_link.value_or(spec.link));
    }

    RunOptions options;
    options.preset = spec.preset;
    options.output_memory = OutputMemory::ZeroCopy;
    if (spec.depth)
      options.queue_depth = *spec.depth;
    const auto frame =
        sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
    std::optional<Sample> seed;
    if (spec.producers == Producers::Mixed || spec.producers == Producers::FanOut)
      seed = frame;
    auto plan = runtime::compile_public_graph(app, options, seed);
    runtime::RunCoreStartOptions start_options;
    start_options.run_options = options;
    start_options.mode = spec.mode;
    start_options.graph_options =
        runtime::graph_runtime_options_from_run_options(options, {}, spec.mode);
    start_options.allow_startup_preflight = false;
    start_options.seed = std::move(seed);
    parent = runtime::RunCore::start(std::move(plan), std::move(start_options));
    if (!parent || !parent->graph_execution_ || parent->graph_execution().plan.edges.empty())
      throw std::runtime_error("fixture bypassed graph startup or produced no runtime edges");
    if (spec.producers == Producers::Inputs) {
      // Two pushed producers have no default input to seed; each first push builds its segment.
      for (const char* name : {"left", "right"})
        if (!parent->push_named_samples(name, frame))
          throw std::runtime_error(std::string("first push to ") + name + " failed");
      for (int i = 0; i < 2; ++i) {
        Sample delivered;
        PullError error;
        if (parent->pull_named_output("detections", 5000, delivered, &error) != PullStatus::Ok)
          throw std::runtime_error("first pushed frame was not delivered: " + error.message);
      }
    }

    const auto& execution = parent->graph_execution();
    const auto& compiled = execution.plan;
    std::optional<graph::NodeId> fanout;
    std::optional<graph::NodeId> scheduler;
    std::ostringstream topology;
    topology << "stages=";
    for (const auto& stage : compiled.stage_nodes) {
      if (!stage.node)
        continue;
      topology << stage.node->kind() << "(" << stage.node_id << ") ";
      if (stage.node->kind() == "FanOut")
        fanout = stage.node_id;
      if (stage.node->kind() == "StreamScheduler")
        scheduler = stage.node_id;
    }
    topology << "edges=";
    for (const auto& edge : compiled.edges)
      topology << "[" << edge.from << "->" << edge.to
               << (edge.link_options.policy == latest ? " realtime] " : " default] ");
    topology << "links=";
    for (const auto& link : execution.realtime_links)
      topology << static_cast<int>(link->downstream().kind) << ":" << link->downstream().index
               << " ";
    const auto check = [&](bool ok, const std::string& message) {
      if (!ok)
        throw std::runtime_error(message + "; found " + topology.str());
    };

    for (const auto& pipe : execution.pipelines) {
      if (!pipe || !pipe->seg.boundary.graph_internal_output)
        continue;
      check(pipe->run_core && pipe->run_core->holder_loan_gate,
            "internal producer did not start with a holder loan gate");
      check(pipe->seg.output_edges.size() == 1U, "expected one lowered producer edge");
      const auto& edge = compiled.edges.at(pipe->seg.output_edges.front());
      if (spec.producers == Producers::FanOut) {
        check(fanout && edge.to == *fanout && edge.link_options.policy == GraphLinkPolicy::Default,
              "expected a Default producer-to-FanOut trunk");
      } else {
        check(edge.link_options.policy == latest, "expected a realtime producer edge");
        if (spec.producers == Producers::Combine)
          check(scheduler && edge.to == *scheduler, "producer edge must enter StreamScheduler");
      }
      producers.push_back(pipe->run_core);
    }
    const std::size_t producer_count = spec.producers == Producers::FanOut ? 1U : 2U;
    check(producers.size() == producer_count,
          "expected " + std::to_string(producer_count) + " internal producers");
    check(fanout.has_value() == (spec.producers == Producers::FanOut), "unexpected FanOut");

    // Each producer edge, or FanOut branch, reaches the link its policy asks for.
    std::size_t expected_links = 0;
    switch (spec.producers) {
    case Producers::Inputs:
    case Producers::Mixed:
      expected_links = 1;
      break;
    case Producers::Combine:
      // One link per scheduler input port, plus the scheduler's own realtime edge to its Output.
      expected_links = 3;
      break;
    case Producers::FanOut:
      expected_links =
          (spec.link.policy == latest ? 1U : 0U) + (spec.preview_link.policy == latest ? 1U : 0U);
      for (const auto& [name, policy] : {std::pair{"detections", spec.link.policy},
                                         std::pair{"preview", spec.preview_link.policy}}) {
        const auto output = compiled.named_outputs.find(name);
        check(output != compiled.named_outputs.end() &&
                  std::count_if(compiled.edges.begin(), compiled.edges.end(),
                                [&](const auto& edge) {
                                  return edge.from == *fanout && edge.to == output->second.node &&
                                         edge.link_options.policy == policy;
                                }) == 1,
              std::string("unexpected FanOut branch policy for ") + name);
      }
      break;
    }
    check(execution.realtime_links.size() == expected_links,
          "expected " + std::to_string(expected_links) + " realtime links");
    std::size_t scheduler_links = 0;
    std::size_t sink_links = 0;
    for (const auto& link : execution.realtime_links) {
      const auto& target = link->downstream();
      if (target.kind == Kind::StageGroup && scheduler &&
          execution.stage_groups.at(target.index).node_id == *scheduler)
        ++scheduler_links;
      else if (target.kind == Kind::GraphSink)
        ++sink_links;
    }
    const std::size_t expected_scheduler_links = spec.producers == Producers::Combine ? 2U : 0U;
    check(scheduler_links == expected_scheduler_links &&
              sink_links == expected_links - expected_scheduler_links,
          "expected " + std::to_string(expected_scheduler_links) +
              " realtime links into StreamScheduler and the rest into the graph sink");
    if (spec.mode == RunMode::Sync)
      check(parent->graph_options.edge_queue == 1U, "Sync must resolve an edge queue of one");
    // The link publishes a frame before it counts it, so a pulled startup frame may be uncounted.
    if (spec.producers == Producers::Inputs)
      wait_for("counting both startup frames", [&] { return stats().scheduled == 2U; });
  }

  // A device frame as the first producer emits it. Frames pushed through an Input carry its name
  // as stream id, which the realtime link needs to key the frame's admission credit.
  static simaai::neat::Sample pushed_frame(int id) {
    auto sample = make_legacy_device_gst_sample(id);
    sample.stream_id = "left";
    return sample;
  }

  void inject(simaai::neat::Sample sample) const {
    auto& pipeline = producers.front()->pipeline;
    {
      std::lock_guard lock(pipeline.out_mu);
      pipeline.out_queue.push_back(std::move(sample));
    }
    pipeline.out_cv.notify_all();
  }

  bool output_empty() const {
    auto& pipeline = producers.front()->pipeline;
    std::lock_guard lock(pipeline.out_mu);
    return pipeline.out_queue.empty();
  }

  simaai::neat::runtime::RealtimeLatestLink::Stats stats() const {
    return parent->graph_execution().realtime_links.front()->stats();
  }

  std::string state() const {
    const auto& gate = producers.front()->holder_loan_gate;
    const auto link = stats();
    std::ostringstream message;
    message << "gate inflight=" << gate->inflight() << ", credit_limit=" << gate->credit_limit()
            << ", out_queue.empty=" << output_empty() << ", link offered=" << link.offered
            << ", scheduled=" << link.scheduled << ", overwritten=" << link.overwritten
            << ", ready=" << link.ready << ", credit_inflight=" << link.credit_inflight
            << ", credit_limit=" << link.credit_limit
            << ", no_credit_skips=" << link.no_credit_skips
            << ", dispatch_failed=" << link.dispatch_failed
            << ", credit_registered=" << link.credit_registered
            << ", released_by_output=" << link.credit_released_by_output
            << ", released_without_output=" << link.credit_released_without_output
            << ", missing_key=" << link.credit_missing_key;
    return message.str();
  }

  template <class Predicate> void wait_for(const std::string& step, Predicate&& ready) const {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
      if (std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error(step + " timed out, " + state());
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
};

// Each producer's loan window covers what its realtime links can hold of it, while the public
// output gate keeps its own formula. Failing rows are collected and reported together.
void require_realtime_links_size_producer_loan_windows() {
  using namespace simaai::neat;
  using Fixture = RealtimeLoanGraph;
  using Producers = Fixture::Producers;
  // Expected windows use the total cap Core derives, not one set by the environment.
  ScopedEnv derived_total("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", nullptr);
  std::vector<std::string> failures;

  const auto check = [&](const std::string& row, int expected, const Fixture::Spec& spec = {}) {
    const std::string prefix = "row " + row + ": ";
    try {
      Fixture fixture;
      fixture.start(spec);
      for (std::size_t i = 0; i < fixture.producers.size(); ++i) {
        const auto& producer = fixture.producers[i];
        const auto& stream = producer->pipeline.stream_opt;
        const int arity = stream.holder_loan_per_sample_arity;
        const int credits = producer->holder_loan_gate->credit_limit();
        if (!stream.holder_loan_credits_auto || stream.copy_output || arity < 1 ||
            stream.holder_loan_sample_window != expected || credits != expected * arity ||
            stream.holder_loan_credits != expected * arity) {
          std::ostringstream failure;
          failure << prefix << "expected window " << expected << " got "
                  << stream.holder_loan_sample_window << ", credits " << credits << " expected "
                  << expected * arity << ", configured credits " << stream.holder_loan_credits
                  << ", arity " << arity << ", producer " << i << ", automatic "
                  << stream.holder_loan_credits_auto << ", copy " << stream.copy_output;
          failures.push_back(failure.str());
        }
      }

      const auto& parent = fixture.parent;
      auto public_stream =
          session_build_make_stream_options(parent->graph_options.pipeline, spec.mode);
      public_stream.public_output_contract = true;
      session_build_finalize_public_zero_copy_holder_loan_credits(public_stream);
      const auto& actual = parent->pipeline.stream_opt;
      const int public_credits =
          parent->holder_loan_gate ? parent->holder_loan_gate->credit_limit() : 0;
      if (actual.holder_loan_sample_window != public_stream.holder_loan_sample_window ||
          actual.holder_loan_credits != public_stream.holder_loan_credits ||
          public_credits != public_stream.holder_loan_credits) {
        std::ostringstream failure;
        failure << prefix << "expected public window " << public_stream.holder_loan_sample_window
                << " got " << actual.holder_loan_sample_window << ", credits " << public_credits
                << " expected " << public_stream.holder_loan_credits;
        failures.push_back(failure.str());
      }
    } catch (const std::exception& error) {
      failures.push_back(prefix + error.what());
    }
  };

  // Rows of the plan's table. Two pushed producers into one Output is both row 1 and row 10.
  check("1/10", 6);
  for (const int depth : {2, 3, 4})
    check("2 d" + std::to_string(depth), 6, {.depth = depth});
  check("3 Balanced", 6, {.preset = RunPreset::Balanced});
  check("3 Reliable", 10, {.preset = RunPreset::Reliable});
  check("4 PS1", 4, {.link = Fixture::realtime(1)});
  check("4 PS2", 4, {.link = Fixture::realtime(2)});
  check("5", 4, {.link = Fixture::realtime(4, 2)});
  check("6", 8, {.depth = 4, .link = Fixture::realtime(6, 24)});
  check("7", 6, {.link = Fixture::realtime(4091, 4)});
  check("8", 10, {.link = Fixture::realtime(4091)});
  {
    ScopedEnv no_global("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", "0");
    // A retention the output pool cannot hold keeps the tune's window; one that fits is used.
    check("9", 4, {.link = Fixture::realtime(4091)});
    check("9 fits", 4032, {.link = Fixture::realtime(4030)});
    check("9 over", 4, {.link = Fixture::realtime(4031)});
  }
  check("9a total 4", 6, {.link = Fixture::realtime(INT_MAX, 4)});
  check("9a total 8", 10, {.link = Fixture::realtime(INT_MAX, 8)});
  check("9b", 4, {.link = Fixture::realtime(INT_MAX)});
  check("11", 4, {.link = Fixture::realtime(2), .second_link = Fixture::realtime(4)});

  check("13", 11, {.producers = Producers::FanOut});
  check("14", 11, {.producers = Producers::FanOut, .preview = OutputOptions::EveryFrame(16)});
  check("15", 14, {.producers = Producers::FanOut, .preview_link = Fixture::realtime()});
  check("16 Balanced", 15, {.preset = RunPreset::Balanced, .producers = Producers::FanOut});
  check("16 Reliable", 23, {.preset = RunPreset::Reliable, .producers = Producers::FanOut});
  check("17", 4, {.producers = Producers::FanOut, .link = GraphLinkOptions{}});
  check("18", 256, {.depth = 0});
  check("19", 6, {.mode = RunMode::Sync, .producers = Producers::Mixed});
  check("20", 6, {.producers = Producers::Mixed});
  check("21", 6, {.producers = Producers::Combine});

  if (!failures.empty()) {
    std::ostringstream message;
    message << "Realtime producer loan window failures";
    for (const auto& failure : failures)
      message << "\n" << failure;
    throw std::runtime_error(message.str());
  }
}

// The link admits the per-stream cap of one producer's frames into a sink that is not pulled yet.
// The producer must keep pulling: the next frame waits as the link's pending sample and newer
// frames replace it, without waiting on the producer's own loan gate.
void require_full_realtime_link_keeps_producer_pulling() {
  using namespace simaai::neat;
  // Expected windows use the total cap Core derives, not one set by the environment.
  ScopedEnv derived_total("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", nullptr);
  RealtimeLoanGraph fixture;
  fixture.start({});
  const auto& gate = fixture.producers.front()->holder_loan_gate;
  const auto& execution = fixture.parent->graph_execution();
  const auto& sink = execution.sinks.at(execution.plan.named_outputs.at("detections").node);
  // Counters include the frames that built both producers.
  const auto before = fixture.stats();
  const auto offered = [&] { return fixture.stats().offered - before.offered; };
  const auto scheduled = [&] { return fixture.stats().scheduled - before.scheduled; };
  const auto overwritten = [&] { return fixture.stats().overwritten - before.overwritten; };

  for (int id = 1; id <= 4; ++id) {
    fixture.inject(RealtimeLoanGraph::pushed_frame(id));
    fixture.wait_for("admitting frame " + std::to_string(id), [&] {
      return scheduled() == static_cast<std::uint64_t>(id) && gate->inflight() == id &&
             fixture.output_empty() && sink->size() == static_cast<std::size_t>(id);
    });
  }

  // Keep all four admitted frames in the sink while newer offers replace the pending frame.
  for (int id = 5; id <= 7; ++id) {
    fixture.inject(RealtimeLoanGraph::pushed_frame(id));
    fixture.wait_for("pending frame " + std::to_string(id), [&] {
      return offered() == static_cast<std::uint64_t>(id) && scheduled() == 4U &&
             overwritten() == static_cast<std::uint64_t>(id - 5) && gate->inflight() == 5 &&
             fixture.output_empty() && sink->size() == 4U;
    });
  }

  for (const int expected : {1, 2, 3, 4, 7}) {
    Sample output;
    PullError error;
    const PullStatus status = fixture.parent->pull_named_output("detections", 5000, output, &error);
    if (status != PullStatus::Ok || output.frame_id != expected) {
      std::ostringstream failure;
      failure << "expected frame " << expected << " got " << output.frame_id << ", pull status "
              << static_cast<int>(status) << ", " << error.message << ", " << fixture.state();
      throw std::runtime_error(failure.str());
    }
  }
  fixture.wait_for("releasing all producer loans", [&] { return gate->inflight() == 0; });
}

// Several Sample::stream_id values through one producer edge are outside the window's scope: each
// key gets its own lane, but the producer keeps the window graph start sized for one key. The
// FanOut branch is a single-edge link with no other traffic, so its lanes are exactly these keys'.
void require_multiplexed_stream_ids_keep_static_window() {
  using namespace simaai::neat;
  // Expected windows use the total cap Core derives, not one set by the environment.
  ScopedEnv derived_total("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", nullptr);
  RealtimeLoanGraph fixture;
  fixture.start({.producers = RealtimeLoanGraph::Producers::FanOut});
  const auto& producer = fixture.producers.front();
  const auto& stream = producer->pipeline.stream_opt;
  const int window = stream.holder_loan_sample_window;
  const int credits = producer->holder_loan_gate->credit_limit();
  const auto before = fixture.stats();

  for (int id = 1; id <= 2; ++id) {
    auto sample = make_legacy_device_gst_sample(id);
    sample.stream_id = id == 1 ? "a" : "b";
    fixture.inject(std::move(sample));
    fixture.wait_for("scheduling multiplexed frame " + std::to_string(id), [&] {
      return fixture.stats().scheduled - before.scheduled == static_cast<std::uint64_t>(id) &&
             fixture.output_empty();
    });
  }

  // Two per-key lanes of 4 and a global lane recomputed for two streams: min(4 * 2, 8).
  const auto link = fixture.stats();
  if (link.credit_limit != 4U + 4U + 8U || stream.holder_loan_sample_window != window ||
      producer->holder_loan_gate->credit_limit() != credits || credits != window) {
    std::ostringstream failure;
    failure << "two stream keys must give 4 + 4 + 8 link credits and keep the startup window "
            << window << ", current window " << stream.holder_loan_sample_window
            << ", startup credits " << credits << ", " << fixture.state();
    throw std::runtime_error(failure.str());
  }
  for (const auto& [id, key] : {std::pair{1, "a"}, std::pair{2, "b"}}) {
    Sample output;
    require(fixture.parent->pull_named_output("detections", 5000, output) == PullStatus::Ok &&
                output.frame_id == id && output.stream_id == key,
            "the scheduled samples must be the injected multiplexed frames");
  }
}

// A sample with two device holders uses one window slot and two holder credits.
void require_holder_arity_scales_realtime_window() {
  using namespace simaai::neat;
  // Expected windows use the total cap Core derives, not one set by the environment.
  ScopedEnv derived_total("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", nullptr);
  RealtimeLoanGraph fixture;
  fixture.start({});
  const auto before = fixture.stats();
  auto sample = RealtimeLoanGraph::pushed_frame(1);
  auto second = make_legacy_device_gst_sample(2);
  sample.tensors.push_back(std::move(second.tensors.front()));
  require(pipeline_internal::count_distinct_device_gstsample_holders(sample) == 2,
          "the fixture sample must carry two distinct device holders");

  fixture.inject(std::move(sample));
  fixture.wait_for("offering the two-holder sample", [&] {
    return fixture.stats().scheduled - before.scheduled == 1U && fixture.output_empty();
  });

  const auto& producer = fixture.producers.front();
  const auto& stream = producer->pipeline.stream_opt;
  // The loan raises the gate's limit and leaves the build-time options unchanged.
  if (stream.holder_loan_sample_window != 6 || producer->holder_loan_gate->credit_limit() != 12) {
    std::ostringstream failure;
    failure << "expected window 6 and 12 credits, got window " << stream.holder_loan_sample_window
            << ", configured arity " << stream.holder_loan_per_sample_arity << " and credits "
            << stream.holder_loan_credits << ", " << fixture.state();
    throw std::runtime_error(failure.str());
  }
  Sample output;
  require(fixture.parent->pull_named_output("detections", 5000, output) == PullStatus::Ok &&
              output.frame_id == 1 && output.tensors.size() == 2U,
          "the scheduled sample must be the injected two-holder frame");
}

// A raised window grows an accelerator stage's output pool by the same amount, keeps a larger
// reservation, and the largest window graph start sets still fits at 64 execution slots.
void require_realtime_window_fits_kernel_runner_budget() {
  using namespace simaai::neat;
  ScopedEnv output_default("SIMA_OUTPUT_MEMORY_DEFAULT", nullptr);
  RunOptions options;
  options.preset = RunPreset::Realtime;
  options.output_memory = OutputMemory::ZeroCopy;
  options.queue_depth = 2;
  auto stream = session_build_make_stream_options(options, RunMode::Async);
  BuildResult build;
  session_build_initialize_kernel_runner_budget(&build, nullptr);
  require(build.kernel_runner_capacity == 4, "expected four kernel-runner execution slots");

  const auto reserve = [&](int window) {
    stream.holder_loan_sample_window = window;
    session_build_reserve_kernel_runner_outputs(build, stream);
    return build.kernel_runner_output_pool_capacity;
  };

  require(reserve(4) == 9U, "depth two must initially reserve nine output carriers");
  require(reserve(6) == 11U, "six retained frames must raise the pool from nine to eleven");
  options.queue_depth = 4;
  stream = session_build_make_stream_options(options, RunMode::Async);
  require(stream.holder_loan_sample_window == 6 && reserve(6) == 11U && reserve(6) == 11U,
          "depth four must keep its eleven-carrier reservation");
  require(reserve(11) == 16U, "eleven retained frames must reserve sixteen output carriers");
  build.kernel_runner_output_pool_capacity = 20;
  require(reserve(6) == 20U, "a larger existing output reservation must survive tuning");
  require(build.kernel_runner_capacity == 4, "retention must preserve execution concurrency");

  build.kernel_runner_capacity = 64;
  constexpr int max_window = 4097 - 64 - 1;
  require(reserve(max_window) == 4097U,
          "the largest realtime window must fit at maximum execution capacity");
  bool rejected = false;
  try {
    (void)reserve(max_window + 1);
  } catch (const std::runtime_error& error) {
    rejected = std::string(error.what()).find("kernel-runner.output-pool") != std::string::npos;
  }
  require(rejected, "one frame above the largest window must fail with kernel-runner.output-pool");
}

// The window floor only applies to automatic credits on zero-copy outputs.
void require_realtime_window_tune_guards() {
  using namespace simaai::neat;
  InputStreamOptions manual;
  manual.copy_output = false;
  manual.holder_loan_credits_auto = false;
  manual.holder_loan_credits = 3;
  manual.holder_loan_sample_window = 1;
  session_build_tune_internal_zero_copy_holder_window(manual, 6U, true);
  require(manual.holder_loan_credits == 3 && manual.holder_loan_sample_window == 1,
          "internal tuning must preserve manual holder credits and window");

  InputStreamOptions copied;
  copied.copy_output = true;
  copied.preserve_framework_output = false;
  copied.holder_loan_credits_auto = true;
  copied.holder_loan_sample_window = 1;
  copied.holder_loan_credits = 0;
  session_build_tune_internal_zero_copy_holder_window(copied, 6U, true);
  require(copied.holder_loan_sample_window == 1 && copied.holder_loan_credits == 0,
          "copied outputs must not acquire automatic holder credits or a larger window");
}

template <class Cleanup> struct ScopeExit {
  Cleanup cleanup;
  ~ScopeExit() {
    cleanup();
  }
};

// Polls a counter that another thread advances; the bound only stops a hang.
template <class Predicate> void wait_for(Predicate&& reached, const char* what) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!reached()) {
    require(std::chrono::steady_clock::now() < deadline, what);
    std::this_thread::yield();
  }
}

// Takes the result of another thread's pull; the bound only turns a hang into a failure.
template <class Result> Result ready_within(std::future<Result>& pending, const char* what) {
  require(pending.wait_for(std::chrono::seconds(10)) == std::future_status::ready, what);
  return pending.get();
}

void require_linear_loan_wait_ends_on_stop_not_end_of_stream() {
  using namespace simaai::neat;
  for (const bool stop : {true, false}) {
    auto core = one_loan_linear_core({1, 12});
    Sample held;
    PullError first_error;
    require(core->pull(0, held, &first_error) == PullStatus::Ok,
            "first output must take the only loan");
    const auto stalled = [&] {
      std::lock_guard lock(core->pipeline.out_mu);
      return core->pipeline.loan_stall.since.has_value();
    };
    const auto queued = [&] {
      std::lock_guard lock(core->pipeline.out_mu);
      return core->pipeline.out_queue.size();
    };
    auto waiting = std::async(std::launch::async, [&] {
      Sample sample;
      PullError error;
      const auto status = core->pull(-1, sample, &error);
      return std::tuple{status, sample.frame_id, error};
    });
    const ScopeExit cleanup{[&] {
      held = Sample{};
      core->stop();
    }};
    wait_for(stalled, "the linear pull never waited for a loan");
    const auto pulled = core->outputs_pulled.load();
    if (stop) {
      core->stop();
      const auto [status, frame_id, error] =
          ready_within(waiting, "stop must end a loan-stalled linear pull");
      require(status == PullStatus::Error && error.code == error_codes::kRuntimePull &&
                  error.message.find("release older zero-copy outputs and retry") !=
                      std::string::npos,
              "a stop must report the linear loan wait it ended");
      require(queued() == 1U && core->outputs_pulled.load() == pulled,
              "a stop must leave the stalled frame queued and not count it as pulled");
      continue;
    }
    // What the stream's end-of-stream callback does once the input is closed.
    {
      std::lock_guard lock(core->pipeline.in_mu);
      core->pipeline.input_closed = true;
      core->stop_requested.store(true);
    }
    core->pipeline.out_cv.notify_all();
    // Two stall reports after end of stream: the first retry after it did not return.
    for (int retry = 0; retry < 2; ++retry) {
      {
        std::lock_guard lock(core->pipeline.out_mu);
        core->pipeline.loan_stall = {};
      }
      wait_for(stalled, "end of stream must not end the loan wait");
    }
    held = Sample{};
    const auto [status, frame_id, error] =
        ready_within(waiting, "a free loan must end the wait after end of stream");
    require(status == PullStatus::Ok && frame_id == 12 && core->outputs_pulled.load() == pulled + 1,
            "the stalled frame must arrive once a loan is free after end of stream");
    Sample after;
    PullError after_error;
    require(core->pull(0, after, &after_error) == PullStatus::Closed,
            "the frame must be delivered exactly once before Closed");
  }
}

// One DSP output whose loans the application holds, so the next pull of it stalls.
struct StalledDspOutput {
  std::shared_ptr<simaai::neat::runtime::RunCore> core;
  std::shared_ptr<simaai::neat::runtime::GraphSinkQueue> sink;
  std::vector<simaai::neat::Sample> held;

  StalledDspOutput() {
    using namespace simaai::neat;
    runtime::ExecutionGraphPlan plan;
    auto output = OutputOptions::EveryFrame(4);
    output.placement = OutputPlacement::DSP;
    auto& segment = plan.pipeline_segments.emplace_back();
    segment.id = 0;
    segment.nodes.push_back(nodes::Output("dsp", output));
    segment.node_ids.push_back(0);
    segment.boundary.direct_graph_sink = true;
    plan.named_outputs.emplace("dsp", runtime::Endpoint{runtime::Endpoint::Kind::GraphSink, 0});
    runtime::RunCoreStartOptions start;
    start.run_options.queue_depth = 1;
    start.graph_options = runtime::graph_runtime_options_from_run_options(start.run_options);
    core = runtime::RunCore::start(std::move(plan), std::move(start));
    sink = core->graph_execution().sinks.at(0);
    require(core->holder_loan_gate != nullptr, "DSP output must use the loan gate");
    held.resize(static_cast<std::size_t>(core->holder_loan_gate->credit_limit()));
    for (auto& sample : held) {
      enqueue(1);
      PullError error;
      require(pull(0, sample, error) == PullStatus::Ok, "DSP output should take an available loan");
    }
  }

  void enqueue(int frame_id) const {
    require(sink->try_push({make_legacy_device_gst_sample(frame_id)}),
            "fixture could not queue a device frame");
  }

  simaai::neat::PullStatus pull(int timeout_ms, simaai::neat::Sample& sample,
                                simaai::neat::PullError& error) const {
    return core->pull_named_output("dsp", timeout_ms, sample, &error);
  }

  std::uint64_t pops() const {
    return sink->stats().pop_count;
  }
};

void require_loan_stalled_poll_keeps_frame_across_close() {
  using namespace simaai::neat;
  StalledDspOutput run;
  run.enqueue(9);
  Sample sample;
  PullError error;
  require(run.pull(0, sample, error) == PullStatus::Timeout, "a loan-stalled poll must time out");
  run.sink->close();
  require(run.pull(0, sample, error) == PullStatus::Timeout,
          "a loan-stalled poll after close must keep the frame queued");
  run.held.back() = {};
  require(run.pull(0, sample, error) == PullStatus::Ok && sample.frame_id == 9,
          "the stalled frame must arrive once a loan is free");
  Sample after;
  require(run.pull(0, after, error) == PullStatus::Closed,
          "the output must close after its last frame");
}

void require_loan_stalled_wait_survives_close() {
  using namespace simaai::neat;
  StalledDspOutput run;
  run.enqueue(10);
  const auto first_pop = run.pops() + 1U;
  auto waiting = std::async(std::launch::async, [&] {
    Sample sample;
    PullError error;
    const auto status = run.pull(-1, sample, error);
    return std::pair{status, sample.frame_id};
  });
  const ScopeExit cleanup{[&] {
    run.held.clear();
    run.core->graph_signal_stop();
  }};
  wait_for([&] { return run.pops() >= first_pop; }, "the pull never took the stalled frame");
  run.sink->close();
  const auto retry = run.pops() + 1U;
  wait_for([&] { return run.pops() >= retry; }, "the stalled pull did not retry after close");
  run.held.back() = {};
  const auto [status, frame_id] = ready_within(waiting, "a free loan must end the wait");
  require(status == PullStatus::Ok && frame_id == 10,
          "a loan-stalled unbounded pull must deliver the frame after close");
  Sample sample;
  PullError error;
  require(run.pull(0, sample, error) == PullStatus::Closed,
          "the frame must be delivered exactly once before Closed");
}

// A loan freed during the pause before the deadline still delivers the frame. The budget is
// shorter than one retry pause. A loan freed after the deadline on a loaded board proves
// nothing, so that attempt is repeated.
void require_loan_freed_before_deadline_delivers() {
  using namespace simaai::neat;
  constexpr auto kBudget = std::chrono::milliseconds(45);
  for (int attempt = 0; attempt < 20; ++attempt) {
    StalledDspOutput run;
    run.enqueue(14);
    std::promise<std::chrono::steady_clock::time_point> started;
    auto pull_started = started.get_future();
    auto waiting = std::async(std::launch::async, [&] {
      Sample sample;
      PullError error;
      started.set_value(std::chrono::steady_clock::now());
      const auto status = run.pull(static_cast<int>(kBudget.count()), sample, error);
      return std::pair{status, sample.frame_id};
    });
    const ScopeExit cleanup{[&] {
      run.held.clear();
      run.core->graph_signal_stop();
    }};
    const auto deadline = pull_started.get() + kBudget;
    wait_for(
        [&] {
          std::lock_guard lock(run.core->graph_loan_stall_mu);
          return !run.core->graph_loan_stalls.empty();
        },
        "the pull never waited for a loan");
    run.held.back() = {};
    const bool before_deadline = std::chrono::steady_clock::now() < deadline;
    const auto [status, frame_id] = ready_within(waiting, "a finite loan wait did not return");
    if (before_deadline) {
      require(status == PullStatus::Ok && frame_id == 14,
              "a loan freed before the deadline must deliver the stalled frame");
      return;
    }
  }
  throw std::runtime_error("no loan was freed before the pull's deadline");
}

// Fails the allocation numbered `index` (from 0) that this thread makes during `call`; true if
// that allocation happened.
template <class Call> bool fail_allocation_during(long index, Call&& call) {
  allocation_failed = false;
  allocations_before_failure = index;
  try {
    call();
  } catch (const std::exception&) {
  }
  allocations_before_failure = -1;
  return allocation_failed;
}

// A pull that fails to allocate while it holds a reserved frame must not leave the slot reserved:
// a blocking pull on the closed output still ends. Each allocation of the pull fails in turn,
// until a pull makes no more.
void require_failed_allocation_releases_reserved_frame() {
  using namespace simaai::neat;
  for (long index = 0;; ++index) {
    require(index < 1000, "a pull kept allocating");
    StalledDspOutput run;
    run.held.clear();
    run.enqueue(31);
    run.sink->close();
    if (!fail_allocation_during(index, [&] {
          Sample sample;
          PullError error;
          (void)run.pull(0, sample, error);
        })) {
      std::cout << "Run::pull allocations failed in turn: " << index << '\n';
      return;
    }
    auto waiting = std::async(std::launch::async, [&] {
      Sample sample;
      PullError error;
      return run.pull(-1, sample, error);
    });
    // Releasing a leaked slot wakes the blocked pull, so a failed check cannot hang the test.
    const ScopeExit settle{[&] {
      while (run.sink->release_restore_reservation(std::chrono::steady_clock::time_point{})) {
      }
    }};
    const auto status =
        ready_within(waiting, "a failed allocation left the closed output's frame reserved");
    require(status == PullStatus::Ok || status == PullStatus::Closed,
            "a blocking pull after a failed allocation must deliver the frame or report Closed");
  }
}

// A put-back that fails to allocate leaves the frame with the pulling caller: nothing drops a
// sample holder under the queue lock, and the guard settles the slot while the caller still holds
// the frame. Each allocation of the put-back fails in turn.
void require_failed_restore_keeps_frame_with_caller() {
  using namespace simaai::neat;
  constexpr graph::NodeId kSink = 3;
  for (long index = 0;; ++index) {
    require(index < 1000, "a put-back kept allocating");
    const auto core = runtime::RunCore::create_graph_compat();
    const auto sink = std::make_shared<runtime::GraphSinkQueue>();
    core->graph_execution().sinks.emplace(kSink, sink);
    require(sink->push(runtime::RuntimeSinkQueueMsg{make_legacy_device_gst_sample(51)}, 0),
            "the output rejected its frame");
    std::chrono::steady_clock::time_point stamp;
    auto queued = core->graph_pull_msg(kSink, 0, &stamp);
    require(queued.has_value(), "could not reserve the frame");
    bool held_while_reserved = true;
    const bool failed = fail_allocation_during(index, [&] {
      runtime::ReservedSinkFrame reserved(*core, kSink, stamp);
      try {
        (void)reserved.restore(std::move(*queued));
      } catch (const std::bad_alloc&) {
        held_while_reserved = pipeline_internal::sample_has_device_gstsample_holder(queued->sample);
        throw;
      }
    });
    if (!failed) {
      require(index > 0, "the put-back never allocated, so no failure was injected");
      std::cout << "put-back allocations failed in turn: " << index << '\n';
      return;
    }
    require(held_while_reserved, "a failed put-back dropped the frame under the queue lock");
    require(!sink->release_restore_reservation(stamp) && sink->size() == 0U &&
                pipeline_internal::sample_has_device_gstsample_holder(queued->sample),
            "a failed put-back must leave the frame with the caller and its slot released");
  }
}

void require_stop_ends_loan_stalled_wait() {
  using namespace simaai::neat;
  for (const bool failed : {false, true}) {
    StalledDspOutput run;
    run.enqueue(11);
    const auto retried = run.pops() + 2U;
    auto waiting = std::async(std::launch::async, [&] {
      Sample sample;
      PullError error;
      const auto status = run.pull(-1, sample, error);
      return std::pair{status, error};
    });
    const ScopeExit cleanup{[&] {
      run.held.clear();
      run.core->graph_signal_stop();
    }};
    wait_for([&] { return run.pops() >= retried; }, "the stalled pull did not retry");
    if (failed) {
      run.core->graph_request_stop(std::string("Test stage failed."));
    } else {
      run.core->graph_signal_stop();
    }
    const auto [status, error] = ready_within(waiting, "a stop must end a loan-stalled pull");
    require(status == PullStatus::Error, "a stop must end a loan-stalled pull with Error");
    if (failed) {
      require(error.code == error_codes::kRuntimeElementFailed &&
                  error.message.find("Test stage failed.") != std::string::npos,
              "an error-driven stop must report the recorded error");
    } else {
      require(error.code == error_codes::kRuntimePull &&
                  error.message.find("release older zero-copy outputs and retry") !=
                      std::string::npos &&
                  error.message.find("failed to restore") == std::string::npos,
              "a stop must report the loan wait it ended");
    }
    require(run.sink->size() == 1U, "a stop must leave the stalled frame queued");
  }
}

// Forwards each sample except the marker frame and counts its inputs. A stage routes its
// outputs before it takes the next input, so a counted marker proves earlier frames arrived.
class PassThroughStage final : public simaai::neat::graph::StageExecutor {
public:
  static constexpr int kMarker = 1000;

  explicit PassThroughStage(std::shared_ptr<std::atomic<int>> inputs)
      : inputs_(std::move(inputs)) {}

  void set_ports(const simaai::neat::graph::StagePorts& ports) override {
    out_port_ = ports.only_output();
  }

  void on_input(simaai::neat::graph::StageMsg&& msg,
                std::vector<simaai::neat::graph::StageOutMsg>& out) override {
    if (msg.sample.frame_id != kMarker) {
      out.push_back(
          simaai::neat::graph::StageOutMsg{.out_port = out_port_, .sample = std::move(msg.sample)});
    }
    inputs_->fetch_add(1);
  }

private:
  std::shared_ptr<std::atomic<int>> inputs_;
  simaai::neat::graph::PortId out_port_ = simaai::neat::graph::kInvalidPort;
};

void require_graph_run_output_loan_stall_ends_on_stop() {
  using namespace simaai::neat;
  using graph::PortDesc;
  auto inputs = std::make_shared<std::atomic<int>>(0);
  graph::Graph g;
  const auto pass = g.add(std::make_shared<graph::nodes::StageNode>(
      "PassThrough", [inputs] { return std::make_unique<PassThroughStage>(inputs); },
      std::vector<PortDesc>{PortDesc{.name = "in", .spec = OutputSpec{}}},
      std::vector<PortDesc>{PortDesc{.name = "out", .spec = OutputSpec{}}}, "pass"));
  graph::GraphRunOptions options;
  options.pipeline.queue_depth = 1;
  options.pipeline.output_memory = OutputMemory::ZeroCopy;
  graph::GraphRun run = graph::build(std::move(g), options);
  auto out = run.output(pass);
  int pushed = 0;
  const auto push = [&](int frame_id) {
    require(run.push(pass, make_legacy_device_gst_sample(frame_id)),
            "GraphRun rejected a device frame");
    ++pushed;
  };

  std::vector<Sample> held;
  for (int id = 1;; ++id) {
    require(id <= 64, "the GraphRun zero-copy output never ran out of loans");
    push(id);
    auto sample = out.pull(2000);
    if (!sample) {
      break;
    }
    held.push_back(std::move(*sample));
  }
  require(!held.empty() && !out.pull(0).has_value(),
          "a loan-stalled GraphRun poll must return no sample");
  // Releasing one output proves the loans held the frame back; holding the frame stalls again.
  const auto stalled_id = static_cast<int>(held.size()) + 1;
  // A loan freed before the deadline of a pull shorter than one retry pause still delivers.
  constexpr auto kBudget = std::chrono::milliseconds(45);
  std::promise<std::chrono::steady_clock::time_point> started;
  auto pull_started = started.get_future();
  auto short_pull = std::async(std::launch::async, [&] {
    started.set_value(std::chrono::steady_clock::now());
    return out.pull(static_cast<int>(kBudget.count()));
  });
  const auto deadline = pull_started.get() + kBudget;
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  held.back() = {};
  const bool before_deadline = std::chrono::steady_clock::now() < deadline;
  auto recovered = ready_within(short_pull, "a short GraphRun pull did not return");
  require(
      recovered.has_value() || !before_deadline,
      "a GraphRun pull must deliver the stalled frame once a loan is freed before its deadline");
  if (!recovered) {
    recovered = out.pull(2000);
  }
  require(recovered.has_value() && recovered->frame_id == stalled_id,
          "a GraphRun pull must deliver the stalled frame once a loan is free");
  held.back() = std::move(*recovered);
  push(stalled_id + 1);
  push(PassThroughStage::kMarker);
  wait_for([&] { return inputs->load() == pushed; }, "the stalled frame never reached the output");

  auto waiting = std::async(std::launch::async, [&] { return out.pull(-1); });
  const ScopeExit cleanup{[&] {
    held.clear();
    run.stop();
  }};
  run.stop();
  require(!ready_within(waiting, "stop must end a loan-stalled GraphRun pull").has_value(),
          "stop must end a loan-stalled GraphRun pull without a sample");
  held.back() = {};
  auto after_stop = out.pull(0);
  require(after_stop.has_value() && after_stop->frame_id == stalled_id + 1,
          "the stalled frame must stay queued across stop and arrive once a loan is free");
  require(!out.pull(0).has_value(), "the stalled frame must be delivered exactly once");
}

std::shared_ptr<simaai::neat::runtime::RunCore>
graph_run_core(const simaai::neat::graph::GraphRun& run);

// GraphRun keeps its runtime private. An explicit instantiation may name a private member, so
// the test reaches the output queue without a hook in the library.
template <auto StateMember> struct GraphRunCoreAccess {
  friend std::shared_ptr<simaai::neat::runtime::RunCore>
  graph_run_core(const simaai::neat::graph::GraphRun& run) {
    return (run.*StateMember)->core;
  }
};
template struct GraphRunCoreAccess<&simaai::neat::graph::GraphRun::state_>;

// With the output closed, a GraphRun pull waits while another pull holds the last frame. It gets
// the frame if that pull puts it back, and sees the end if that pull keeps it.
void require_graph_run_pull_waits_for_reserved_frame() {
  using namespace simaai::neat;
  using graph::PortDesc;
  for (const bool restore : {true, false}) {
    auto inputs = std::make_shared<std::atomic<int>>(0);
    graph::Graph g;
    const auto pass = g.add(std::make_shared<graph::nodes::StageNode>(
        "PassThrough", [inputs] { return std::make_unique<PassThroughStage>(inputs); },
        std::vector<PortDesc>{PortDesc{.name = "in", .spec = OutputSpec{}}},
        std::vector<PortDesc>{PortDesc{.name = "out", .spec = OutputSpec{}}}, "pass"));
    graph::GraphRunOptions options;
    options.pipeline.queue_depth = 1;
    options.pipeline.output_memory = OutputMemory::ZeroCopy;
    graph::GraphRun run = graph::build(std::move(g), options);
    auto out = run.output(pass);
    const auto core = graph_run_core(run);
    auto& sink = *core->graph_execution().sinks.at(pass);
    require(run.push(pass, make_legacy_device_gst_sample(21)), "GraphRun rejected a device frame");
    wait_for([&] { return sink.size() == 1U; }, "the frame never reached the GraphRun output");
    std::chrono::steady_clock::time_point stamp;
    auto reserved = core->graph_pull_msg(pass, 0, &stamp);
    require(reserved.has_value(), "could not reserve the queued frame");
    sink.close();
    std::atomic<bool> started{false};
    auto waiting = std::async(std::launch::async, [&] {
      started = true;
      return out.pull(-1);
    });
    const ScopeExit cleanup{[&] {
      if (reserved) {
        (void)sink.release_restore_reservation(stamp);
      }
      run.stop();
    }};
    wait_for([&] { return started.load(); }, "the GraphRun pull never started");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (restore) {
      require(core->graph_restore_reserved_sink_front(pass, std::move(*reserved), stamp),
              "a reserved frame could not be put back after the output closed");
      reserved.reset();
      auto pulled = ready_within(waiting, "a GraphRun pull did not take the frame put back");
      require(pulled.has_value() && pulled->frame_id == 21,
              "a GraphRun pull gave up while another pull could still put the frame back");
      pulled.reset();
      require(!out.pull(-1).has_value(), "a drained GraphRun output must return no sample");
    } else {
      require(sink.release_restore_reservation(stamp), "the reservation could not be released");
      reserved.reset();
      require(!ready_within(waiting, "a GraphRun pull did not see the end").has_value(),
              "a GraphRun pull must see the end once the last frame is taken");
    }
  }
}

// The same for GraphRun::Output::pull: each allocation of the pull fails in turn.
void require_failed_allocation_releases_graph_run_frame() {
  using namespace simaai::neat;
  using graph::PortDesc;
  for (long index = 0;; ++index) {
    require(index < 1000, "a GraphRun pull kept allocating");
    auto inputs = std::make_shared<std::atomic<int>>(0);
    graph::Graph g;
    const auto pass = g.add(std::make_shared<graph::nodes::StageNode>(
        "PassThrough", [inputs] { return std::make_unique<PassThroughStage>(inputs); },
        std::vector<PortDesc>{PortDesc{.name = "in", .spec = OutputSpec{}}},
        std::vector<PortDesc>{PortDesc{.name = "out", .spec = OutputSpec{}}}, "pass"));
    graph::GraphRunOptions options;
    options.pipeline.queue_depth = 1;
    options.pipeline.output_memory = OutputMemory::ZeroCopy;
    graph::GraphRun run = graph::build(std::move(g), options);
    auto out = run.output(pass);
    const auto core = graph_run_core(run);
    auto& sink = *core->graph_execution().sinks.at(pass);
    require(run.push(pass, make_legacy_device_gst_sample(41)), "GraphRun rejected a device frame");
    wait_for([&] { return sink.size() == 1U; }, "the frame never reached the GraphRun output");
    sink.close();
    if (!fail_allocation_during(index, [&] { (void)out.pull(0); })) {
      std::cout << "GraphRun pull allocations failed in turn: " << index << '\n';
      run.stop();
      return;
    }
    auto waiting = std::async(std::launch::async, [&] { return out.pull(-1).has_value(); });
    // Releasing a leaked slot wakes the blocked pull, so a failed check cannot hang the test.
    const ScopeExit cleanup{[&] {
      while (sink.release_restore_reservation(std::chrono::steady_clock::time_point{})) {
      }
      run.stop();
    }};
    (void)ready_within(waiting,
                       "a failed allocation left the closed GraphRun output's frame reserved");
  }
}

// A graph that stops its child segment ends the transport's loan wait without failing, and
// keeps a premature end of stream that the child recorded before the stop.
void require_child_stop_ends_transport_loan_wait_quietly() {
  using namespace simaai::neat;
  enum class Eos { None, InLoanWait, BetweenPolls };
  for (const Eos eos : {Eos::None, Eos::InLoanWait, Eos::BetweenPolls}) {
    Graph graph;
    graph.add(nodes::Input("image"));
    graph.add(nodes::Output("output", OutputOptions::EveryFrame(4)));
    RunOptions options;
    options.queue_depth = 1;
    const auto seed =
        sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x29)});
    auto plan = runtime::compile_public_graph(graph, options, seed);
    plan.linear_compat = false;
    plan.pipeline_segments.front().boundary.graph_internal_output = true;
    runtime::RunCoreStartOptions start;
    start.run_options = options;
    start.graph_options = runtime::graph_runtime_options_from_run_options(options);
    start.mode = RunMode::Async;
    start.allow_startup_preflight = false;
    start.seed = seed;
    auto parent = runtime::RunCore::start(std::move(plan), std::move(start));
    const ScopeExit close_parent{[&] { parent->close(); }};
    auto& pipe = *parent->graph_execution().pipelines.front();
    const auto child = pipe.run_core;
    require(child && child->holder_loan_gate && child->holder_loan_gate->enabled(),
            "internal transport fixture must lend child outputs");
    const auto send_eos = [&] {
      require(gst_element_send_event(child->pipeline.stream.pipeline_handle(), gst_event_new_eos()),
              "failed to send EOS to child pipeline");
      wait_for([&] { return child->stop_requested.load(); },
               "child must observe the premature end of stream");
    };
    std::future<void> stopping;
    std::unique_lock hold_restore(pipe.transport.stream_mu, std::defer_lock);
    int taken = 0;
    const ScopeExit give_back{[&] {
      for (; taken > 0; --taken) {
        child->holder_loan_gate->release();
      }
    }};
    if (eos == Eos::BetweenPolls) {
      // Stream ID restoration blocks the transport after the successful pull and before the next.
      hold_restore.lock();
    } else {
      // Downstream holders keep every child loan, so the transport waits for one.
      while (child->holder_loan_gate->try_acquire()) {
        ++taken;
      }
    }
    {
      std::lock_guard lock(child->pipeline.out_mu);
      child->pipeline.out_queue.push_back(make_legacy_device_gst_sample(1));
    }
    child->pipeline.out_cv.notify_all();
    if (eos == Eos::BetweenPolls) {
      wait_for([&] { return child->outputs_pulled.load() == 1; },
               "the graph transport never pulled the child frame");
      send_eos();
      // Closing input must precede the error lookup so an in-flight EOS report cannot be missed.
      std::unique_lock hold_error(child->error_mu);
      stopping = std::async(std::launch::async, [&] { parent->stop(); });
      wait_for([&] { return child->pipeline.input_closed.load(); },
               "graph stop must close child input before reading its error");
      hold_error.unlock();
      wait_for([&] { return parent->graph_stop_requested(); }, "the graph never signalled stop");
      hold_restore.unlock();
      ready_within(stopping, "the graph stop never finished");
    } else {
      wait_for(
          [&] {
            std::lock_guard lock(child->pipeline.out_mu);
            return child->pipeline.loan_stall.since.has_value();
          },
          "the graph transport never waited for a child loan");
      if (eos == Eos::InLoanWait) {
        send_eos();
      }
      parent->stop();
    }
    const auto error = parent->last_error_detail();
    if (eos != Eos::None) {
      require(error.has_value() && error->code == error_codes::kUnexpectedEos &&
                  error->report.has_value(),
              std::string(eos == Eos::InLoanWait ? "in a loan wait" : "between two polls") +
                  ": a graph stop must keep the child's premature end of stream with its report, "
                  "got: " +
                  (error ? error->code + " " + error->message : std::string("no error")));
    } else {
      require(!error.has_value(), "a graph stop must not report the transport's loan wait: " +
                                      (error ? error->message : std::string()));
    }
  }
}

// One sample whose tensors come from `holders` distinct device GstSamples.
simaai::neat::Sample make_device_sample_with_holders(int holders, int id) {
  auto sample = make_legacy_device_gst_sample(id);
  for (int i = 1; i < holders; ++i) {
    sample.tensors.push_back(make_legacy_device_gst_sample(id).tensors.front());
  }
  require(simaai::neat::pipeline_internal::count_distinct_device_gstsample_holders(sample) ==
              holders,
          "fixture must carry the requested number of distinct device holders");
  return sample;
}

// Concurrent loans must retain the larger limit and all five credits without changing the run's
// build-time options.
void require_concurrent_loans_grow_limit_to_largest_arity() {
  using namespace simaai::neat;
  constexpr int kWindow = 4;
  constexpr int kRounds = 2000;
  for (int round = 0; round < kRounds; ++round) {
    auto core = std::make_shared<runtime::RunCore>();
    auto& stream_opt = core->pipeline.stream_opt;
    stream_opt.holder_loan_credits_auto = true;
    stream_opt.holder_loan_sample_window = kWindow;
    stream_opt.holder_loan_per_sample_arity = 1;
    stream_opt.update_holder_loan_credits();
    core->holder_loan_gate =
        std::make_shared<pipeline_internal::HolderLoanGate>(stream_opt.holder_loan_credits);
    Sample two = make_device_sample_with_holders(2, 1);
    Sample three = make_device_sample_with_holders(3, 2);
    std::latch start(2);
    bool loaned_two = false;
    std::thread other([&] {
      start.arrive_and_wait();
      loaned_two = core->attach_public_output_loan(two);
    });
    start.arrive_and_wait();
    const bool loaned_three = core->attach_public_output_loan(three);
    other.join();
    require(loaned_two && loaned_three && core->holder_loan_gate->inflight() == 5,
            "both concurrent loans must fit the raised limit and hold one credit per holder");
    require(stream_opt.holder_loan_per_sample_arity == 1 &&
                stream_opt.holder_loan_credits == kWindow,
            "a pull must not write the run's build-time loan options");
    require(core->holder_loan_gate->credit_limit() == kWindow * 3,
            "concurrent growth must end at the limit the larger sample needs (round " +
                std::to_string(round) + ", limit " +
                std::to_string(core->holder_loan_gate->credit_limit()) + ")");
  }
}

// The same through the public pull of a started run: two threads pull two already queued
// zero-copy outputs whose samples carry 2 and 3 device holders.
void require_concurrent_output_pulls_grow_limit_to_largest_arity() {
  using namespace simaai::neat;
  constexpr int kRounds = 50;
  for (int round = 0; round < kRounds; ++round) {
    runtime::ExecutionGraphPlan plan;
    for (const std::string name : {"two", "three"}) {
      const auto id = static_cast<graph::NodeId>(plan.pipeline_segments.size());
      auto output = OutputOptions::EveryFrame(4);
      output.placement = OutputPlacement::DSP;
      auto& segment = plan.pipeline_segments.emplace_back();
      segment.id = id;
      segment.nodes.push_back(nodes::Output(name, output));
      segment.node_ids.push_back(id);
      segment.boundary.direct_graph_sink = true;
      plan.named_outputs.emplace(name, runtime::Endpoint{runtime::Endpoint::Kind::GraphSink, id});
    }
    runtime::RunCoreStartOptions start_opt;
    start_opt.run_options.preset = RunPreset::Realtime;
    start_opt.graph_options =
        runtime::graph_runtime_options_from_run_options(start_opt.run_options);
    auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
    require(core->holder_loan_gate && core->pipeline.stream_opt.holder_loan_credits_auto,
            "DSP outputs must start with automatic loan credits");
    const int arity_one_limit = core->holder_loan_gate->credit_limit();
    const InputStreamOptions built = core->pipeline.stream_opt;
    require(
        core->graph_execution().sinks.at(0)->try_push({make_device_sample_with_holders(2, 1)}) &&
            core->graph_execution().sinks.at(1)->try_push({make_device_sample_with_holders(3, 2)}),
        "fixture could not queue the samples");
    std::latch start(2);
    Sample two;
    Sample three;
    PullStatus two_status = PullStatus::Error;
    std::thread other([&] {
      PullError error;
      start.arrive_and_wait();
      two_status = core->pull_named_output("two", 0, two, &error);
    });
    PullError error;
    start.arrive_and_wait();
    const PullStatus three_status = core->pull_named_output("three", 0, three, &error);
    other.join();
    require(two_status == PullStatus::Ok && three_status == PullStatus::Ok &&
                core->holder_loan_gate->inflight() == 5,
            "both concurrent pulls must deliver their output and hold one credit per holder");
    require(core->pipeline.stream_opt.holder_loan_per_sample_arity ==
                    built.holder_loan_per_sample_arity &&
                core->pipeline.stream_opt.holder_loan_credits == built.holder_loan_credits,
            "a pull must not write the run's build-time loan options");
    require(core->holder_loan_gate->credit_limit() == arity_one_limit * 3,
            "concurrent pulls must end at the limit the larger sample needs (round " +
                std::to_string(round) + ")");
    two = {};
    three = {};
    core->stop();
  }
}

} // namespace

RUN_TEST(
    "unit_graph_internal_zero_copy_fallback_test", ([] {
      require_native_retention_pool_policy();
      require_child_holder_window_uses_parent_policy();
      require_realtime_links_size_producer_loan_windows();
      require_full_realtime_link_keeps_producer_pulling();
      require_multiplexed_stream_ids_keep_static_window();
      require_holder_arity_scales_realtime_window();
      require_realtime_window_fits_kernel_runner_budget();
      require_realtime_window_tune_guards();
      require_terminal_transport_defers_public_loans();
      require_child_eos_drains_queued_output();
      require_shared_arena_budget();
      require_output_policy_matrix();
      require_dmabuf_loans_and_pressure_preserve_storage();
      require_fanout_export_writes_no_shared_storage();
      require_kept_projected_head_holds_only_its_credit();
      require_pre_export_holder_copy_holds_no_credit();
      require_hand_built_holder_exports_without_write();
      require_view_of_exported_tensor_keeps_credit(/*through_envelope=*/false);
      require_view_of_exported_tensor_keeps_credit(/*through_envelope=*/true);
      require_envelope_of_reexported_view_keeps_both_credits();
      require_every_tensor_of_an_exported_storage_keeps_credit();
      require_simultaneous_branch_exports_take_one_credit();
      require_failed_admission_keeps_shared_credit();
      require_loan_stall_warns_once_per_stall();
      require_internal_loan_retry_counts_once();
      require_graph_output_loan_stall_warns_once_per_stall();
      require_concurrent_loans_grow_limit_to_largest_arity();
      require_concurrent_output_pulls_grow_limit_to_largest_arity();
      require_owned_sibling_bypasses_dsp_loan_gate(-1, 4);
      require_owned_sibling_bypasses_dsp_loan_gate(0, 3);
      require_owned_sibling_bypasses_dsp_loan_gate(1, 3);
      require_owned_sibling_bypasses_dsp_loan_gate(4, 6);
      require_loan_stalled_poll_keeps_frame_across_close();
      require_loan_stalled_wait_survives_close();
      require_loan_freed_before_deadline_delivers();
      require_stop_ends_loan_stalled_wait();
      require_graph_run_output_loan_stall_ends_on_stop();
      require_graph_run_pull_waits_for_reserved_frame();
      require_failed_allocation_releases_reserved_frame();
      require_failed_restore_keeps_frame_with_caller();
      require_failed_allocation_releases_graph_run_frame();
      require_linear_loan_wait_ends_on_stop_not_end_of_stream();
      require_child_stop_ends_transport_loan_wait_quietly();
      require_owned_internal_output_releases_producer_loans();
      require_owned_pull_copies_every_borrowed_tensor();
      require_owned_pull_copies_app_wrapped_storage();
      require_owned_output_reenters_device_input_through_to();
      require_device_preferred_input_ownership();
      require_cpu_admissible_input_preserves_dmabuf_images();
      {
        simaai::neat::runtime::ExecutionGraphPlan plan;

        simaai::neat::RunOptions run_opt;
        run_opt.output_memory = simaai::neat::OutputMemory::ZeroCopy;

        simaai::neat::runtime::RunCoreStartOptions start_opt;
        start_opt.run_options = run_opt;
        start_opt.mode = simaai::neat::RunMode::Async;
        start_opt.graph_options =
            simaai::neat::runtime::graph_runtime_options_from_run_options(run_opt);

        auto core = simaai::neat::runtime::RunCore::start(std::move(plan), std::move(start_opt));
        require(core != nullptr, "graph RunCore should start");
        require(core->holder_loan_gate != nullptr,
                "public graph zero-copy outputs should initialize a holder loan gate");
        require(core->holder_loan_gate->enabled(),
                "public graph zero-copy holder loan gate should be enabled");
        require(!core->pipeline.stream_opt.copy_output,
                "public graph zero-copy stream options should preserve zero-copy output");
        require(core->pipeline.stream_opt.public_output_contract,
                "public graph output loans should use public output contract semantics");
        require(core->pipeline.stream_opt.holder_loan_credits > 0,
                "public graph zero-copy holder loan credits should be configured");
        core->stop();
      }

      {
        simaai::neat::RunOptions run_opt;
        run_opt.queue_depth = 7;
        const auto graph_opt =
            simaai::neat::runtime::graph_runtime_options_from_run_options(run_opt);
        require(graph_opt.edge_queue == 7U,
                "public Graph::build should use RunOptions::queue_depth for graph edge queues");

        run_opt.queue_depth = 0;
        const auto unbounded_graph_opt =
            simaai::neat::runtime::graph_runtime_options_from_run_options(run_opt);
        require(unbounded_graph_opt.edge_queue == 0U,
                "queue_depth=0 should preserve the graph runtime's unbounded queue convention");

        simaai::neat::RunOptions realtime;
        realtime.preset = simaai::neat::RunPreset::Realtime;
        const auto defaults =
            simaai::neat::runtime::graph_runtime_options_from_run_options(realtime);
        require(defaults.edge_queue == 2U &&
                    defaults.pipeline.overflow_policy == simaai::neat::OverflowPolicy::KeepLatest,
                "public graph input should inherit the realtime preset");
      }

      auto public_core = make_balanced_zero_copy_core(true);
      require(!public_core->pipeline.zero_copy_fallback_enabled,
              "explicit public ZeroCopy must not allow a Balanced pressure-copy fallback");
      require(!public_core->pipeline.copy_output_latched.load(std::memory_order_relaxed),
              "public zero-copy output should start unlatched");

      auto graph_internal_core = make_balanced_zero_copy_core(false);
      require(!graph_internal_core->pipeline.zero_copy_fallback_enabled,
              "graph-internal zero-copy transport must not clone tensors back to CPU under "
              "queue pressure");
      require(!graph_internal_core->pipeline.copy_output_latched.load(std::memory_order_relaxed),
              "graph-internal zero-copy transport should start unlatched");

      auto loan_core = std::make_shared<simaai::neat::runtime::RunCore>();
      loan_core->pipeline.supports_pull = true;
      loan_core->holder_loan_gate =
          std::make_shared<simaai::neat::pipeline_internal::HolderLoanGate>(1);
      {
        std::lock_guard<std::mutex> lock(loan_core->pipeline.out_mu);
        loan_core->pipeline.out_queue.push_back(make_legacy_device_gst_sample(1));
        loan_core->pipeline.out_queue.push_back(make_legacy_device_gst_sample(2));
      }

      simaai::neat::Sample first;
      simaai::neat::PullError err;
      require(loan_core->pull(0, first, &err) == simaai::neat::PullStatus::Ok,
              "first zero-copy output should acquire the only holder loan");
      require(loan_core->holder_loan_gate->inflight() == 1,
              "first output should hold one loan credit");
      require(loan_core->pipeline.out_queue.size() == 1U,
              "first pull should remove exactly one queued output");

      simaai::neat::Sample blocked;
      const auto blocked_status = loan_core->pull(0, blocked, &err);
      require(blocked_status == simaai::neat::PullStatus::Timeout,
              "loan exhaustion should backpressure as timeout, not consume the output");
      require(loan_core->pipeline.out_queue.size() == 1U,
              "loan exhaustion must leave the queued output available for retry");
      require(blocked.tensors.empty() && !blocked.tensor.has_value(),
              "failed loan acquisition must not publish an unloaned sample");

      first = simaai::neat::Sample{};
      simaai::neat::Sample second;
      require(loan_core->pull(1000, second, &err) == simaai::neat::PullStatus::Ok,
              "retry after releasing the older output should recover the queued frame");
      require(loan_core->pipeline.out_queue.empty(),
              "successful retry should consume the preserved queued output");

      {
        simaai::neat::graph::runtime::BlockingQueue<int> bounded_queue(1);
        require(bounded_queue.try_push(1), "bounded queue should accept first item");
        std::chrono::steady_clock::time_point stamp = std::chrono::steady_clock::now();
        int restored_candidate = 0;
        require(bounded_queue.pop_with_restore_reservation(restored_candidate, stamp, 0),
                "reserved pop should return the first bounded queue item");
        require(stamp == std::chrono::steady_clock::time_point{},
                "untimed item must return a zero stamp");
        require(restored_candidate == 1, "reserved pop should return the first item");
        require(!bounded_queue.try_push(2),
                "producer must not see a free capacity slot while restore is reserved");
        require(bounded_queue.restore_reserved_front(std::move(restored_candidate), stamp),
                "reserved restore must put back the popped item even for capacity-one queues");
        require(bounded_queue.size() == 1U,
                "reserved restore must leave bounded queue at capacity, not above it");
        const auto restored_stats = bounded_queue.stats();
        require(restored_stats.high_watermark == 1U,
                "reserved restore must not raise the bounded queue high-watermark");
        require(restored_stats.current_size == 1U,
                "reserved restore should account exactly one occupied bounded slot");
        int remaining = 0;
        require(bounded_queue.pop(remaining, 0), "bounded queue should still contain one item");
        require(remaining == 1, "reserved restore should preserve the original item ordering");

        require(bounded_queue.try_push(3), "bounded queue should accept another item");
        int consumed = 0;
        require(bounded_queue.pop_with_restore_reservation(consumed, stamp, 0),
                "reserved pop should be available for successful-consume path");
        require(!bounded_queue.try_push(4),
                "reserved consume path should also keep capacity hidden until released");
        require(bounded_queue.release_restore_reservation(stamp),
                "successful consume path should release the reserved bounded slot");
        require(bounded_queue.try_push(4),
                "producer should see capacity only after reserved slot release");
      }

      {
        simaai::neat::graph::runtime::BlockingQueue<int> cancellation_queue(1);
        require(cancellation_queue.push_interruptible(1, 0,
                                                      [&] { return cancellation_queue.closed(); }),
                "interruptible push cancellation predicates may safely inspect their queue");
        int queued = 0;
        require(cancellation_queue.pop(queued, 0) && queued == 1,
                "interruptible push should preserve the item after a queue-inspecting predicate");
      }

      auto terminal_first = make_legacy_device_gst_sample(3);
      auto terminal_second = make_legacy_device_gst_sample(4);
      auto terminal_lifetime = std::make_shared<int>(0);
      simaai::neat::pipeline_internal::mark_sample_producer_stream_lifetime(terminal_first,
                                                                            terminal_lifetime);

      {
        ScopedEnv no_bypass("SIMA_ALLOW_CROSS_RUN_GSTSAMPLE_PUSH", nullptr);
        const simaai::neat::Sample unloaned{terminal_first};
        require(!simaai::neat::pipeline_internal::sample_has_transferable_zero_copy_loan(unloaned),
                "test needs a producer-backed sample without a loan");
        simaai::neat::Run closed;
        require_neat_error([&] { closed.try_push(unloaned); }, "runtime.push",
                           "Run::push: Cannot pass this zero-copy frame into another running graph",
                           "must carry a live zero-copy loan");
      }

      constexpr simaai::neat::graph::NodeId kSinkNode = 7;
      auto graph_core = std::make_shared<simaai::neat::runtime::RunCore>();
      // Loan transfer is ZeroCopy behavior, which a default async Realtime Run resolves to.
      graph_core->pipeline.stream_opt.copy_output = false;
      graph_core->graph_execution_ =
          std::make_unique<simaai::neat::runtime::ExecutionGraphRuntime>();
      simaai::neat::runtime::Endpoint endpoint;
      endpoint.kind = simaai::neat::runtime::Endpoint::Kind::GraphSink;
      endpoint.node = kSinkNode;
      graph_core->graph_execution_->plan.default_output = endpoint;
      graph_core->graph_execution_->sinks[kSinkNode] =
          std::make_shared<simaai::neat::runtime::GraphSinkQueue>();
      graph_core->holder_loan_gate =
          std::make_shared<simaai::neat::pipeline_internal::HolderLoanGate>(1);
      graph_core->graph_execution_->sinks[kSinkNode]->push(
          simaai::neat::runtime::RuntimeSinkQueueMsg{std::move(terminal_first)});
      graph_core->graph_execution_->sinks[kSinkNode]->push(
          simaai::neat::runtime::RuntimeSinkQueueMsg{std::move(terminal_second)});

      simaai::neat::Sample graph_first;
      require(graph_core->pull(0, graph_first, &err) == simaai::neat::PullStatus::Ok,
              "first graph output should acquire the only holder loan");
      require(graph_core->graph_execution_->sinks[kSinkNode]->size() == 1U,
              "first graph pull should remove exactly one queued output");
      require(graph_core->holder_loan_gate->inflight() == 1,
              "outer public pull must acquire the loan deferred by terminal transport");
      terminal_lifetime.reset();
      require(simaai::neat::pipeline_internal::sample_has_transferable_zero_copy_loan(graph_first),
              "deferred public admission must retain producer ownership for cross-run transfer");

      simaai::neat::Sample graph_blocked;
      const auto graph_blocked_status = graph_core->pull(0, graph_blocked, &err);
      require(graph_blocked_status == simaai::neat::PullStatus::Timeout,
              "graph loan exhaustion should backpressure as timeout");
      require(graph_core->graph_execution_->sinks[kSinkNode]->size() == 1U,
              "graph loan exhaustion must restore the queued output for retry");
      require(graph_blocked.tensors.empty() && !graph_blocked.tensor.has_value(),
              "graph loan exhaustion must not publish an unloaned sample");
      auto retained_graph_first = graph_first;
      graph_first = simaai::neat::Sample{};
      require(graph_core->pull(0, graph_blocked, &err) == simaai::neat::PullStatus::Timeout,
              "a retained public copy must keep its loan until the last owner releases it");
      graph_first = std::move(retained_graph_first);

      {
        GstSample* external_sample = nullptr;
        simaai::neat::Sample exported = make_device_gst_sample_with_external_ref(&external_sample);
        auto gate = std::make_shared<simaai::neat::pipeline_internal::HolderLoanGate>(1);
        std::string loan_error;
        require(simaai::neat::pipeline_internal::attach_zero_copy_loan_to_sample(exported, gate,
                                                                                 &loan_error),
                loan_error.empty() ? "test sample should acquire zero-copy holder loan"
                                   : loan_error.c_str());
        require(gate->inflight() == 1, "exported zero-copy sample should hold one loan credit");

        GstBuffer* source_buffer = gst_sample_get_buffer(external_sample);
        require(source_buffer != nullptr, "external test GstSample should carry a GstBuffer");
        GstBuffer* transfer_buffer = gst_buffer_new();
        require(transfer_buffer != nullptr, "test transfer GstBuffer should allocate");
        const GstBufferCopyFlags copy_flags =
            static_cast<GstBufferCopyFlags>(GST_BUFFER_COPY_FLAGS | GST_BUFFER_COPY_TIMESTAMPS |
                                            GST_BUFFER_COPY_META | GST_BUFFER_COPY_MEMORY);
        require(gst_buffer_copy_into(transfer_buffer, source_buffer, copy_flags, 0, -1),
                "test transfer GstBuffer should wrap source memories");
        simaai::neat::pipeline_internal::attach_zero_copy_loans_to_gst_buffer(transfer_buffer,
                                                                              exported);

        exported = simaai::neat::Sample{};
        require(gate->inflight() == 1,
                "downstream transfer buffer should own the loan after exported Sample release");
        gst_buffer_unref(transfer_buffer);
        require(gate->inflight() == 0,
                "source GstSample weak loan marker must not pin the holder loan after transfer "
                "buffer release");
        gst_sample_unref(external_sample);
      }

      constexpr simaai::neat::graph::NodeId kBoundedSinkNode = 8;
      auto bounded_graph_core = std::make_shared<simaai::neat::runtime::RunCore>();
      bounded_graph_core->graph_execution_ =
          std::make_unique<simaai::neat::runtime::ExecutionGraphRuntime>();
      simaai::neat::runtime::Endpoint bounded_endpoint;
      bounded_endpoint.kind = simaai::neat::runtime::Endpoint::Kind::GraphSink;
      bounded_endpoint.node = kBoundedSinkNode;
      bounded_graph_core->graph_execution_->plan.default_output = bounded_endpoint;
      bounded_graph_core->graph_execution_->sinks[kBoundedSinkNode] =
          std::make_shared<simaai::neat::runtime::GraphSinkQueue>(1);
      bounded_graph_core->holder_loan_gate =
          std::make_shared<simaai::neat::pipeline_internal::HolderLoanGate>(1);
      require(bounded_graph_core->holder_loan_gate->try_acquire(),
              "test should exhaust the bounded graph output loan gate");
      require(bounded_graph_core->graph_execution_->sinks[kBoundedSinkNode]->push(
                  simaai::neat::runtime::RuntimeSinkQueueMsg{make_legacy_device_gst_sample(5)}, 0),
              "bounded graph sink should accept one queued output");
      simaai::neat::Sample bounded_blocked;
      const auto bounded_status = bounded_graph_core->pull(0, bounded_blocked, &err);
      require(bounded_status == simaai::neat::PullStatus::Timeout,
              "bounded graph loan exhaustion should be reported as retryable backpressure");
      require(bounded_graph_core->graph_execution_->sinks[kBoundedSinkNode]->size() == 1U,
              "bounded graph loan exhaustion must restore without dropping the popped output");
      require(!bounded_graph_core->graph_execution_->sinks[kBoundedSinkNode]->try_push(
                  simaai::neat::runtime::RuntimeSinkQueueMsg{make_legacy_device_gst_sample(6)}),
              "bounded graph sink should still respect capacity after restoring the output");
      bounded_graph_core->holder_loan_gate->release();

      simaai::neat::Sample graph_second;
      std::thread release_graph_first_after_delay([&graph_first] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        graph_first = simaai::neat::Sample{};
      });
      const auto graph_waited_status = graph_core->pull(1000, graph_second, &err);
      release_graph_first_after_delay.join();
      require(graph_waited_status == simaai::neat::PullStatus::Ok,
              "graph positive-timeout pull should wait for loan release and recover the "
              "queued frame");
      require(graph_core->graph_execution_->sinks[kSinkNode]->size() == 0U,
              "successful graph retry should consume the restored queued output");

      auto qdata_core = std::make_shared<simaai::neat::runtime::RunCore>();
      qdata_core->pipeline.supports_pull = true;
      qdata_core->holder_loan_gate =
          std::make_shared<simaai::neat::pipeline_internal::HolderLoanGate>(1);
      GstSample* external_sample_ref = nullptr;
      {
        std::lock_guard<std::mutex> lock(qdata_core->pipeline.out_mu);
        qdata_core->pipeline.out_queue.push_back(
            make_device_gst_sample_with_external_ref(&external_sample_ref));
      }
      require(external_sample_ref != nullptr, "test should retain an external GstSample ref");
      simaai::neat::Sample qdata_output;
      require(qdata_core->pull(0, qdata_output, &err) == simaai::neat::PullStatus::Ok,
              "GstSample-backed output should acquire a loan");
      require(qdata_core->holder_loan_gate->inflight() == 1,
              "GstSample-backed output should hold one loan while exported");
      auto qdata_holder = qdata_output.tensors.front().storage->holder;
      require(simaai::neat::pipeline_internal::holder_has_zero_copy_loans(qdata_holder),
              "holder-only pushes should be able to discover the live loan");
      GstBuffer* transfer_buffer = gst_buffer_new_allocate(nullptr, 1, nullptr);
      require(transfer_buffer != nullptr, "test transfer GstBuffer allocation should succeed");
      require(simaai::neat::pipeline_internal::attach_zero_copy_loans_from_holder_to_gst_buffer(
                  transfer_buffer, qdata_holder),
              "holder-only push should transfer the live loan to the downstream buffer");
      qdata_output = simaai::neat::Sample{};
      qdata_holder.reset();
      require(qdata_core->holder_loan_gate->inflight() == 1,
              "downstream transfer buffer should pin the loan after the exported holder is "
              "released");
      gst_buffer_unref(transfer_buffer);
      require(qdata_core->holder_loan_gate->inflight() == 0,
              "loan release must follow exported holders and downstream transfer buffers, not "
              "extra GstSample refs");
      gst_sample_unref(external_sample_ref);

      auto live_source = [](const std::string& name) {
        simaai::neat::CameraInputOptions opt;
        opt.buffer_name = name;
        simaai::neat::Graph graph(name);
        graph.add(simaai::neat::nodes::CameraInput(opt));
        return graph;
      };
      auto app_sink = [](const std::string& name) {
        simaai::neat::Graph graph(name);
        graph.add(simaai::neat::nodes::Output(name));
        return graph;
      };
      auto finite_http_source_with_live_text = [](const std::string& name) {
        simaai::neat::HttpSourceOptions opt;
        opt.location = "https://example.invalid/video?is-live=true";
        opt.is_live = false;
        simaai::neat::Graph graph(name);
        graph.add(simaai::neat::nodes::HttpSource(std::move(opt)));
        return graph;
      };
      auto consumer = [] {
        simaai::neat::Graph graph("consumer");
        graph.add(simaai::neat::nodes::Input("image"));
        graph.add(simaai::neat::nodes::Output("detections"));
        return graph;
      };

      simaai::neat::Graph finite_http_app("finite_http_fan_in");
      auto finite_http0 = finite_http_source_with_live_text("finite_http0");
      auto finite_http1 = finite_http_source_with_live_text("finite_http1");
      auto finite_http_detector = consumer();
      finite_http_app.connect(finite_http0, finite_http_detector);
      bool finite_http_rejected = false;
      try {
        finite_http_app.connect(finite_http1, finite_http_detector);
      } catch (const std::exception& e) {
        finite_http_rejected = std::string(e.what()).find("already connected") != std::string::npos;
      }
      require(finite_http_rejected,
              "finite HttpSource URLs containing is-live=true text must not auto-promote fan-in");

      simaai::neat::Graph mixed_policy_app("mixed_policy_live_fan_in");
      auto cam0 = live_source("cam0");
      auto cam1 = live_source("cam1");
      auto preview = app_sink("preview");
      auto detector = consumer();
      mixed_policy_app.connect(cam0, preview);
      mixed_policy_app.connect(cam0, detector);
      mixed_policy_app.connect(cam1, detector);
      const auto mixed_plan =
          simaai::neat::runtime::compile_public_graph(mixed_policy_app, simaai::neat::RunOptions{});
      bool saw_shared_fanout_trunk = false;
      bool saw_default_fanout_branch = false;
      bool saw_realtime_fanout_branch = false;
      for (const auto& edge : mixed_plan.edges) {
        const bool from_fanout = edge.from < mixed_plan.node_labels.size() &&
                                 mixed_plan.node_labels[edge.from].rfind("fanout", 0) == 0;
        const bool to_fanout = edge.to < mixed_plan.node_labels.size() &&
                               mixed_plan.node_labels[edge.to].rfind("fanout", 0) == 0;
        if (to_fanout) {
          saw_shared_fanout_trunk = true;
          require(edge.link_options.policy == simaai::neat::GraphLinkPolicy::Default,
                  "realtime fan-in policy must not attach to a shared FanOut trunk");
        }
        if (from_fanout && edge.link_options.policy == simaai::neat::GraphLinkPolicy::Default) {
          saw_default_fanout_branch = true;
        }
        if (from_fanout &&
            edge.link_options.policy == simaai::neat::GraphLinkPolicy::RealtimeLatestByStream) {
          saw_realtime_fanout_branch = true;
        }
      }
      require(saw_shared_fanout_trunk, "test graph should lower shared producer through FanOut");
      require(saw_default_fanout_branch,
              "default branch from shared FanOut should keep default policy");
      require(saw_realtime_fanout_branch,
              "fan-in branch from shared FanOut should keep realtime policy");

      simaai::neat::Graph redundant_branch_fan_in_app("redundant_branch_live_fan_in");
      auto redundant_detector = [] {
        simaai::neat::Graph graph("detector");
        graph.add(simaai::neat::nodes::Input("detector_frame"));
        graph.add(simaai::neat::nodes::Output("detections"));
        return graph;
      }();
      for (int stream = 0; stream < 2; ++stream) {
        auto source = live_source("redundant_cam" + std::to_string(stream));
        auto one_output_branch = simaai::neat::graphs::Branch("source", {"detector_frame"});

        simaai::neat::GraphLinkOptions decoded_link;
        decoded_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        decoded_link.queue_depth = 1;
        decoded_link.stream_id = "redundant_stream" + std::to_string(stream);
        redundant_branch_fan_in_app.connect(source, one_output_branch, decoded_link);

        simaai::neat::GraphLinkOptions detector_link;
        detector_link.policy = simaai::neat::GraphLinkPolicy::RealtimeLatestByStream;
        detector_link.queue_depth = 16;
        detector_link.stream_id = "redundant_stream" + std::to_string(stream);
        redundant_branch_fan_in_app.connect(one_output_branch, redundant_detector, detector_link);
      }
      const auto redundant_branch_plan = simaai::neat::runtime::compile_public_graph(
          redundant_branch_fan_in_app, simaai::neat::RunOptions{});
      int redundant_realtime_edges = 0;
      bool saw_redundant_stream0 = false;
      bool saw_redundant_stream1 = false;
      for (const auto& edge : redundant_branch_plan.edges) {
        if (edge.link_options.policy != simaai::neat::GraphLinkPolicy::RealtimeLatestByStream) {
          continue;
        }
        ++redundant_realtime_edges;
        if (edge.stream_id == "redundant_stream0") {
          saw_redundant_stream0 = true;
        }
        if (edge.stream_id == "redundant_stream1") {
          saw_redundant_stream1 = true;
        }
      }
      require(redundant_realtime_edges >= 2,
              "one-output Branch elision must preserve realtime fan-in runtime edges");
      require(saw_redundant_stream0 && saw_redundant_stream1,
              "one-output Branch elision must preserve per-stream realtime identities");

      simaai::neat::GraphLinkOptions stream_link;
      stream_link.stream_id = "compat_stream";

      simaai::neat::Graph default_stream_one_to_one_app("default_link_stream_id_one_to_one");
      auto one_to_one_src = live_source("one_to_one_src");
      auto one_to_one_sink = app_sink("one_to_one_sink");
      default_stream_one_to_one_app.connect(one_to_one_src, one_to_one_sink, stream_link);
      const auto default_stream_one_to_one_plan = simaai::neat::runtime::compile_public_graph(
          default_stream_one_to_one_app, simaai::neat::RunOptions{});
      bool saw_one_to_one_stream_id = false;
      for (const auto& edge : default_stream_one_to_one_plan.edges) {
        if (edge.stream_id == "compat_stream") {
          saw_one_to_one_stream_id = true;
        }
      }
      require(saw_one_to_one_stream_id,
              "default one-to-one stream_id link should remain explicit for runtime stamping");

      simaai::neat::Graph default_stream_fanout_app("default_link_stream_id_fanout");
      auto fanout_src = live_source("fanout_src");
      auto fanout_stream_sink = app_sink("fanout_stream_sink");
      auto fanout_plain_sink = app_sink("fanout_plain_sink");
      default_stream_fanout_app.connect(fanout_src, fanout_stream_sink, stream_link);
      default_stream_fanout_app.connect(fanout_src, fanout_plain_sink);
      const auto default_stream_fanout_plan = simaai::neat::runtime::compile_public_graph(
          default_stream_fanout_app, simaai::neat::RunOptions{});
      bool saw_stream_id_fanout_trunk = false;
      bool saw_stream_id_branch = false;
      bool saw_empty_default_branch = false;
      for (const auto& edge : default_stream_fanout_plan.edges) {
        const bool from_fanout =
            edge.from < default_stream_fanout_plan.node_labels.size() &&
            default_stream_fanout_plan.node_labels[edge.from].rfind("fanout", 0) == 0;
        const bool to_fanout =
            edge.to < default_stream_fanout_plan.node_labels.size() &&
            default_stream_fanout_plan.node_labels[edge.to].rfind("fanout", 0) == 0;
        if (to_fanout) {
          saw_stream_id_fanout_trunk = true;
          require(edge.stream_id.empty(),
                  "stream_id-only branch must not stamp the shared FanOut trunk");
        }
        if (from_fanout && edge.stream_id == "compat_stream") {
          saw_stream_id_branch = true;
        }
        if (from_fanout && edge.stream_id.empty() &&
            edge.link_options.policy == simaai::neat::GraphLinkPolicy::Default) {
          saw_empty_default_branch = true;
        }
      }
      require(saw_stream_id_fanout_trunk,
              "default stream-id test graph should lower shared producer through FanOut");
      require(saw_stream_id_branch,
              "default-link stream_id should stamp only the selected FanOut branch");
      require(saw_empty_default_branch, "other FanOut default branches should remain unstamped");

      constexpr simaai::neat::graph::NodeId kStreamSinkNode = 42;
      simaai::neat::runtime::ExecutionGraphRuntime stream_runtime;
      simaai::neat::runtime::EdgePlan stream_edge;
      stream_edge.to = kStreamSinkNode;
      stream_edge.stream_id = "runtime_stream";
      stream_runtime.plan.edges.push_back(std::move(stream_edge));
      stream_runtime.sinks[kStreamSinkNode] =
          std::make_shared<simaai::neat::runtime::GraphSinkQueue>();
      simaai::neat::runtime::EdgeRouter stream_router(stream_runtime);
      simaai::neat::runtime::EdgeRouterCallbacks stream_callbacks;
      stream_callbacks.stop_requested = [] { return false; };
      simaai::neat::runtime::EdgeRouterOptions stream_router_options;
      simaai::neat::Sample routed_sample;
      routed_sample.stream_id = "input_stream";
      simaai::neat::runtime::DownstreamTarget stream_target{
          simaai::neat::runtime::DownstreamTarget::Kind::GraphSink,
          static_cast<std::size_t>(kStreamSinkNode),
          simaai::neat::graph::kInvalidPort,
          0U,
      };
      require(stream_router.dispatch_to_target(stream_target, std::move(routed_sample),
                                               stream_router_options, stream_callbacks),
              "EdgeRouter should route default-link stream-id samples to graph sinks");
      simaai::neat::runtime::RuntimeSinkQueueMsg routed_out;
      require(stream_runtime.sinks[kStreamSinkNode]->pop(routed_out, 0),
              "stream-id router test should enqueue one sink sample");
      require(routed_out.sample.stream_id == "runtime_stream",
              "default runtime edges should stamp samples with their link stream_id");
      require(routed_out.sample.stream_label == "runtime_stream",
              "default runtime edge stream_id should provide a stream label when missing");

      simaai::neat::runtime::DownstreamTarget realtime_target{
          simaai::neat::runtime::DownstreamTarget::Kind::PipelineInput,
          static_cast<std::size_t>(kStreamSinkNode),
          simaai::neat::graph::kInvalidPort,
          0U,
      };
      simaai::neat::GraphLinkOptions realtime_credit_options;
      realtime_credit_options.max_inflight_per_stream = 1;
      simaai::neat::runtime::RealtimeLatestLink realtime_link(
          realtime_target, realtime_credit_options, "credit_stream");
      std::mutex realtime_mu;
      std::condition_variable realtime_cv;
      std::vector<std::int64_t> dispatched_frames;
      std::string realtime_error;
      realtime_link.start(
          [&](const simaai::neat::runtime::DownstreamTarget&, simaai::neat::Sample&& sample,
              std::size_t) {
            {
              std::lock_guard<std::mutex> lock(realtime_mu);
              dispatched_frames.push_back(sample.frame_id);
            }
            realtime_cv.notify_all();
            return true;
          },
          [] { return false; },
          [&](const std::string& msg) {
            std::lock_guard<std::mutex> lock(realtime_mu);
            realtime_error = msg;
            realtime_cv.notify_all();
          });

      simaai::neat::Sample credit_first = make_legacy_device_gst_sample(7);
      credit_first.stream_id = "credit_stream";
      credit_first.frame_id = 1;
      require(realtime_link.offer(std::move(credit_first), 0U),
              "realtime credit link should accept the first frame");
      {
        std::unique_lock<std::mutex> lock(realtime_mu);
        require(realtime_cv.wait_for(lock, std::chrono::seconds(1),
                                     [&] { return dispatched_frames.size() == 1U; }),
                "first realtime credit frame should dispatch promptly");
        require(dispatched_frames.front() == 1, "first dispatched realtime frame should match");
      }

      simaai::neat::Sample credit_second = make_legacy_device_gst_sample(8);
      credit_second.stream_id = "credit_stream";
      credit_second.frame_id = 2;
      require(realtime_link.offer(std::move(credit_second), 0U),
              "realtime credit link should accept the second frame");
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      {
        std::lock_guard<std::mutex> lock(realtime_mu);
        require(dispatched_frames.size() == 1U,
                "second realtime frame must wait while the first frame credit is in-flight");
      }
      simaai::neat::pipeline_internal::release_realtime_frame_credits(
          {simaai::neat::pipeline_internal::RealtimeFrameCredit{0, "credit_stream", 1}},
          "unit-graph-realtime-output");
      {
        std::unique_lock<std::mutex> lock(realtime_mu);
        require(realtime_cv.wait_for(lock, std::chrono::seconds(1),
                                     [&] { return dispatched_frames.size() == 2U; }),
                "second realtime credit frame should dispatch after output releases credit");
        require(dispatched_frames.back() == 2, "second dispatched realtime frame should match");
        require(realtime_error.empty(), "realtime credit link should not report an error");
      }
      realtime_link.close();
      realtime_link.join();
      const auto realtime_stats = realtime_link.stats();
      require(realtime_stats.credit_registered >= 2U,
              "decoder-backed PipelineInput realtime links should register graph-owned frame "
              "credits");
      require(realtime_stats.credit_released_by_output >= 1U,
              "realtime link should observe downstream credit release");
      require(realtime_stats.no_credit_skips > 0U,
              "realtime link should account credit-throttled scheduling attempts");
    }))
