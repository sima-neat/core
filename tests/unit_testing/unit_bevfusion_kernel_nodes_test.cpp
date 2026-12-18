// SimaVoxelize, SimaPillarScatter, SimaBEVPoolPlan, SimaBEVPool, SimaCenterHeadDecode and
// ResizeArgMax Nodes: deterministic fragments, option validation, cold Scheduler admission of
// the production requests on A65 and EV74, and the stage contract each Node compiles from an
// ingress Sample or a producer contract. The request builders themselves are covered without
// any runtime by unit_bevfusion_kernel_requests_test.
//
// Admission needs the published Scheduler cohort to expose voxelize, pillar_scatter,
// bev_pool_plan, bev_pool, centerhead_decode and resize_argmax from its Kernels provider.
#include "nodes/sima/SimaBEVPool.h"
#include "nodes/sima/SimaArgMax.h"
#include "nodes/sima/SimaBEVPoolPlan.h"
#include "nodes/sima/SimaCenterHeadDecode.h"
#include "nodes/sima/SimaPillarScatter.h"
#include "nodes/sima/ResizeArgMax.h"
#include "nodes/sima/SimaVoxelize.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/CompiledKernelTensor.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/sima/BevPoolPlanFormat.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"
#include "pipeline/internal/sima/StaticSpecBuilders.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include <simaai/scheduler/client/kernel.h>
#include <gst/gst.h>

#include "support/bevfusion_kernel_reference.h"
#include "support/cold_contract_gst_init.h"
#include "test_utils.h"

#include <array>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace simaai::neat;
namespace kr = nodes_internal::kernel_requests;
namespace rt = ::simaai::scheduler::client;
namespace ref = ::bevfusion_test::reference;

kr::TensorFact fact(std::vector<std::int64_t> shape, rt::DType dtype,
                    std::vector<std::int64_t> strides = {}) {
  return {std::move(shape), dtype, std::move(strides), "", {}};
}

void require_throws(const std::function<void()>& fn, const std::string& needle,
                    const std::string& what) {
  try {
    fn();
  } catch (const std::invalid_argument& error) {
    require_contains(error.what(), needle, what);
    return;
  }
  throw std::runtime_error(what + ": expected std::invalid_argument");
}

// --------------------------------------------------------------------------
// Fragments, element names, contract definitions and option validation
// --------------------------------------------------------------------------
void fragments_and_definitions() {
  const auto vox = ref::voxelize_case().options;
  const auto ps = ref::pillar_scatter_case().options;
  const auto plan = ref::bev_pool_plan_case().options;
  const auto pool = ref::bev_pool_case().options;
  const auto head = ref::centerhead_decode_case().options;
  struct Expected {
    std::shared_ptr<Node> node;
    std::string kind, suffix;
    std::vector<std::string> inputs, outputs;
  };
  const std::vector<Expected> nodes{
      {nodes::SimaVoxelize(vox),
       "SimaVoxelize",
       "voxelize",
       {"points", "point_count"},
       {"decorated", "coordinates", "count"}},
      {nodes::SimaPillarScatter(ps),
       "SimaPillarScatter",
       "pillar_scatter",
       {"features", "coordinates", "count"},
       {"canvas"}},
      {nodes::SimaBEVPoolPlan(plan),
       "SimaBEVPoolPlan",
       "bev_pool_plan",
       {"camera2lidar", "camera_intrinsics", "img_aug_matrix", "lidar_aug_matrix"},
       {"plan"}},
      {nodes::SimaBEVPool(pool), "SimaBEVPool", "bev_pool", {"depth", "context", "plan"}, {"bev"}},
      {nodes::SimaCenterHeadDecode(head),
       "SimaCenterHeadDecode",
       "centerhead_decode",
       {"heads"},
       {"boxes", "scores", "labels", "count"}},
      {nodes::ResizeArgMax({.output_width = 512, .output_height = 512}),
       "ResizeArgMax",
       "resize_argmax",
       {"scores"},
       {"class_map"}},
  };
  for (const auto& e : nodes) {
    require(e.node->kind() == e.kind, e.kind + " kind");
    const auto names = e.node->element_names(7);
    require(names == std::vector<std::string>{"n7_" + e.suffix}, e.kind + " element names");
    require(e.node->backend_fragment(7) == "neatkernelrunner name=n7_" + e.suffix,
            e.kind + " fragment");
    require(e.node->backend_fragment(7) == e.node->backend_fragment(7),
            e.kind + " fragment is not deterministic");
    const auto* provider = dynamic_cast<const NodeContractProvider*>(e.node.get());
    require(provider != nullptr, e.kind + " must own its contract");
    const auto definition = provider->contract_definition();
    require(definition.node_kind == e.kind && definition.plugin_kind == "kernel",
            e.kind + " contract identity");
    require(definition.inputs.size() == e.inputs.size() &&
                definition.outputs.size() == e.outputs.size(),
            e.kind + " contract arity");
    for (std::size_t i = 0; i < e.inputs.size(); ++i)
      require(definition.inputs[i].port_id == e.inputs[i] &&
                  definition.inputs[i].media_type == "application/vnd.simaai.tensor",
              e.kind + " input port " + e.inputs[i]);
    for (std::size_t i = 0; i < e.outputs.size(); ++i)
      require(definition.outputs[i].port_id == e.outputs[i], e.kind + " output " + e.outputs[i]);
    const auto* spec = dynamic_cast<const OutputSpecProvider*>(e.node.get());
    require(spec && spec->output_spec({}).media_type == "application/vnd.simaai.tensor",
            e.kind + " output spec");
  }

  require_throws(
      [&] {
        auto bad = vox;
        bad.max_pillars = 0;
        SimaVoxelize node(bad);
      },
      "SimaVoxelize: max_pillars", "SimaVoxelize rejects a zero pillar capacity");
  require_throws(
      [&] {
        auto bad = ps;
        bad.columns = -1;
        SimaPillarScatter node(bad);
      },
      "SimaPillarScatter: rows and columns", "SimaPillarScatter rejects an empty canvas");
  require_throws(
      [&] {
        auto bad = plan;
        bad.ds.clear();
        SimaBEVPoolPlan node(bad);
      },
      "SimaBEVPoolPlan: xs, ys and ds", "SimaBEVPoolPlan rejects an empty frustum");
  require_throws(
      [&] {
        auto bad = plan;
        bad.format = static_cast<SimaBEVPoolPlanFormat>(3);
        SimaBEVPoolPlan node(bad);
      },
      "SimaBEVPoolPlan: format", "SimaBEVPoolPlan rejects an unknown format");
  require_throws(
      [&] {
        auto bad = pool;
        bad.cells[2] = 0;
        SimaBEVPool node(bad);
      },
      "SimaBEVPool: every cell count", "SimaBEVPool rejects an empty grid");
  require_throws(
      [&] {
        auto bad = pool;
        bad.output_dtype = TensorDType::Float32;
        SimaBEVPool node(bad);
      },
      "SimaBEVPool: output_dtype", "SimaBEVPool rejects an FP32 bev");
  const std::vector<std::pair<std::function<void(SimaCenterHeadDecodeOptions&)>, std::string>>
      invalid{{[](auto& o) { o.tasks.clear(); }, "tasks must hold"},
              {[](auto& o) { o.tasks[1].classes = 0; }, "every head task needs"},
              {[](auto& o) { o.tasks[1].nms = SimaCenterHeadNms::Unspecified; },
               "every head task must state"},
              {[](auto& o) { o.out_size_factor = 0; }, "out_size_factor, top_k"},
              {[](auto& o) { o.top_k = 0; }, "out_size_factor, top_k"},
              {[](auto& o) { o.post_max_per_task = 0; }, "out_size_factor, top_k"},
              {[](auto& o) { o.post_center_range[3] = o.post_center_range[0]; },
               "post_center_range must span"},
              {[](auto& o) { o.post_center_range[4] = o.post_center_range[1]; },
               "post_center_range must span"},
              {[](auto& o) { o.rot_input = -1; }, "head input ports"}};
  for (const auto& [change, needle] : invalid)
    require_throws(
        [&] {
          auto bad = head;
          change(bad);
          SimaCenterHeadDecode node(bad);
        },
        "SimaCenterHeadDecode: " + needle, "SimaCenterHeadDecode rejects options: " + needle);
  auto no_velocity = head;
  no_velocity.velocity = false;
  no_velocity.vel_input = -1; // not read without velocity
  SimaCenterHeadDecode{no_velocity};
  require_throws([] { ResizeArgMax node({.output_width = 0, .output_height = 512}); },
                 "ResizeArgMax: output_width", "ResizeArgMax rejects an empty class map");
}

// --------------------------------------------------------------------------
// Cold Scheduler admission (needs the published cohort's Kernels capabilities)
// --------------------------------------------------------------------------
void admit(const kr::KernelRequestPlan& plan, const std::string& label) {
  require(rt::find_kernel_operation(plan.operation) != nullptr,
          "Scheduler set has no '" + plan.operation +
              "' kernel; update the published Scheduler cohort and its Kernels provider "
              "using Core's normal dependency acquisition (deps/manifest.json)");
  auto checked =
      rt::check_kernel({plan.operation, plan.target, plan.inputs, plan.outputs, plan.parameters});
  if (const auto* error = std::get_if<rt::Error>(&checked))
    throw std::runtime_error(label + " admission: " + error->field + ": " + error->message);
  auto inspected = rt::inspect_kernel(std::get<rt::KernelExecutable>(checked));
  require(std::holds_alternative<rt::KernelInspection>(inspected), label + " inspection");
  const auto& view = std::get<rt::KernelInspection>(inspected);
  require(view.target() == plan.target && view.outputs().size() == plan.outputs.size(),
          label + " checked target and arity");
}

void scheduler_admission() {
  for (const auto target : {SimaKernelTarget::CPU, SimaKernelTarget::DSP}) {
    const std::string t = target == SimaKernelTarget::CPU ? " A65" : " EV74";
    // PointPillars production geometry.
    SimaVoxelizeOptions vox;
    vox.voxel_size = {0.25f, 0.25f, 8.0f};
    vox.point_cloud_range = {-50.0f, -50.0f, -5.0f, 50.0f, 50.0f, 3.0f};
    vox.quantization = {2.720007f, 8, SimaQuantRounding::NearestEven};
    vox.max_pillars = 40000;
    vox.max_points_per_pillar = 64;
    vox.target = target;
    const std::array vf{fact({600000, 4}, rt::DType::Float32), fact({1}, rt::DType::Int32)};
    admit(kr::voxelize_request(vox, vf), "voxelize" + t);
    const SimaPillarScatterOptions ps{400, 400, -128, target};
    const std::array pf{fact({1, 40000, 1, 64}, rt::DType::Int8),
                        fact({40000, 2}, rt::DType::Int32), fact({1}, rt::DType::Int32)};
    admit(kr::pillar_scatter_request(ps, pf), "pillar_scatter" + t);
    // BEVFusion camera-only production geometry.
    SimaBEVPoolOptions pool;
    pool.cells = {256, 256, 1};
    pool.depth_zero_point = -128;
    pool.context_zero_point = -5;
    pool.plan_format = SimaBEVPoolPlanFormat::V2;
    pool.quantization = {0.0024844530f, 0, SimaQuantRounding::NearestEven};
    pool.target = target;
    const std::array bf{fact({6, 32, 88, 118}, rt::DType::Int8),
                        fact({6, 32, 88, 80}, rt::DType::Int8),
                        fact({100000000}, rt::DType::UInt8)};
    admit(kr::bev_pool_request(pool, bf), "bev_pool" + t);

    // BF16 variants of the same production requests.
    vox.output_dtype = TensorDType::BFloat16;
    vox.quantization = {};
    admit(kr::voxelize_request(vox, vf), "voxelize BF16" + t);
    const SimaPillarScatterOptions ps16{400, 400, 0, target};
    const std::array pf16{fact({1, 40000, 1, 64}, rt::DType::BFloat16),
                          fact({40000, 2}, rt::DType::Int32), fact({1}, rt::DType::Int32)};
    admit(kr::pillar_scatter_request(ps16, pf16), "pillar_scatter BF16" + t);
    const std::array bf16{fact({6, 32, 88, 118}, rt::DType::BFloat16),
                          fact({6, 32, 88, 80}, rt::DType::BFloat16),
                          fact({100000000}, rt::DType::UInt8)};
    pool.depth_zero_point = pool.context_zero_point = 0;
    pool.quantization = {8.13f, 0, SimaQuantRounding::NearestEven};
    admit(kr::bev_pool_request(pool, bf16), "bev_pool BF16->INT8" + t);
    pool.output_dtype = TensorDType::BFloat16;
    pool.quantization = {};
    admit(kr::bev_pool_request(pool, bf16), "bev_pool BF16->BF16" + t);
    // INT8 inputs cannot produce a BF16 bev, on either target.
    const auto mixed = kr::bev_pool_request(pool, bf);
    require(std::holds_alternative<rt::Error>(rt::check_kernel(
                {mixed.operation, mixed.target, mixed.inputs, mixed.outputs, mixed.parameters})),
            "bev_pool INT8->BF16 must be rejected" + t);
  }
  SimaBEVPoolPlanOptions plan;
  for (int w = 0; w < 88; ++w)
    plan.xs.push_back(static_cast<float>(w) * 8.0f);
  for (int h = 0; h < 32; ++h)
    plan.ys.push_back(static_cast<float>(h) * 8.0f);
  for (int d = 0; d < 118; ++d)
    plan.ds.push_back(1.0f + 0.5f * static_cast<float>(d));
  plan.bx = {-51.0f, -51.0f, 0.0f};
  plan.dx = {0.4f, 0.4f, 20.0f};
  plan.nx = {256, 256, 1};
  plan.format = SimaBEVPoolPlanFormat::V2;
  plan.context_channels = 80;
  plan.cache_plan = true;
  const std::array cf{fact({6, 4, 4}, rt::DType::Float32), fact({6, 4, 4}, rt::DType::Float32),
                      fact({6, 4, 4}, rt::DType::Float32), fact({4, 4}, rt::DType::Float32)};
  admit(kr::bev_pool_plan_request(plan, cf), "bev_pool_plan A65 format 2");
  plan.target = SimaKernelTarget::DSP;
  const auto ev = kr::bev_pool_plan_request(plan, cf);
  auto checked = rt::check_kernel({ev.operation, ev.target, ev.inputs, ev.outputs, ev.parameters});
  require(std::holds_alternative<rt::Error>(checked),
          "bev_pool_plan has no EV74 implementation and must not fall back");
  // Qualify Core's size calculation against the provider, including both
  // formats and scalar widths, without duplicating the provider's constants.
  plan.target = SimaKernelTarget::CPU;
  for (const auto format : {SimaBEVPoolPlanFormat::V1, SimaBEVPoolPlanFormat::V2}) {
    for (const auto dtype : {TensorDType::Int8, TensorDType::BFloat16}) {
      plan.format = format;
      plan.input_dtype = dtype;
      const auto capacity = static_cast<std::int64_t>(kr::bev_pool_plan_capacity_bytes(plan, 6));
      plan.plan_capacity_bytes = capacity;
      admit(kr::bev_pool_plan_request(plan, cf), "bev_pool_plan exact capacity");
      plan.plan_capacity_bytes = capacity - 1;
      const auto small = kr::bev_pool_plan_request(plan, cf);
      const auto rejected = rt::check_kernel(
          {small.operation, small.target, small.inputs, small.outputs, small.parameters});
      const auto* error = std::get_if<rt::Error>(&rejected);
      require(error != nullptr, "bev_pool_plan must reject one byte below its capacity bound");
      require_contains(error->field, "outputs[0]", "plan rejection must concern output capacity");
    }
  }
  // CenterPoint's nuScenes head on a 128x128 grid: FP32 heads, and BF16 heads whose heatmap and
  // rot are padded to 16 channels per cell, as the MLA writes them.
  auto head = ref::centerhead_decode_case().options;
  head.tasks.clear();
  for (const auto& [classes, radius] :
       {std::pair{1, 4.0f}, {2, 12.0f}, {2, 10.0f}, {1, 1.0f}, {2, 0.85f}, {2, 0.175f}})
    head.tasks.push_back({classes, SimaCenterHeadNms::Circle, radius, 0.0f});
  head.top_k = 500;
  head.post_max_per_task = 83;
  const std::array hf{fact({1, 128, 128, 10}, rt::DType::Float32),
                      fact({1, 128, 128, 48}, rt::DType::Float32),
                      fact({1, 128, 128, 12}, rt::DType::Float32)};
  admit(kr::centerhead_decode_request(head, hf), "centerhead_decode A65");
  const std::vector<std::int64_t> padded{128 * 128 * 32, 128 * 32, 32, 2};
  const std::array hb{fact({1, 128, 128, 10}, rt::DType::BFloat16, padded),
                      fact({1, 128, 128, 48}, rt::DType::BFloat16),
                      fact({1, 128, 128, 12}, rt::DType::BFloat16, padded)};
  admit(kr::centerhead_decode_request(head, hb), "centerhead_decode BF16 padded A65");
  // range_min has no default: an omitted one is rejected, and the origin {0, 0} is valid.
  auto placed = head;
  placed.range_min = SimaCenterHeadDecodeOptions{}.range_min;
  const auto omitted = kr::centerhead_decode_request(placed, hf);
  const auto unplaced = rt::check_kernel(
      {omitted.operation, omitted.target, omitted.inputs, omitted.outputs, omitted.parameters});
  const auto* range_error = std::get_if<rt::Error>(&unplaced);
  require(range_error != nullptr, "centerhead_decode must reject an omitted range_min");
  require_contains(range_error->field, "range_min", "the rejection must name range_min");
  placed.range_min = {0.0f, 0.0f};
  admit(kr::centerhead_decode_request(placed, hf), "centerhead_decode at the origin");
  // Every head on a port of its own, no velocity, and rotate NMS on the first head task.
  const std::array split{
      fact({1, 8, 8, 4}, rt::DType::Float32), fact({1, 8, 8, 2}, rt::DType::Float32),
      fact({1, 8, 8, 6}, rt::DType::Float32), fact({1, 8, 8, 4}, rt::DType::Float32),
      fact({1, 8, 8, 3}, rt::DType::Float32)};
  admit(kr::centerhead_decode_request(ref::centerhead_decode_split_options(), split),
        "centerhead_decode five ports, rotate NMS");
  head.target = SimaKernelTarget::DSP;
  const auto ch = kr::centerhead_decode_request(head, hf);
  require(std::holds_alternative<rt::Error>(
              rt::check_kernel({ch.operation, ch.target, ch.inputs, ch.outputs, ch.parameters})),
          "centerhead_decode has no EV74 implementation and must not fall back");
}

// --------------------------------------------------------------------------
// Stage contracts compiled from a graph-ingress Sample
// --------------------------------------------------------------------------
// BF16 bits as a BF16 tensor (from_vector has no BF16 overload).
Tensor bf16_tensor(const std::vector<std::uint16_t>& bits, std::vector<std::int64_t> shape) {
  auto tensor = Tensor::from_vector(bits, std::move(shape), TensorMemory::CPU);
  tensor.dtype = TensorDType::BFloat16;
  return tensor;
}

CompiledNodeContract compile(const Node& node, const TensorList& tensors) {
  ContractCompileInput input;
  input.node_index = 3;
  input.ingress.ingress_sample = sample_from_tensors(tensors);
  CompiledNodeContract compiled;
  std::string error;
  const auto* provider = dynamic_cast<const NodeContractProvider*>(&node);
  require(provider && provider->compile_node_contract(input, &compiled, &error),
          node.kind() + " contract: " + error);
  require(compiled.kernel && compiled.kernel->recipe && compiled.renderable &&
              compiled.plugin_kind == "kernel" &&
              compiled.element_name == node.element_names(3).front(),
          node.kind() + " compiled kernel stage identity");
  require(compiled.kernel->recipe->members.size() == 1, node.kind() + " runs one member");
  const auto& member = compiled.kernel->recipe->members.front();
  const auto& runtime = compiled.kernel->runtime_contract;
  require(member.inputs.size() == tensors.size() &&
              runtime.logical_inputs.size() == tensors.size() &&
              runtime.input_bindings.size() == tensors.size(),
          node.kind() + " binds every ingress tensor");
  require(member.outputs.size() == runtime.logical_outputs.size() &&
              runtime.physical_outputs.size() == runtime.logical_outputs.size(),
          node.kind() + " publishes every checked output");
  return compiled;
}

void ingress_contracts() {
  using ref::to_channels_last;
  const auto v = ref::voxelize_case();
  const auto n = static_cast<std::int64_t>(v.points.size() / 4);
  auto compiled = compile(
      SimaVoxelize(v.options),
      {Tensor::from_vector(v.points, {n, 4}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::int32_t>{v.point_count}, {1}, TensorMemory::CPU)});
  auto& outputs = compiled.kernel->runtime_contract.logical_outputs;
  require(outputs[0].shape == std::vector<std::int64_t>{1, 3, 8, 10} &&
              outputs[0].dtype == "INT8" && outputs[1].dtype == "INT32" &&
              outputs[2].shape == std::vector<std::int64_t>{1},
          "SimaVoxelize stage outputs");

  // Two views into one carrier. The logical input places each view and the
  // member port is relative to it: the Scheduler adds both, so a port that
  // repeated the view's offset would read past the carrier.
  {
    namespace specs = pipeline_internal::sima::specbuilders;
    const std::uint64_t points_at = 64, points_bytes = v.points.size() * sizeof(float);
    const std::uint64_t count_at = points_at + points_bytes + 64, carrier = count_at + 4 + 64;
    CompiledNodeContract upstream;
    auto& produced = upstream.kernel.emplace().runtime_contract;
    produced.physical_outputs.push_back(specs::build_physical_buffer_static_spec(
        0, 0, carrier, pipeline_internal::sima::DeviceKind::Cpu, "shared"));
    produced.logical_outputs.push_back(specs::build_logical_output_static_spec(
        0, 0, 0, 0, 0, {n, 4}, "FP32", "", "points", "points", "shared",
        static_cast<std::int64_t>(points_at), points_bytes));
    produced.logical_outputs.push_back(specs::build_logical_output_static_spec(
        1, 1, 0, 1, 1, {1}, "INT32", "", "point_count", "point_count", "shared",
        static_cast<std::int64_t>(count_at), sizeof(std::int32_t)));
    ContractCompileInput input;
    input.node_index = 3;
    input.immediate_upstream = &upstream;
    CompiledNodeContract shared;
    std::string error;
    require(SimaVoxelize(v.options).compile_node_contract(input, &shared, &error),
            "SimaVoxelize shared-carrier contract: " + error);
    const auto& member = shared.kernel->recipe->members.front();
    const auto& runtime = shared.kernel->runtime_contract;
    const auto& logical = runtime.logical_inputs;
    require(runtime.physical_inputs.size() == 1 &&
                runtime.physical_inputs.front().physical_index == 0 &&
                runtime.physical_inputs.front().size_bytes == carrier,
            "SimaVoxelize retains one shared physical carrier");
    const std::array<std::uint64_t, 2> bytes{points_bytes, sizeof(std::int32_t)};
    const std::array<std::uint64_t, 2> at{points_at, count_at};
    require(member.inputs.size() == at.size() && logical.size() == at.size(),
            "SimaVoxelize shared-carrier arity");
    require(runtime.input_bindings.size() == at.size(), "SimaVoxelize shared-carrier bindings");
    for (std::size_t i = 0; i < at.size(); ++i) {
      require(member.inputs[i].byte_offset == 0 &&
                  logical[i].byte_offset == static_cast<std::int64_t>(at[i]) &&
                  logical[i].size_bytes == bytes[i],
              "SimaVoxelize shared-carrier input " + std::to_string(i) +
                  " retains its own span, placed once by its logical view");
      const auto& binding = runtime.input_bindings[i];
      require(binding.src_logical_output_index == static_cast<int>(i) &&
                  binding.src_output_slot == static_cast<int>(i) &&
                  binding.src_physical_output_index == 0 &&
                  binding.src_physical_size_bytes == carrier &&
                  binding.src_physical_byte_offset == 0,
              "SimaVoxelize retains authored producer coordinates for input " + std::to_string(i));
    }

    // A view shorter than its shape implies must be refused even though the
    // carrier holds the bytes: they belong to the neighbouring tensor.
    produced.logical_outputs[0].size_bytes = points_bytes - 16;
    require_throws(
        [&] {
          CompiledNodeContract truncated;
          if (!SimaVoxelize(v.options).compile_node_contract(input, &truncated, &error))
            throw std::invalid_argument(error);
        },
        "the checked request reads", "SimaVoxelize view shorter than its tensor");
  }

  const auto p = ref::pillar_scatter_case();
  const auto m = static_cast<std::int64_t>(p.pillars), ch = static_cast<std::int64_t>(p.channels);
  compiled =
      compile(SimaPillarScatter(p.options),
              {Tensor::from_vector(p.features, {m, ch}, TensorMemory::CPU),
               Tensor::from_vector(p.coordinates, {m, 2}, TensorMemory::CPU),
               Tensor::from_vector(std::vector<std::int32_t>{p.count}, {1}, TensorMemory::CPU)});
  const auto& canvas = compiled.kernel->runtime_contract.logical_outputs.front();
  require(canvas.shape == std::vector<std::int64_t>{1, 4, 6, 16} &&
              canvas.publication_relation ==
                  pipeline_internal::sima::PublicationViewRelation::PackedStorage &&
              compiled.kernel->runtime_contract.physical_outputs.front().size_bytes >= 4 * 6 * 16,
          "SimaPillarScatter publishes the tiled canvas through an explicit physical view");

  const auto c = ref::bev_pool_plan_case();
  std::vector<float> c2l, k, aug;
  for (std::size_t i = 0; i < 2; ++i) {
    c2l.insert(c2l.end(), c.calibration.camera2lidar[i].begin(),
               c.calibration.camera2lidar[i].end());
    k.insert(k.end(), c.calibration.intrinsics[i].begin(), c.calibration.intrinsics[i].end());
    aug.insert(aug.end(), c.calibration.img_aug[i].begin(), c.calibration.img_aug[i].end());
  }
  const std::vector<float> lidar(c.calibration.lidar_aug.begin(), c.calibration.lidar_aug.end());
  compiled =
      compile(SimaBEVPoolPlan(c.options), {Tensor::from_vector(c2l, {2, 4, 4}, TensorMemory::CPU),
                                           Tensor::from_vector(k, {2, 4, 4}, TensorMemory::CPU),
                                           Tensor::from_vector(aug, {2, 4, 4}, TensorMemory::CPU),
                                           Tensor::from_vector(lidar, {4, 4}, TensorMemory::CPU)});
  require(compiled.kernel->runtime_contract.logical_outputs.front().shape ==
                  std::vector<std::int64_t>{228} &&
              compiled.kernel->recipe->target == rt::Target::A65,
          "SimaBEVPoolPlan stage output");

  for (const auto target : {SimaKernelTarget::CPU, SimaKernelTarget::DSP}) {
    auto b = ref::bev_pool_case(target);
    compiled = compile(SimaBEVPool(b.options),
                       {Tensor::from_vector(to_channels_last(b.depth, 2, 2, 2, 3), {2, 2, 3, 2},
                                            TensorMemory::CPU),
                        Tensor::from_vector(to_channels_last(b.context, 2, 16, 2, 3), {2, 2, 3, 16},
                                            TensorMemory::CPU),
                        Tensor::from_vector(b.plan, {static_cast<std::int64_t>(b.plan.size())},
                                            TensorMemory::CPU)});
    const auto& bev = compiled.kernel->runtime_contract.logical_outputs.front();
    require(bev.shape == std::vector<std::int64_t>{1, 4, 4, 16} && bev.stride_bytes.empty() &&
                bev.layout == "NHWC" &&
                compiled.kernel->recipe->target == kr::kernel_target(target),
            "SimaBEVPool stage publishes a dense NHWC bev on the selected target");
    // A downstream reduction sees the same NHWC metadata: ArgMax over axis 3,
    // the channels, takes [1,nX,nY,nZ*C].
    ContractCompileInput downstream;
    downstream.immediate_upstream = &compiled;
    SimaArgMaxOptions options;
    options.axis = 3;
    CompiledNodeContract argmax;
    std::string diagnostic;
    require(SimaArgMax(options).compile_node_contract(downstream, &argmax, &diagnostic),
            "ArgMax must reduce the NHWC bev's channels: " + diagnostic);
    const auto inspected = rt::inspect_kernel(argmax.kernel->recipe->members.front().executable);
    require(std::holds_alternative<rt::KernelInspection>(inspected) &&
                std::get<rt::KernelInspection>(inspected).inputs().front().shape ==
                    std::vector<std::int64_t>{1, 4, 4, 16},
            "ArgMax consumes the published NHWC bev shape");
  }

  // BF16 stage contracts.
  const auto v16 = ref::voxelize_case_bf16();
  compiled = compile(
      SimaVoxelize(v16.options),
      {Tensor::from_vector(v16.points, {n, 4}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::int32_t>{v16.point_count}, {1}, TensorMemory::CPU)});
  require(compiled.kernel->runtime_contract.logical_outputs[0].dtype == "BF16" &&
              compiled.kernel->runtime_contract.physical_outputs[0].size_bytes >= 3 * 8 * 10 * 2,
          "SimaVoxelize BF16 stage output");
  const auto p16 = ref::pillar_scatter_case_bf16();
  compiled =
      compile(SimaPillarScatter(p16.options),
              {bf16_tensor(p16.features_bf16, {1, m, 1, ch}),
               Tensor::from_vector(p16.coordinates, {m, 2}, TensorMemory::CPU),
               Tensor::from_vector(std::vector<std::int32_t>{p16.count}, {1}, TensorMemory::CPU)});
  const auto& canvas16 = compiled.kernel->runtime_contract.logical_outputs.front();
  require(canvas16.dtype == "BF16" && canvas16.shape == std::vector<std::int64_t>{1, 4, 6, 16} &&
              canvas16.publication_relation ==
                  pipeline_internal::sima::PublicationViewRelation::PackedStorage,
          "SimaPillarScatter BF16 canvas keeps its tiled physical view");
  {
    ContractCompileInput downstream;
    downstream.immediate_upstream = &compiled;
    SimaArgMaxOptions options;
    options.axis = 3;
    CompiledNodeContract argmax;
    std::string diagnostic;
    require(SimaArgMax(options).compile_node_contract(downstream, &argmax, &diagnostic),
            "ArgMax must consume checked BF16 tile layout: " + diagnostic);
    auto inspected = rt::inspect_kernel(argmax.kernel->recipe->members.front().executable);
    require(std::holds_alternative<rt::KernelInspection>(inspected) &&
                std::holds_alternative<rt::MlaTiled>(
                    std::get<rt::KernelInspection>(inspected).inputs().front().layout),
            "ArgMax lost the producer's physical BF16 layout");
  }
  // Existing dense producers can legally remove singleton axes at publication.
  // Forwarding their raw execution shape would regress model->ArgMax paths.
  {
    // Cast supports BF16 <-> FP32; the fixture tests logical-rank publication,
    // not dequantization. Keep the checked execution shape deliberately rank 4.
    rt::TensorSpec cast_input{{1, 1, 1, 32}, rt::DType::BFloat16};
    rt::TensorSpec cast_output{{1, 1, 1, 32}, rt::DType::Float32};
    auto checked =
        rt::check_kernel({"cast", rt::Hardware::A65, {&cast_input, 1}, {&cast_output, 1}, {}});
    require(std::holds_alternative<rt::KernelExecutable>(checked),
            "singleton projection fixture cast must admit");
    auto producer = compiled;
    auto recipe = std::make_shared<pipeline_internal::sima::KernelStageRecipe>();
    rt::TensorStageMember member;
    member.executable = std::get<rt::KernelExecutable>(std::move(checked));
    member.outputs.push_back({0, 0, rt::TensorStagePortSource::Output});
    recipe->members.push_back(std::move(member));
    producer.kernel->recipe = recipe;
    auto& logical = producer.kernel->runtime_contract.logical_outputs.front();
    logical.dtype = "FP32";
    logical.shape = {1, 32};
    logical.stride_bytes.clear();
    logical.size_bytes = 128;
    logical.publication_relation = pipeline_internal::sima::PublicationViewRelation::SingletonAxes;
    producer.kernel->runtime_contract.physical_outputs.front().size_bytes = 128;
    const auto selected = pipeline_internal::compiled_kernel_output_tensor(&producer, 0);
    require(selected && selected->shape == cast_output.shape,
            "unique complete producer output keeps its checked physical specification");
    require(!pipeline_internal::compiled_kernel_output_tensor(&producer, 8),
            "missing backend output cannot borrow another tensor's specification");
    auto partial = producer;
    auto partial_recipe = std::make_shared<pipeline_internal::sima::KernelStageRecipe>(*recipe);
    partial_recipe->members.front().outputs.front().byte_offset = 4;
    partial.kernel->recipe = partial_recipe;
    require(!pipeline_internal::compiled_kernel_output_tensor(&partial, 0),
            "offset producer output requires an explicit view, not the whole tensor");
    auto shared = producer;
    auto shared_recipe = std::make_shared<pipeline_internal::sima::KernelStageRecipe>(*recipe);
    shared_recipe->members.front().outputs.push_back(
        shared_recipe->members.front().outputs.front());
    shared.kernel->recipe = shared_recipe;
    require(!pipeline_internal::compiled_kernel_output_tensor(&shared, 0),
            "multiple ports writing one backend output cannot supply a unique tensor");
    shared_recipe->members.front().outputs.pop_back();
    shared_recipe->members.push_back(shared_recipe->members.front());
    require(!pipeline_internal::compiled_kernel_output_tensor(&shared, 0),
            "multiple members writing one backend output cannot supply a unique tensor");
    ContractCompileInput downstream;
    downstream.immediate_upstream = &producer;
    SimaArgMaxOptions options;
    options.axis = 1;
    CompiledNodeContract argmax;
    std::string diagnostic;
    require(SimaArgMax(options).compile_node_contract(downstream, &argmax, &diagnostic),
            "ArgMax must retain dense published singleton projection: " + diagnostic);
    const auto inspected = rt::inspect_kernel(argmax.kernel->recipe->members.front().executable);
    require(std::holds_alternative<rt::KernelInspection>(inspected) &&
                std::get<rt::KernelInspection>(inspected).inputs().front().shape ==
                    std::vector<std::int64_t>{1, 32},
            "ArgMax replaced the published shape with raw execution dimensions");
  }
  for (const auto output : {TensorDType::BFloat16, TensorDType::Int8}) {
    auto b = ref::bev_pool_case_bf16(SimaKernelTarget::DSP, output);
    compiled = compile(SimaBEVPool(b.options),
                       {bf16_tensor(to_channels_last(b.depth_bf16, 2, 2, 2, 3), {2, 2, 3, 2}),
                        bf16_tensor(to_channels_last(b.context_bf16, 2, 16, 2, 3), {2, 2, 3, 16}),
                        Tensor::from_vector(b.plan, {static_cast<std::int64_t>(b.plan.size())},
                                            TensorMemory::CPU)});
    const auto& bev = compiled.kernel->runtime_contract.logical_outputs.front();
    const bool wide = output == TensorDType::BFloat16;
    require(bev.dtype == (wide ? "BF16" : "INT8") &&
                bev.shape == std::vector<std::int64_t>{1, 4, 4, 16} && bev.stride_bytes.empty() &&
                bev.layout == "NHWC",
            "SimaBEVPool BF16 stage publishes a dense NHWC bev of its dtype");
  }

  const auto h = ref::centerhead_decode_case();
  compiled = compile(SimaCenterHeadDecode(h.options),
                     {Tensor::from_vector(h.heatmap, {1, 8, 8, 3}, TensorMemory::CPU),
                      Tensor::from_vector(h.box, {1, 8, 8, 16}, TensorMemory::CPU),
                      Tensor::from_vector(h.rot, {1, 8, 8, 4}, TensorMemory::CPU)});
  require(compiled.kernel->runtime_contract.logical_outputs[0].shape ==
              std::vector<std::int64_t>{4, 9},
          "SimaCenterHeadDecode stage outputs");

  // Structural failures surface the Node's own diagnostic, before admission.
  ContractCompileInput input;
  input.ingress.ingress_sample = sample_from_tensors(
      {Tensor::from_vector(std::vector<float>(8, 0.0f), {2, 4}, TensorMemory::CPU)});
  CompiledNodeContract out;
  std::string error;
  require(!SimaVoxelize(v.options).compile_node_contract(input, &out, &error),
          "SimaVoxelize accepted a Sample without point_count");
  require_contains(error, "SimaVoxelize: expects 2 input tensors", "SimaVoxelize arity diagnostic");
  Tensor retained_tile = bf16_tensor(std::vector<std::uint16_t>(16, 0x3F80), {1, 1, 1, 16});
  retained_tile.semantic.tess = TessSpec{{1, 1, 1, 16}, "MLA_TILED_BF16_COMPACT", {0, 1, 2, 3}, 32};
  ContractCompileInput retained;
  retained.ingress.ingress_sample = sample_from_tensors({retained_tile});
  SimaArgMaxOptions argmax_options;
  argmax_options.axis = 3;
  require(!SimaArgMax(argmax_options).compile_node_contract(retained, &out, &error),
          "ArgMax treated unsupported explicit tiled graph ingress as dense");
  require_contains(error, "detessellate", "tiled ingress requires explicit layout admission");
  ContractCompileInput empty;
  require(!SimaBEVPool(ref::bev_pool_case().options).compile_node_contract(empty, &out, &error),
          "SimaBEVPool compiled without an upstream contract");
  require_contains(error, "SimaBEVPool requires a typed upstream tensor contract",
                   "SimaBEVPool missing upstream diagnostic");
  CompiledNodeContract empty_producer;
  empty_producer.kernel.emplace();
  empty.immediate_upstream = &empty_producer;
  empty.ingress.ingress_sample = sample_from_tensors(
      {Tensor::from_vector(v.points, {n, 4}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::int32_t>{v.point_count}, {1}, TensorMemory::CPU)});
  require(!SimaVoxelize(v.options).compile_node_contract(empty, &out, &error),
          "an authored empty producer cannot silently fall back to graph ingress");
  require_contains(error, "requires a typed upstream tensor contract",
                   "empty upstream diagnostic preserves producer authority");
}
// Authored producer contracts and graph ingress must retain the same semantic
// authority. These are cold checks of real Scheduler executables, not kernels
// numerical substitutes or fake provider registrations.
CompiledNodeContract producer_contract(std::span<const kr::TensorFact> facts) {
  namespace si = pipeline_internal::sima;
  namespace specs = si::specbuilders;
  CompiledNodeContract result;
  auto& runtime = result.kernel.emplace().runtime_contract;
  for (std::size_t i = 0; i < facts.size(); ++i) {
    const auto& fact = facts[i];
    const auto index = static_cast<int>(i);
    const auto name = "input_" + std::to_string(i);
    const auto bytes = kr::checked_tensor_bytes(fact.shape, fact.dtype, "test fixture");
    std::optional<si::QuantStaticSpec> quant;
    if (fact.quant) {
      quant.emplace();
      if (fact.quant->axis >= 0) {
        quant->granularity = si::QuantGranularity::PerAxis;
        quant->axis = fact.quant->axis;
        quant->scales = fact.quant->scales;
        quant->zero_points = fact.quant->zero_points;
      } else {
        quant->scales = {fact.quant->scale};
        quant->zero_points = {fact.quant->zero_point};
      }
    }
    auto output = specs::build_logical_output_static_spec(
        index, index, index, index, index, fact.shape, kr::dtype_token(fact.dtype), fact.layout,
        name, name, name, 0, bytes, quant);
    output.stride_bytes = fact.stride_bytes;
    runtime.logical_outputs.push_back(std::move(output));
    runtime.physical_outputs.push_back(
        specs::build_physical_buffer_static_spec(index, index, bytes, si::DeviceKind::Cpu, name));
  }
  return result;
}

CompiledNodeContract compile_upstream(const NodeContractProvider& node,
                                      const CompiledNodeContract& upstream) {
  ContractCompileInput input;
  input.node_index = 3;
  input.immediate_upstream = &upstream;
  CompiledNodeContract result;
  std::string error;
  const bool ok = node.compile_node_contract(input, &result, &error);
  if (!ok)
    throw std::invalid_argument(error);
  return result;
}

void semantic_contracts() {
  const auto fixture = ref::bev_pool_case();
  auto pool = fixture.options;
  auto depth = Tensor::from_vector(std::vector<std::int8_t>(12), {2, 1, 2, 3}, TensorMemory::CPU);
  depth.strides_bytes = {6, 1, 3, 1};
  const auto physical = ref::to_channels_last(fixture.context, 2, 16, 2, 3);
  auto context = Tensor::from_vector(physical, {2, 16, 2, 3}, TensorMemory::CPU);
  context.strides_bytes = {96, 1, 48, 16};
  auto cpu_context = context;
  // Borrowed Gst storage preserves this physical layout; CPU-owned ingress
  // instead packs the logical CHW values, as covered by the ArgMax ingress test.
  {
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> buffer(
        gst_buffer_new_allocate(nullptr, physical.size(), nullptr), gst_buffer_unref);
    require(buffer && gst_buffer_fill(buffer.get(), 0, physical.data(), physical.size()) ==
                          physical.size(),
            "could not fill borrowed Pool context carrier");
    std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(
        gst_sample_new(buffer.get(), nullptr, nullptr, nullptr), gst_sample_unref);
    require(bool(sample), "could not retain Pool context sample");
    context.storage = pipeline_internal::make_gst_sample_storage(sample.get());
    require(bool(context.storage), "could not wrap Pool context storage");
  }
  const auto plan = Tensor::from_vector(std::vector<std::uint8_t>(228), {228}, TensorMemory::CPU);
  const auto check_pool = [](const CompiledNodeContract& compiled) {
    const auto inspected = rt::inspect_kernel(compiled.kernel->recipe->members.front().executable);
    require(std::holds_alternative<rt::KernelInspection>(inspected), "Pool semantic inspection");
    const auto& view = std::get<rt::KernelInspection>(inspected);
    require(view.inputs()[0].shape == std::vector<std::int64_t>{2, 1, 2, 3} &&
                view.inputs()[1].shape == std::vector<std::int64_t>{2, 16, 2, 3},
            "Pool must not reinterpret singleton logical CHW axes as NHWC");
    const auto* strides = std::get_if<rt::Strided>(&view.inputs()[1].layout);
    require(strides && strides->strides_bytes[0] == 96 && strides->strides_bytes[1] == 1 &&
                strides->strides_bytes[2] == 48 && strides->strides_bytes[3] == 16,
            "Pool must retain the context's physical channels-last strides");
    const auto& bev = compiled.kernel->runtime_contract.logical_outputs.front();
    require(bev.layout == "NHWC" && view.outputs()[0].shape == bev.shape &&
                std::holds_alternative<rt::Contiguous>(view.outputs()[0].layout),
            "Pool requests and publishes one Contiguous NHWC bev");
  };
  // Public coarse layout and explicit per-axis semantics are both existing
  // sources of logical authority; neither changes the physical strides.
  depth.layout = context.layout = TensorLayout::CHW;
  check_pool(compile(SimaBEVPool(pool), {depth, context, plan}));
  {
    cpu_context.layout = TensorLayout::CHW;
    ContractCompileInput packed;
    packed.ingress.ingress_sample = sample_from_tensors({depth, cpu_context, plan});
    CompiledNodeContract rejected;
    std::string error;
    require(!SimaBEVPool(pool).compile_node_contract(packed, &rejected, &error),
            "Pool must not treat packed CPU-owned CHW bytes as channels-last storage");
    require_contains(error, "is neither dense channels-last nor channels-last strided",
                     "packed CPU-owned Pool context storage diagnostic");
  }
  depth.layout = context.layout = TensorLayout::Unknown;
  depth.axis_semantics = context.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::C,
                                                   TensorAxisSemantic::H, TensorAxisSemantic::W};
  check_pool(compile(SimaBEVPool(pool), {depth, context, plan}));
  {
    auto conflicting = depth;
    conflicting.layout = TensorLayout::HWC;
    ContractCompileInput bad;
    bad.ingress.ingress_sample = sample_from_tensors({conflicting, context, plan});
    CompiledNodeContract rejected;
    std::string error;
    require(!SimaBEVPool(pool).compile_node_contract(bad, &rejected, &error),
            "ingress cannot disagree about logical axis order");
    require_contains(error, "layout", "conflicting ingress layout diagnostic");
    conflicting = depth;
    conflicting.axis_semantics.pop_back();
    bad.ingress.ingress_sample = sample_from_tensors({conflicting, context, plan});
    require(!SimaBEVPool(pool).compile_node_contract(bad, &rejected, &error),
            "ingress axis semantics must match the tensor rank");
    require_contains(error, "axis", "ingress axis rank diagnostic");
  }
  std::array facts{fact(depth.shape, rt::DType::Int8, depth.strides_bytes),
                   fact(context.shape, rt::DType::Int8, context.strides_bytes),
                   fact(plan.shape, rt::DType::UInt8)};
  facts[0].layout = facts[1].layout = "NCHW"; // Normalize rank4 producer spelling.
  check_pool(compile_upstream(SimaBEVPool(pool), producer_contract(facts)));
  facts[0] = fact({2, 2, 3, 1}, rt::DType::Int8);
  facts[1] = fact({2, 2, 3, 16}, rt::DType::Int8);
  facts[0].layout = facts[1].layout = "NHWC";
  check_pool(compile_upstream(SimaBEVPool(pool), producer_contract(facts)));
  facts[1].quant =
      kr::Quantization{1, 0, 3, std::vector<double>(16, 0.25), std::vector<std::int64_t>(16, 0)};
  require_throws([&] { compile_upstream(SimaBEVPool(pool), producer_contract(facts)); },
                 "per-axis quantization", "compiled Pool input cannot lose per-channel metadata");
  context.semantic.quant.emplace();
  context.semantic.quant->axis = 1;
  context.semantic.quant->scales.assign(16, 0.25f);
  context.semantic.quant->zero_points.assign(16, 0);
  ContractCompileInput input;
  input.ingress.ingress_sample = sample_from_tensors({depth, context, plan});
  CompiledNodeContract result;
  std::string diagnostic;
  require(!SimaBEVPool(pool).compile_node_contract(input, &result, &diagnostic),
          "ingress Pool input cannot lose per-channel metadata");
  require_contains(diagnostic, "per-axis quantization", "ingress Pool quantization diagnostic");

  const auto scatter = ref::pillar_scatter_case().options;
  auto features = Tensor::from_vector(std::vector<std::int8_t>(80), {5, 16}, TensorMemory::CPU);
  features.semantic.quant.emplace();
  auto& quant = *features.semantic.quant;
  quant.axis = 1;
  quant.scales.assign(16, 0.125f);
  quant.scales[7] = 0.25f;
  quant.zero_points.assign(16, scatter.zero_point);
  const auto coordinates =
      Tensor::from_vector(std::vector<std::int32_t>(10), {5, 2}, TensorMemory::CPU);
  const auto count = Tensor::from_vector(std::vector<std::int32_t>{5}, {1}, TensorMemory::CPU);
  const auto check_scatter = [&](const CompiledNodeContract& compiled) {
    const auto& output = compiled.kernel->runtime_contract.logical_outputs.front();
    require(output.quant &&
                output.quant->granularity == pipeline_internal::sima::QuantGranularity::PerAxis &&
                output.quant->axis == 3 &&
                output.quant->scales ==
                    std::vector<double>(quant.scales.begin(), quant.scales.end()) &&
                output.quant->zero_points == std::vector<std::int64_t>(16, scatter.zero_point),
            "Scatter must preserve every channel's quantization at the remapped canvas axis");
  };
  check_scatter(compile(SimaPillarScatter(scatter), {features, coordinates, count}));
  std::array scatter_facts{fact({5, 16}, rt::DType::Int8), fact({5, 2}, rt::DType::Int32),
                           fact({1}, rt::DType::Int32)};
  scatter_facts[0].quant = kr::Quantization{1,
                                            0,
                                            1,
                                            {quant.scales.begin(), quant.scales.end()},
                                            {quant.zero_points.begin(), quant.zero_points.end()}};
  check_scatter(compile_upstream(SimaPillarScatter(scatter), producer_contract(scatter_facts)));
  scatter_facts[0].quant->axis = 0;
  require_throws(
      [&] { compile_upstream(SimaPillarScatter(scatter), producer_contract(scatter_facts)); },
      "trailing channel axis", "compiled Scatter rejects pillar-axis quantization");
  quant.zero_points[7] = scatter.zero_point == 0 ? 1 : 0;
  input.ingress.ingress_sample = sample_from_tensors({features, coordinates, count});
  require(!SimaPillarScatter(scatter).compile_node_contract(input, &result, &diagnostic),
          "ingress Scatter rejects incoherent per-channel empty fill");
  require_contains(diagnostic, "scalar empty-cell", "Scatter empty-fill diagnostic");

  // After model.inference(): the MLA's three BF16 heads in one carrier, the heatmap and rot padded
  // to 16 channels per cell. The Node reads them where they are; the carrier may end after the last
  // head's last channel.
  const auto head = ref::centerhead_decode_case().options;
  const auto mla_heads = [](std::uint64_t carrier_bytes) {
    namespace si = pipeline_internal::sima;
    CompiledNodeContract mla;
    auto& runtime = mla.kernel.emplace().runtime_contract;
    int index = 0;
    for (const std::int64_t channels : {3, 16, 4}) {
      const auto name = "head_" + std::to_string(index);
      auto output = si::specbuilders::build_logical_output_static_spec(
          index, index, 0, index, index, {1, 8, 8, channels}, "BF16", "NHWC", name, name, "mla",
          index * 2048, 2048);
      output.stride_bytes = {8 * 8 * 32, 8 * 32, 32, 2};
      runtime.logical_outputs.push_back(std::move(output));
      ++index;
    }
    runtime.physical_outputs.push_back(si::specbuilders::build_physical_buffer_static_spec(
        0, 0, carrier_bytes, si::DeviceKind::Cpu, "mla"));
    return mla;
  };
  const std::uint64_t rot_span = 63 * 32 + 4 * 2; // 64 cells of 32 bytes, the last one unpadded
  const auto decode = compile_upstream(SimaCenterHeadDecode(head), mla_heads(2 * 2048 + rot_span));
  const auto& bound = decode.kernel->runtime_contract;
  require(bound.physical_inputs.size() == 1 && bound.logical_inputs.size() == 3 &&
              bound.logical_inputs[1].byte_offset == 2048 &&
              bound.logical_inputs[2].byte_offset == 4096 &&
              bound.logical_inputs[2].stride_bytes == std::vector<std::int64_t>{2048, 256, 32, 2},
          "SimaCenterHeadDecode reads the MLA's padded heads in their one carrier");
  require_throws(
      [&] { compile_upstream(SimaCenterHeadDecode(head), mla_heads(2 * 2048 + rot_span - 1)); },
      "the checked request reads 2024", "SimaCenterHeadDecode carrier shorter than the last head");
  // A quantized or tiled MLA output is integers: the diagnostic names the way out.
  const std::array integers{fact({1, 8, 8, 3}, rt::DType::Int8),
                            fact({1, 8, 8, 16}, rt::DType::Int8),
                            fact({1, 8, 8, 4}, rt::DType::Int8)};
  require_throws(
      [&] { compile_upstream(SimaCenterHeadDecode(head), producer_contract(integers)); },
      "must be FP32 or BF16, got INT8; for a model whose MLA output is quantized or tiled, use "
      "model.graph() instead of model.inference()",
      "SimaCenterHeadDecode integer MLA output diagnostic");
}

// --------------------------------------------------------------------------
// ResizeArgMax: SegFormer-sized admission and the views it reads in place
// --------------------------------------------------------------------------
// One producer tensor whose logical view may be strided over a larger carrier.
CompiledNodeContract strided_producer(const kr::TensorFact& fact) {
  auto result = producer_contract(std::span(&fact, 1));
  if (!fact.stride_bytes.empty()) {
    const auto extent = static_cast<std::uint64_t>(fact.shape.front() * fact.stride_bytes.front());
    result.kernel->runtime_contract.logical_outputs.front().size_bytes = extent;
    result.kernel->runtime_contract.physical_outputs.front().size_bytes = extent;
  }
  return result;
}

// The reference pool's depth, context and `plan`, as CPU tensors.
Sample pool_sample(const std::vector<std::uint8_t>& plan) {
  const auto fixture = ref::bev_pool_case();
  const auto depth = Tensor::from_vector(ref::to_channels_last(fixture.depth, 2, 2, 2, 3),
                                         {2, 2, 3, 2}, TensorMemory::CPU);
  const auto context = Tensor::from_vector(ref::to_channels_last(fixture.context, 2, 16, 2, 3),
                                           {2, 2, 3, 16}, TensorMemory::CPU);
  return sample_from_tensors(
      {depth, context,
       Tensor::from_vector(plan, {static_cast<std::int64_t>(plan.size())}, TensorMemory::CPU)});
}

// Plan formats from a prebuilt plan in the build's inputs (core#1528, from #1568): an Auto pool
// takes the header's format and V2 without one; an explicit conflict is misconfig.kernel_request.
void plan_format_contracts() {
  namespace si = pipeline_internal::sima;
  sima_test::initialize_cold_contract_gstreamer();
  const auto fixture = ref::bev_pool_case();
  const auto v1 = SimaBEVPoolPlanFormat::V1, v2 = SimaBEVPoolPlanFormat::V2;
  require(fixture.plan.size() > 8 && fixture.plan[4] == 1, "the reference plan is format 1");
  const auto with_version = [&](std::uint32_t version) {
    auto plan = fixture.plan;
    ref::detail::put_u32(plan, 4, version);
    return plan;
  };
  const auto sample = [](const std::vector<std::uint8_t>& plan) { return pool_sample(plan); };
  auto pool = fixture.options;
  require(pool.plan_format == SimaBEVPoolPlanFormat::Auto, "the fixture leaves plan_format Auto");
  const auto prepared = [&](const std::vector<std::uint8_t>& plan) {
    const auto ingress = sample(plan);
    return si::prepared_bev_pool_plan_format(pool, &ingress);
  };
  require(prepared(fixture.plan) == v1 && prepared(with_version(2)) == v2 &&
              prepared(std::vector<std::uint8_t>(228, 0)) == v2 &&
              prepared(with_version(3)) == v2 &&
              si::prepared_bev_pool_plan_format(pool, nullptr) == v2,
          "Auto takes the plan header's format, else V2");
  pool.plan_format = v1;
  require(prepared(std::vector<std::uint8_t>(228, 0)) == v1 && prepared(with_version(3)) == v1,
          "a plan without a recognised header is left to the kernel");
  {
    // Only a UInt8 plan is read as a header; the same bytes in another dtype are not mapped.
    auto tensors = tensors_from_sample(sample(fixture.plan));
    tensors[2].dtype = TensorDType::Int8;
    require(si::ingress_bev_pool_plan_format(sample(fixture.plan)) == v1 &&
                !si::ingress_bev_pool_plan_format(sample_from_tensors(tensors)),
            "the plan format probe reads a UInt8 plan only");
  }
  const auto compiles = [&](SimaBEVPoolPlanFormat declared, const std::vector<std::uint8_t>& plan,
                            std::string* error) {
    pool.plan_format = declared;
    ContractCompileInput input;
    input.node_index = 3;
    input.ingress.ingress_sample = sample(plan);
    CompiledNodeContract out;
    return SimaBEVPool(pool).compile_node_contract(input, &out, error);
  };
  for (const auto declared : {v1, v2}) {
    std::string error;
    require(compiles(declared, with_version(3), &error),
            "a version-3 plan still compiles; the kernel owns versions: " + error);
  }
  {
    std::string error;
    require(compiles(v2, std::vector<std::uint8_t>(228, 0), &error),
            "an all-zero plan with plan_format V2 still compiles: " + error);
    // Below V1's 228-byte worst case: the format conflict is reported, not the size.
    auto small = std::vector<std::uint8_t>(100, 0);
    ref::detail::put_u32(small, 0, 0x4C505642U);
    ref::detail::put_u32(small, 4, 2);
    require(!compiles(v1, small, &error), "a small V2 plan was accepted by plan_format V1");
    require_contains(error, "received V2", "a small V2 plan names its format");
    require(error.find("smaller than a worst-case plan") == std::string::npos,
            "a small V2 plan reports the format, not the size: " + error);
  }
  for (const auto& [declared, plan, want, have] :
       {std::tuple{v2, fixture.plan, "V2", "V1"}, std::tuple{v1, with_version(2), "V1", "V2"}}) {
    pool.plan_format = declared;
    ContractCompileInput input;
    input.node_index = 3;
    input.ingress.ingress_sample = sample(plan);
    CompiledNodeContract out;
    std::string error;
    require(!SimaBEVPool(pool).compile_node_contract(input, &out, &error),
            std::string("plan_format ") + want + " accepted a format " + have + " plan");
    for (const auto& needle : {std::string("inputs[2]"), std::string("expected ") + want,
                               std::string("received ") + have})
      require_contains(error, needle, "the conflict names the plan input and both formats");
    require(out.failure_error_code == error_codes::kKernelRequest,
            "a format conflict is misconfig.kernel_request, got '" + out.failure_error_code + "'");
  }
  // The contract compiler hands that code to Graph::build instead of misconfig.pipeline_shape.
  {
    pool.plan_format = v2;
    ContractCompileInput input;
    input.ingress.ingress_sample = sample(fixture.plan);
    pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
    (void)compile_node_contracts({nodes::SimaBEVPool(pool)}, input, &diagnostics);
    require(!diagnostics.errors.empty() && diagnostics.error_code == error_codes::kKernelRequest,
            "compile_node_contracts carries misconfig.kernel_request, got '" +
                diagnostics.error_code + "'");
  }
  // SimaBEVPoolPlan's default V2 needs the consumer's context channel count.
  {
    auto plan_case = ref::bev_pool_plan_case();
    plan_case.options.format = v2;
    plan_case.options.context_channels = 0;
    std::vector<float> c2l, k, aug;
    for (std::size_t i = 0; i < 2; ++i) {
      const auto& cal = plan_case.calibration;
      c2l.insert(c2l.end(), cal.camera2lidar[i].begin(), cal.camera2lidar[i].end());
      k.insert(k.end(), cal.intrinsics[i].begin(), cal.intrinsics[i].end());
      aug.insert(aug.end(), cal.img_aug[i].begin(), cal.img_aug[i].end());
    }
    const std::vector<float> lidar(plan_case.calibration.lidar_aug.begin(),
                                   plan_case.calibration.lidar_aug.end());
    ContractCompileInput input;
    input.ingress.ingress_sample =
        sample_from_tensors({Tensor::from_vector(c2l, {2, 4, 4}, TensorMemory::CPU),
                             Tensor::from_vector(k, {2, 4, 4}, TensorMemory::CPU),
                             Tensor::from_vector(aug, {2, 4, 4}, TensorMemory::CPU),
                             Tensor::from_vector(lidar, {4, 4}, TensorMemory::CPU)});
    CompiledNodeContract out;
    std::string error;
    require(!SimaBEVPoolPlan(plan_case.options).compile_node_contract(input, &out, &error) &&
                out.failure_error_code == error_codes::kKernelRequest,
            "a V2 plan without context_channels is misconfig.kernel_request");
    require_contains(error, "needs context_channels", "the refusal names the missing option");
  }
}

// graphs::Combine joins producers into the pool through Output/Input endpoint vertices.
void connected_plan_formats() {
  namespace si = pipeline_internal::sima;
  using Edges = std::vector<std::pair<std::size_t, std::size_t>>;
  const auto plan_node = [](SimaBEVPoolPlanFormat format) {
    auto options = ref::bev_pool_plan_case().options;
    options.format = format;
    options.context_channels = 16;
    return nodes::SimaBEVPoolPlan(options);
  };
  struct Composed {
    std::vector<std::shared_ptr<Node>> vertices, linear;
    Edges edges;
  };
  // plan producers → Output("plan") → Input("plan") ─┐
  // Input("camera") → Output("pool_in") ──────────────┴→ Input("pool_in") → SimaBEVPool
  const auto composed = [&](SimaBEVPoolPlanFormat declared,
                            std::vector<std::shared_ptr<Node>> producers) {
    auto options = ref::bev_pool_case().options;
    options.plan_format = declared;
    Composed c;
    c.vertices = {nodes::Output("plan"),    nodes::Input("plan"),    nodes::Input("camera"),
                  nodes::Output("pool_in"), nodes::Input("pool_in"), nodes::SimaBEVPool(options)};
    c.edges = {{0, 1}, {1, 4}, {2, 3}, {3, 4}, {4, 5}};
    for (auto& producer : producers) {
      c.edges.emplace_back(c.vertices.size(), 0);
      c.vertices.push_back(std::move(producer));
    }
    c.linear = c.vertices;
    return c;
  };
  const auto pool_format = [](const Composed& c) {
    return std::dynamic_pointer_cast<SimaBEVPool>(c.vertices[5])->options().plan_format;
  };
  const auto v1 = SimaBEVPoolPlanFormat::V1, v2 = SimaBEVPoolPlanFormat::V2,
             automatic = SimaBEVPoolPlanFormat::Auto;
  const auto resolve = [](Composed& c, bool seedless_build = false) {
    si::resolve_connected_bev_pool_plan_formats(c.vertices, c.linear, c.edges, seedless_build);
  };
  const auto refused = [&](Composed c, const std::vector<std::string>& needles,
                           const std::string& what) {
    try {
      resolve(c);
    } catch (const NeatError& error) {
      require(error.report().error_code == error_codes::kKernelRequest,
              what + ": expected misconfig.kernel_request, got '" + error.report().error_code +
                  "'");
      for (const auto& needle : needles)
        require_contains(error.what(), needle, what);
      return;
    }
    throw std::runtime_error(what + ": Graph::build accepted it");
  };

  {
    auto c = composed(automatic, {plan_node(v1)});
    const auto original = c.vertices[5];
    resolve(c);
    require(pool_format(c) == v1, "an Auto pool takes the connected producer's V1");
    require(c.vertices[5] != original && c.linear[5] == c.vertices[5],
            "the compile view holds the resolved copy, and linear_nodes follow it");
    require(std::dynamic_pointer_cast<SimaBEVPool>(original)->options().plan_format == automatic,
            "the caller's Node keeps Auto");
  }
  {
    auto c = composed(v1, {plan_node(v1)});
    const auto original = c.vertices[5];
    resolve(c);
    require(c.vertices[5] == original, "an explicit format that matches leaves the pool alone");
  }
  {
    auto c = composed(automatic, {plan_node(v1), plan_node(v1)});
    resolve(c);
    require(pool_format(c) == v1, "producers that agree resolve the pool");
  }
  {
    // A plan that reaches the pool through any other Node is not a known plan format.
    auto c = composed(automatic, {});
    auto options = ref::voxelize_case().options;
    c.edges.emplace_back(c.vertices.size(), c.vertices.size() + 1);
    c.vertices.push_back(plan_node(v1));
    c.edges.emplace_back(c.vertices.size(), 0);
    c.vertices.push_back(nodes::SimaVoxelize(options));
    c.linear = c.vertices;
    const auto original = c.vertices[5];
    resolve(c);
    require(c.vertices[5] == original, "a plan behind a non-endpoint Node is ignored");
  }
  // Graph::build(RunOptions): the first push must not choose the format, so Auto is V2 at once.
  {
    auto c = composed(automatic, {});
    const auto original = c.vertices[5];
    resolve(c);
    require(c.vertices[5] == original, "a seeded build leaves the plan header to decide");
    resolve(c, true);
    require(pool_format(c) == v2 && c.linear[5] == c.vertices[5],
            "a seedless build without a producer prepares an Auto pool for V2");
    require(std::dynamic_pointer_cast<SimaBEVPool>(original)->options().plan_format == automatic,
            "the caller's Node keeps Auto after a seedless build");
  }
  {
    auto c = composed(automatic, {plan_node(v1)});
    resolve(c, true);
    require(pool_format(c) == v1, "a seedless build still takes the connected producer's V1");
  }
  {
    // A Queue forwards the plan unchanged, so a producer behind one still decides the format.
    auto c = composed(automatic, {nodes::Queue()});
    c.edges.emplace_back(c.vertices.size(), c.vertices.size() - 1);
    c.vertices.push_back(plan_node(v1));
    c.linear = c.vertices;
    resolve(c, true);
    require(pool_format(c) == v1, "a seedless build takes a V1 producer behind a Queue");
  }
  {
    auto c = composed(v1, {});
    const auto original = c.vertices[5];
    resolve(c, true);
    require(c.vertices[5] == original, "a seedless build keeps an explicit V1");
  }
  // Graph::build(RunOptions) compiles with seedless_build; its segment runs the V2 copy.
  {
    Graph graph;
    graph.add(nodes::Input("in"));
    graph.add(nodes::SimaBEVPool(ref::bev_pool_case().options));
    graph.add(nodes::Output("bev"));
    const auto segment_format = [&](bool seedless_build) {
      const auto plan =
          runtime::compile_public_graph(graph, RunOptions{}, std::nullopt, seedless_build);
      for (const auto& segment : plan.pipeline_segments)
        for (const auto& node : segment.nodes)
          if (const auto pool = std::dynamic_pointer_cast<SimaBEVPool>(node))
            return pool->options().plan_format;
      throw std::runtime_error("the compiled plan has no SimaBEVPool segment");
    };
    require(segment_format(false) == automatic && segment_format(true) == v2,
            "only a seedless compile prepares the segment's Auto pool for V2");
  }
  refused(composed(v2, {plan_node(v1)}),
          {"SimaBEVPool (graph vertex 5)", "plan_format is V2",
           "the connected SimaBEVPoolPlan has format V1"},
          "an explicit V2 pool joined to a V1 producer");
  refused(composed(automatic, {plan_node(v1), plan_node(v2)}), {"formats V1 and V2"},
          "producers of different formats");
}

// Graph::build(inputs) on a connected graph: a pool behind a fan-out of the Input is prepared at
// its first push, so the compile checks its format against the build's plan (core#1528).
void build_input_plan_formats() {
  namespace si = pipeline_internal::sima;
  using Edges = std::vector<std::pair<std::size_t, std::size_t>>;
  const auto v1 = SimaBEVPoolPlanFormat::V1, v2 = SimaBEVPoolPlanFormat::V2,
             automatic = SimaBEVPoolPlanFormat::Auto;
  const auto v1_plan = ref::bev_pool_case().plan;
  require(v1_plan.size() > 8 && v1_plan[4] == 1, "the reference plan is format 1");
  auto v2_plan = v1_plan;
  ref::detail::put_u32(v2_plan, 4, 2);
  const auto v1_input = pool_sample(v1_plan), v2_input = pool_sample(v2_plan);
  const auto pool_options = [](SimaBEVPoolPlanFormat declared) {
    auto options = ref::bev_pool_case().options;
    options.plan_format = declared;
    return options;
  };
  struct View {
    std::vector<std::shared_ptr<Node>> vertices, linear;
    Edges edges;
  };
  // Input("in") ─┬→ SimaBEVPool → Output("bev")
  //              └→ Output("tap")
  const auto tapped = [&](SimaBEVPoolPlanFormat declared) {
    View view;
    view.vertices = {nodes::Input("in"), nodes::SimaBEVPool(pool_options(declared)),
                     nodes::Output("bev"), nodes::Output("tap")};
    view.edges = {{0, 1}, {1, 2}, {0, 3}};
    view.linear = view.vertices;
    return view;
  };
  const auto format = [](const View& view, std::size_t pool = 1) {
    return std::dynamic_pointer_cast<SimaBEVPool>(view.vertices[pool])->options().plan_format;
  };
  const auto resolve = [](View& view, const Sample* build_input) {
    si::resolve_connected_bev_pool_plan_formats(view.vertices, view.linear, view.edges, false,
                                                build_input);
  };
  // Graph compile runs these passes only for a graph with a pool or a plan Node.
  auto plan_options = ref::bev_pool_plan_case().options;
  plan_options.context_channels = 16;
  require(si::has_bev_pool_nodes(tapped(automatic).vertices) &&
              si::has_bev_pool_nodes({nodes::Input("in"), nodes::SimaBEVPoolPlan(plan_options),
                                      nodes::Output("plan")}) &&
              !si::has_bev_pool_nodes({nodes::Input("in"), nodes::Queue(), nodes::Output("out")}),
          "has_bev_pool_nodes finds SimaBEVPool and SimaBEVPoolPlan only");
  {
    auto view = tapped(automatic);
    const auto original = view.vertices[1];
    resolve(view, &v1_input);
    require(format(view) == v1 && view.linear[1] == view.vertices[1],
            "an Auto pool behind a fan-out takes the build plan's V1");
    require(std::dynamic_pointer_cast<SimaBEVPool>(original)->options().plan_format == automatic,
            "the caller's Node keeps Auto");
    view = tapped(automatic);
    resolve(view, &v2_input);
    require(format(view) == v2, "an Auto pool behind a fan-out takes the build plan's V2");
    view = tapped(automatic);
    resolve(view, nullptr);
    require(format(view) == automatic, "without build inputs the first push still decides");
  }
  {
    auto view = tapped(v1);
    const auto original = view.vertices[1];
    resolve(view, &v1_input);
    require(view.vertices[1] == original, "an explicit format that matches leaves the pool alone");
  }
  for (const auto& [declared, input, want, have] :
       {std::tuple{v2, &v1_input, "V2", "V1"}, std::tuple{v1, &v2_input, "V1", "V2"}}) {
    auto view = tapped(declared);
    require_neat_error([&] { resolve(view, input); }, error_codes::kKernelRequest,
                       "SimaBEVPool (graph vertex 1): the plan in inputs[2]");
    try {
      resolve(view, input);
    } catch (const NeatError& error) {
      for (const auto& needle : {std::string("expected ") + want, std::string("received ") + have})
        require_contains(error.what(), needle, "the fan-out refusal names both formats");
    }
  }
  {
    // A Queue forwards the payload, before the pool or before the fan-out.
    // Input("in") ─┬→ Queue → SimaBEVPool → Output("bev")
    //              └→ Output("tap")
    View queued;
    queued.vertices = {nodes::Input("in"), nodes::Queue(),
                       nodes::SimaBEVPool(pool_options(automatic)), nodes::Output("bev"),
                       nodes::Output("tap")};
    queued.edges = {{0, 1}, {1, 2}, {2, 3}, {0, 4}};
    queued.linear = queued.vertices;
    resolve(queued, &v1_input);
    require(format(queued, 2) == v1, "an Auto pool behind a Queue takes the build plan's V1");
    // Input("in") → Queue ─┬→ SimaBEVPool → Output("bev")
    //                      └→ Output("tap")
    View shared = queued;
    shared.vertices[2] = nodes::SimaBEVPool(pool_options(v2));
    shared.linear = shared.vertices;
    shared.edges = {{0, 1}, {1, 2}, {2, 3}, {1, 4}};
    require_neat_error([&] { resolve(shared, &v1_input); }, error_codes::kKernelRequest,
                       "expected V2, the format the pool was built for, received V1");
  }
  {
    // The pool reads another Node's output, or the graph has two Inputs: the push decides.
    View behind;
    behind.vertices = {nodes::Input("in"), nodes::SimaVoxelize(ref::voxelize_case().options),
                       nodes::SimaBEVPool(pool_options(v2))};
    behind.edges = {{0, 1}, {1, 2}};
    behind.linear = behind.vertices;
    resolve(behind, &v1_input);
    require(format(behind, 2) == v2, "a pool behind a non-endpoint Node keeps its format");
    View two;
    two.vertices = {nodes::Input("a"), nodes::Input("b"), nodes::Output("x"),
                    nodes::SimaBEVPool(pool_options(v2))};
    two.edges = {{0, 3}, {1, 2}};
    two.linear = two.vertices;
    resolve(two, &v1_input);
    require(format(two, 3) == v2, "a graph with two Inputs leaves the push to decide");
  }
  // Through compile_public_graph, as Graph::build(inputs) calls it for a connected graph.
  const auto connected = [&](SimaBEVPoolPlanFormat declared) {
    Graph graph;
    const auto in = nodes::Input("in");
    const auto pool = nodes::SimaBEVPool(pool_options(declared));
    graph.connect(in, pool);
    graph.connect(pool, nodes::Output("bev"));
    graph.connect(in, nodes::Output("tap"));
    return graph;
  };
  {
    const auto graph = connected(automatic);
    const auto plan =
        runtime::compile_public_graph(graph, RunOptions{}, std::nullopt, false, &v1_input);
    bool found = false;
    for (const auto& segment : plan.pipeline_segments)
      for (const auto& node : segment.nodes)
        if (const auto pool = std::dynamic_pointer_cast<SimaBEVPool>(node)) {
          require(pool->options().plan_format == v1, "the fan-out pool segment is prepared for V1");
          found = true;
        }
    require(found, "the compiled plan has no SimaBEVPool segment");
  }
  {
    const auto graph = connected(v2);
    require_neat_error(
        [&] {
          (void)runtime::compile_public_graph(graph, RunOptions{}, std::nullopt, false, &v1_input);
        },
        error_codes::kKernelRequest, "expected V2, the format the pool was built for, received V1");
  }
}

// SimaBEVPoolPlan's V2 needs context_channels whatever the tensors, so the compile refuses it
// before any segment is prepared, also for Graph::build(RunOptions) (core#1528).
void plan_request_options_at_compile() {
  const auto plan_options = [](SimaBEVPoolPlanFormat format) {
    auto options = ref::bev_pool_plan_case().options;
    options.format = format;
    options.context_channels = 0;
    return options;
  };
  require_neat_error(
      [&] {
        pipeline_internal::sima::require_bev_pool_plan_request_options(
            {nodes::SimaBEVPoolPlan(plan_options(SimaBEVPoolPlanFormat::V2))});
      },
      error_codes::kKernelRequest,
      "SimaBEVPoolPlan (graph vertex 0): format V2 (the default) needs context_channels");
  for (const bool connect : {false, true}) {
    const auto graph = [&](SimaBEVPoolPlanFormat format) {
      Graph result;
      const auto in = nodes::Input("in");
      const auto plan = nodes::SimaBEVPoolPlan(plan_options(format));
      if (connect) {
        result.connect(in, plan);
        result.connect(plan, nodes::Output("plan"));
      } else {
        result.add(in);
        result.add(plan);
        result.add(nodes::Output("plan"));
      }
      return result;
    };
    const auto what = std::string(connect ? "connected" : "linear");
    for (const bool seedless_build : {true, false}) {
      const auto v2 = graph(SimaBEVPoolPlanFormat::V2);
      require_neat_error(
          [&] {
            (void)runtime::compile_public_graph(v2, RunOptions{}, std::nullopt, seedless_build);
          },
          error_codes::kKernelRequest, "needs context_channels");
      try {
        (void)runtime::compile_public_graph(v2, RunOptions{}, std::nullopt, seedless_build);
      } catch (const NeatError& error) {
        require_contains(error.what(), "choose format V1", what + " refusal names V1");
        require_contains(error.what(),
                         "SimaBEVPoolPlan (graph vertex 1): ", what + " refusal names the Node");
      }
      const auto v1 = graph(SimaBEVPoolPlanFormat::V1);
      (void)runtime::compile_public_graph(v1, RunOptions{}, std::nullopt, seedless_build);
    }
  }
}

void resize_argmax_contracts() {
  using Facts = std::vector<kr::TensorFact>;
  // SegFormer-B0 MLA outputs: 150 of 160 stored INT8 channels; BF16 keeps 152.
  auto int8 = fact({1, 128, 128, 150}, rt::DType::Int8, {2621440, 20480, 160, 1});
  int8.quant = kr::Quantization{0.0625, -3};
  const auto bf16 = fact({1, 128, 128, 150}, rt::DType::BFloat16, {4980736, 38912, 304, 2});
  struct Admission {
    kr::TensorFact scores;
    ResizeArgMaxOptions options;
    std::string label;
  };
  const std::vector<Admission> cases{
      {int8, {.output_width = 512, .output_height = 512}, "SegFormer INT8 -> 512x512"},
      {int8, {.output_width = 1920, .output_height = 1080}, "SegFormer INT8 -> 1080p"},
      {int8,
       {.output_width = 512, .output_height = 512, .align_corners = true},
       "SegFormer INT8 align_corners"},
      {bf16, {.output_width = 1280, .output_height = 720}, "SegFormer BF16 -> 720p"},
      {fact({1, 128, 256, 19}, rt::DType::Int8),
       {.output_width = 2048, .output_height = 1024},
       "Cityscapes INT8"},
      {fact({128, 128, 300}, rt::DType::Float32),
       {.output_width = 512, .output_height = 512},
       "FP32 300 classes"},
  };
  for (const auto& c : cases) {
    const auto plan = kr::resize_argmax_request(c.options, Facts{c.scores});
    admit(plan, "resize_argmax " + c.label);
    // The Kernels operation is EV74-only; A65 must fail rather than fall back.
    const auto a65 = rt::check_kernel(
        {plan.operation, rt::Target::A65, plan.inputs, plan.outputs, plan.parameters});
    require(std::holds_alternative<rt::Error>(a65),
            "resize_argmax " + c.label + " has no A65 implementation and must not fall back");
  }

  // Graph ingress: a dense channels-last tensor.
  auto compiled = compile(ResizeArgMax({.output_width = 64, .output_height = 32}),
                          {Tensor::from_vector(std::vector<std::int8_t>(8 * 16 * 19),
                                               {1, 8, 16, 19}, TensorMemory::CPU)});
  const auto& map = compiled.kernel->runtime_contract.logical_outputs.front();
  require(map.shape == std::vector<std::int64_t>{1, 32, 64} && map.dtype == "UINT8" &&
              compiled.kernel->recipe->target == rt::Target::EV74,
          "ResizeArgMax publishes a UINT8 [N,H,W] class map from the EV74");

  // A producer's padded view is read in place, not repacked.
  compiled = compile_upstream(ResizeArgMax({.output_width = 512, .output_height = 512}),
                              strided_producer(int8));
  auto inspected = rt::inspect_kernel(compiled.kernel->recipe->members.front().executable);
  require(std::holds_alternative<rt::KernelInspection>(inspected), "ResizeArgMax inspection");
  const auto* strided =
      std::get_if<rt::Strided>(&std::get<rt::KernelInspection>(inspected).inputs().front().layout);
  require(strided && strided->strides_bytes[0] == 2621440 && strided->strides_bytes[1] == 20480 &&
              strided->strides_bytes[2] == 160 && strided->strides_bytes[3] == 1,
          "ResizeArgMax must read the producer's 160-byte pixel pitch in place");
  require(compiled.kernel->runtime_contract.logical_outputs.front().shape ==
              std::vector<std::int64_t>{1, 512, 512},
          "ResizeArgMax producer class map");
  compiled = compile_upstream(ResizeArgMax({.output_width = 1280, .output_height = 720}),
                              strided_producer(bf16));
  require(compiled.kernel->runtime_contract.logical_outputs.front().shape ==
              std::vector<std::int64_t>{1, 720, 1280},
          "ResizeArgMax reads the BF16 152-scalar pitch");

  // Raw integer scores rank like dequantized ones only under one positive scale.
  auto per_axis = int8;
  per_axis.quant = kr::Quantization{1.0, 0, 3, std::vector<double>(150, 0.0625),
                                    std::vector<std::int64_t>(150, 0)};
  require_throws(
      [&] {
        compile_upstream(ResizeArgMax({.output_width = 512, .output_height = 512}),
                         strided_producer(per_axis));
      },
      "per-axis", "ResizeArgMax rejects per-class INT8 quantization from a producer");
  auto scores =
      Tensor::from_vector(std::vector<std::int8_t>(4 * 4 * 3), {1, 4, 4, 3}, TensorMemory::CPU);
  scores.semantic.quant.emplace();
  scores.semantic.quant->axis = 3;
  scores.semantic.quant->scales = {0.5f, 0.25f, 0.125f};
  scores.semantic.quant->zero_points = {0, 0, 0};
  ContractCompileInput input;
  input.ingress.ingress_sample = sample_from_tensors({scores});
  CompiledNodeContract rejected;
  std::string error;
  require(!ResizeArgMax({.output_width = 8, .output_height = 8})
               .compile_node_contract(input, &rejected, &error),
          "ResizeArgMax accepted per-class INT8 ingress");
  require_contains(error, "per-axis", "ResizeArgMax ingress quantization diagnostic");
  Tensor tiled = bf16_tensor(std::vector<std::uint16_t>(16, 0x3F80), {1, 1, 1, 16});
  tiled.semantic.tess = TessSpec{{1, 1, 1, 16}, "MLA_TILED_BF16_COMPACT", {0, 1, 2, 3}, 32};
  input.ingress.ingress_sample = sample_from_tensors({tiled});
  require(!ResizeArgMax({.output_width = 8, .output_height = 8})
               .compile_node_contract(input, &rejected, &error),
          "ResizeArgMax treated MLA-tiled ingress as dense");
  require_contains(error, "detessellate", "ResizeArgMax tiled ingress diagnostic");
}
} // namespace

int main() {
  try {
    fragments_and_definitions();
    scheduler_admission();
    ingress_contracts();
    semantic_contracts();
    plan_format_contracts();
    connected_plan_formats();
    build_input_plan_formats();
    plan_request_options_at_compile();
    resize_argmax_contracts();
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] unit_bevfusion_kernel_nodes_test: " << error.what() << "\n";
    return 1;
  }
  std::cout << "[OK] unit_bevfusion_kernel_nodes_test\n";
  return 0;
}
