// SimaVoxelize, SimaPillarScatter, SimaBEVPoolPlan, SimaBEVPool, ResizeArgMax, RankFilter,
// ColumnStrips, ColumnUnstrips, FixedRemap and Lut Nodes: deterministic fragments, option
// validation, cold Scheduler admission of the production requests on A65 and EV74, and the stage
// contract each Node compiles from an ingress Sample or a producer contract. The request builders
// themselves are covered without any runtime by unit_bevfusion_kernel_requests_test.
//
// Admission needs the published Scheduler cohort to expose voxelize,
// pillar_scatter, bev_pool_plan, bev_pool, resize_argmax, rank_filter, column_strips,
// column_unstrips, fixed_remap and lut from its Kernels provider.
#include "nodes/sima/ColumnStrips.h"
#include "nodes/sima/ColumnUnstrips.h"
#include "nodes/sima/FixedRemap.h"
#include "nodes/sima/Lut.h"
#include "nodes/sima/SimaBEVPool.h"
#include "nodes/sima/SimaArgMax.h"
#include "nodes/sima/SimaBEVPoolPlan.h"
#include "nodes/sima/SimaPillarScatter.h"
#include "nodes/sima/RankFilter.h"
#include "nodes/sima/ResizeArgMax.h"
#include "nodes/sima/SimaVoxelize.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/CompiledKernelTensor.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/StaticSpecBuilders.h"
#include "pipeline/internal/TensorUtil.h"
#include <simaai/scheduler/client/kernel.h>
#include <gst/gst.h>

#include "support/bevfusion_kernel_reference.h"
#include "test_utils.h"

#include <array>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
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
      {nodes::ResizeArgMax({.output_width = 512, .output_height = 512}),
       "ResizeArgMax",
       "resize_argmax",
       {"scores"},
       {"class_map"}},
      {nodes::RankFilter({.mode = RankFilterMode::Min, .window = 5}),
       "RankFilter",
       "rank_filter",
       {"image"},
       {"filtered"}},
      {nodes::ColumnStrips({.strips = 32, .halo = 2}),
       "ColumnStrips",
       "column_strips",
       {"image"},
       {"strips"}},
      {nodes::ColumnUnstrips({.output_dtype = TensorDType::Float32}),
       "ColumnUnstrips",
       "column_unstrips",
       {"strips"},
       {"image"}},
      {nodes::FixedRemap({.interpolation = FixedRemapInterpolation::Nearest}),
       "FixedRemap",
       "fixed_remap",
       {"image", "map1", "map2"},
       {"remapped"}},
      {nodes::Lut(), "Lut", "lut", {"image", "table"}, {"mapped"}},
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
  require_throws([] { ResizeArgMax node({.output_width = 0, .output_height = 512}); },
                 "ResizeArgMax: output_width", "ResizeArgMax rejects an empty class map");
  require_throws([] { RankFilter node({.window = 4}); }, "RankFilter: window",
                 "RankFilter rejects an even window");
  require(nodes::RankFilter()->kind() == "RankFilter", "RankFilter has usable defaults");
  require_throws([] { ColumnStrips node({.strips = 0}); }, "ColumnStrips: strips",
                 "ColumnStrips rejects zero strips");
  require_throws([] { ColumnStrips node({.halo = -1}); }, "ColumnStrips: halo",
                 "ColumnStrips rejects a negative halo");
  require_throws([] { ColumnStrips node({.output_dtype = TensorDType::Float32}); },
                 "ColumnStrips: output_dtype", "ColumnStrips rejects FP32 strips");
  require(nodes::ColumnStrips()->kind() == "ColumnStrips", "ColumnStrips has usable defaults");
  require_throws([] { ColumnUnstrips node({.output_dtype = TensorDType::Int8}); },
                 "ColumnUnstrips: output_dtype", "ColumnUnstrips rejects an INT8 image");
  require(nodes::ColumnUnstrips()->kind() == "ColumnUnstrips",
          "ColumnUnstrips has usable defaults");
  require_throws(
      [] { FixedRemap node({.interpolation = static_cast<FixedRemapInterpolation>(5)}); },
      "FixedRemap: interpolation", "FixedRemap rejects an unknown interpolation");
  require_throws([] { FixedRemap node({.border = static_cast<FixedRemapBorder>(5)}); },
                 "FixedRemap: border", "FixedRemap rejects an unknown border");
  require(nodes::FixedRemap()->kind() == "FixedRemap", "FixedRemap has usable defaults");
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
  for (const auto target : {SimaKernelTarget::A65, SimaKernelTarget::EV74}) {
    const std::string t = target == SimaKernelTarget::A65 ? " A65" : " EV74";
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
  plan.target = SimaKernelTarget::EV74;
  const auto ev = kr::bev_pool_plan_request(plan, cf);
  auto checked = rt::check_kernel({ev.operation, ev.target, ev.inputs, ev.outputs, ev.parameters});
  require(std::holds_alternative<rt::Error>(checked),
          "bev_pool_plan has no EV74 implementation and must not fall back");
  // Qualify Core's size calculation against the provider, including both
  // formats and scalar widths, without duplicating the provider's constants.
  plan.target = SimaKernelTarget::A65;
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

  for (const auto target : {SimaKernelTarget::A65, SimaKernelTarget::EV74}) {
    auto b = ref::bev_pool_case(target);
    compiled = compile(SimaBEVPool(b.options),
                       {Tensor::from_vector(to_channels_last(b.depth, 2, 2, 2, 3), {2, 2, 3, 2},
                                            TensorMemory::CPU),
                        Tensor::from_vector(to_channels_last(b.context, 2, 16, 2, 3), {2, 2, 3, 16},
                                            TensorMemory::CPU),
                        Tensor::from_vector(b.plan, {static_cast<std::int64_t>(b.plan.size())},
                                            TensorMemory::CPU)});
    const auto& bev = compiled.kernel->runtime_contract.logical_outputs.front();
    require(bev.shape == std::vector<std::int64_t>{1, 16, 4, 4} &&
                bev.stride_bytes == std::vector<std::int64_t>{256, 1, 64, 16} &&
                compiled.kernel->recipe->target == kr::kernel_target(target),
            "SimaBEVPool stage publishes channels-last bev on the selected target");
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
    auto b = ref::bev_pool_case_bf16(SimaKernelTarget::EV74, output);
    compiled = compile(SimaBEVPool(b.options),
                       {bf16_tensor(to_channels_last(b.depth_bf16, 2, 2, 2, 3), {2, 2, 3, 2}),
                        bf16_tensor(to_channels_last(b.context_bf16, 2, 16, 2, 3), {2, 2, 3, 16}),
                        Tensor::from_vector(b.plan, {static_cast<std::int64_t>(b.plan.size())},
                                            TensorMemory::CPU)});
    const auto& bev = compiled.kernel->runtime_contract.logical_outputs.front();
    const bool wide = output == TensorDType::BFloat16;
    require(bev.dtype == (wide ? "BF16" : "INT8") &&
                bev.stride_bytes == (wide ? std::vector<std::int64_t>{512, 2, 128, 32}
                                          : std::vector<std::int64_t>{256, 1, 64, 16}),
            "SimaBEVPool BF16 stage publishes its bev dtype and strides");
  }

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
    require(compiled.kernel->runtime_contract.logical_outputs.front().layout == "CHW",
            "Pool publishes logical CHW authority");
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

// --------------------------------------------------------------------------
// EV74-only image kernels: admission, provider bounds and ingress diagnostics
// --------------------------------------------------------------------------
// Admitted on the EV74; the A65 must fail rather than fall back.
void admit_ev74_only(const kr::KernelRequestPlan& plan, const std::string& label) {
  admit(plan, label);
  require(std::holds_alternative<rt::Error>(rt::check_kernel(
              {plan.operation, rt::Target::A65, plan.inputs, plan.outputs, plan.parameters})),
          label + " has no A65 implementation and must not fall back");
}

// Requests outside the EV74 implementation are the provider's rejections, not Core's.
bool provider_rejects(const kr::KernelRequestPlan& plan) {
  return std::holds_alternative<rt::Error>(
      rt::check_kernel({plan.operation, plan.target, plan.inputs, plan.outputs, plan.parameters}));
}

// The diagnostic of a Node that must refuse `tensors` at graph ingress.
std::string ingress_error(const NodeContractProvider& node, const TensorList& tensors,
                          const std::string& what) {
  ContractCompileInput input;
  input.ingress.ingress_sample = sample_from_tensors(tensors);
  CompiledNodeContract result;
  std::string error;
  require(!node.compile_node_contract(input, &result, &error), what);
  return error;
}

// RankFilter: every implemented window and its ingress contract.
void rank_filter_contracts() {
  using Facts = std::vector<kr::TensorFact>;
  struct Window {
    RankFilterMode mode;
    int window;
  };
  const std::vector<Window> implemented{
      {RankFilterMode::Min, 3},    {RankFilterMode::Min, 5},    {RankFilterMode::Min, 7},
      {RankFilterMode::Max, 3},    {RankFilterMode::Max, 5},    {RankFilterMode::Max, 7},
      {RankFilterMode::Median, 3}, {RankFilterMode::Median, 5},
  };
  for (const auto& shape :
       {std::vector<std::int64_t>{1080, 1920, 1}, std::vector<std::int64_t>{2, 720, 1280, 1}})
    for (const auto& w : implemented)
      admit_ev74_only(
          kr::rank_filter_request({w.mode, w.window}, Facts{fact(shape, rt::DType::UInt8)}),
          std::string("rank_filter ") + kr::rank_filter_mode_name(w.mode) +
              std::to_string(w.window) + " rank " + std::to_string(shape.size()));
  const auto rejected = [](const RankFilterOptions& options, std::vector<std::int64_t> shape) {
    return provider_rejects(
        kr::rank_filter_request(options, Facts{fact(std::move(shape), rt::DType::UInt8)}));
  };
  require(rejected({RankFilterMode::Median, 7}, {64, 64, 1}), "EV74 has no 7x7 median");
  require(rejected({RankFilterMode::Max, 9}, {64, 64, 1}), "EV74 has no 9x9 dilation");
  require(rejected({RankFilterMode::Min, 3}, {8, 4097, 1}), "EV74 rows are at most 4096 pixels");

  // Graph ingress: a dense [H,W,1] frame becomes a same-shaped UINT8 image on the EV74.
  const auto compiled = compile(
      RankFilter({.mode = RankFilterMode::Median, .window = 5}),
      {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64, 1}, TensorMemory::CPU)});
  const auto& filtered = compiled.kernel->runtime_contract.logical_outputs.front();
  require(filtered.shape == std::vector<std::int64_t>{48, 64, 1} && filtered.dtype == "UINT8" &&
              compiled.kernel->recipe->target == rt::Target::EV74,
          "RankFilter publishes a same-shaped UINT8 image from the EV74");

  require_contains(ingress_error(RankFilter(RankFilterOptions{}),
                                 {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64},
                                                      TensorMemory::CPU)},
                                 "RankFilter accepted an [H,W] frame without a channel axis"),
                   "add a trailing channel axis", "RankFilter [H,W] ingress diagnostic");
  require_contains(ingress_error(RankFilter(RankFilterOptions{}),
                                 {Tensor::from_vector(std::vector<std::int8_t>(48 * 64),
                                                      {48, 64, 1}, TensorMemory::CPU)},
                                 "RankFilter accepted INT8 pixels"),
                   "image must be UINT8", "RankFilter INT8 ingress diagnostic");
}

// ColumnStrips and ColumnUnstrips: every implemented strip count, the EV74 bounds, ingress and
// the way back from the strips' own contract.
void column_strips_contracts() {
  using Facts = std::vector<kr::TensorFact>;
  const auto frame = [](std::vector<std::int64_t> shape) {
    return Facts{fact(std::move(shape), rt::DType::UInt8)};
  };
  const auto strips = [](std::vector<std::int64_t> shape, rt::DType dtype) {
    return Facts{fact(std::move(shape), dtype)};
  };
  for (const int n : {16, 32, 48, 64})
    for (const auto dtype : {TensorDType::Int8, TensorDType::BFloat16}) {
      const auto label =
          " n=" + std::to_string(n) + (dtype == TensorDType::Int8 ? std::string(" INT8") : " BF16");
      admit_ev74_only(kr::column_strips_request({.strips = n, .halo = 8, .output_dtype = dtype},
                                                frame({1080, 1920, 1})),
                      "column_strips 1080p halo 8" + label);
      admit_ev74_only(
          kr::column_strips_request({.strips = n, .output_dtype = dtype}, frame({2, 720, 1920, 1})),
          "column_strips batch of 720p" + label);
      const auto wide = dtype == TensorDType::Int8 ? rt::DType::Int8 : rt::DType::BFloat16;
      for (const auto out : {TensorDType::UInt8, TensorDType::Float32})
        admit_ev74_only(
            kr::column_unstrips_request({.output_dtype = out}, strips({1080, 1920 / n, n}, wide)),
            "column_unstrips 1080p" + label +
                (out == TensorDType::UInt8 ? std::string(" -> UINT8") : " -> FP32"));
    }
  require(provider_rejects(kr::column_strips_request({.strips = 8}, frame({64, 64, 1}))),
          "EV74 has no 8 strips");
  require(provider_rejects(kr::column_strips_request({.halo = 9}, frame({64, 64, 1}))),
          "EV74 halos are at most 8");
  require(provider_rejects(kr::column_strips_request({.halo = 4}, frame({4, 64, 1}))),
          "a halo must be smaller than the frame");
  require(provider_rejects(kr::column_strips_request({}, frame({8, 4112, 1}))),
          "EV74 strip rows are at most 4096 pixels");
  require(provider_rejects(kr::column_strips_request(
              {.quantization = {.multiplier = 0.5f}, .output_dtype = TensorDType::BFloat16},
              frame({64, 64, 1}))),
          "BF16 strips admit only the identity quantization");
  require(provider_rejects(kr::column_unstrips_request({}, strips({64, 8, 8}, rt::DType::Int8))),
          "EV74 has no 8-strip unstrips");
  require(provider_rejects(
              kr::column_unstrips_request({.scale = 0.0f}, strips({64, 4, 16}, rt::DType::Int8))),
          "a zero dequantization scale");
  require(provider_rejects(kr::column_unstrips_request({.scale = 0.5f},
                                                       strips({64, 4, 16}, rt::DType::BFloat16))),
          "BF16 strips admit only the identity dequantization");

  // Graph ingress, then ColumnUnstrips compiled from the strips' own contract.
  const auto compiled = compile(
      ColumnStrips(
          {.strips = 16, .halo = 2, .quantization = {.multiplier = 0.5f, .zero_point = -3}}),
      {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64, 1}, TensorMemory::CPU)});
  const auto& published = compiled.kernel->runtime_contract.logical_outputs.front();
  require(published.shape == std::vector<std::int64_t>{52, 8, 16} && published.dtype == "INT8" &&
              compiled.kernel->recipe->target == rt::Target::EV74,
          "ColumnStrips publishes [H+2r,W/n+2r,n] INT8 strips from the EV74");
  require(published.quant && published.quant->scales == std::vector<double>{2.0} &&
              published.quant->zero_points == std::vector<std::int64_t>{-3},
          "ColumnStrips strips carry scale 1 / multiplier and the zero point");
  const auto back = compile_upstream(ColumnUnstrips({.scale = 2.0f, .zero_point = -3}), compiled);
  const auto& image = back.kernel->runtime_contract.logical_outputs.front();
  require(image.shape == std::vector<std::int64_t>{52, 128, 1} && image.dtype == "UINT8",
          "ColumnUnstrips writes a [H,n*w,1] UINT8 image from a ColumnStrips producer");

  require_contains(
      ingress_error(
          ColumnStrips(ColumnStripsOptions{}),
          {Tensor::from_vector(std::vector<std::uint8_t>(48 * 72), {48, 72, 1}, TensorMemory::CPU)},
          "ColumnStrips accepted a width that is not a multiple of the strips"),
      "must be a multiple of strips", "ColumnStrips width diagnostic");
  require_contains(ingress_error(ColumnUnstrips(ColumnUnstripsOptions{}),
                                 {Tensor::from_vector(std::vector<float>(48 * 64), {48, 4, 16},
                                                      TensorMemory::CPU)},
                                 "ColumnUnstrips accepted FP32 strips"),
                   "strips must be INT8 or BF16", "ColumnUnstrips FP32 ingress diagnostic");
}

// FixedRemap: both samplings and borders, gray and RGB, shared and per-image maps, the EV74
// bounds and the three-tensor ingress.
void fixed_remap_contracts() {
  using Facts = std::vector<kr::TensorFact>;
  const auto request = [](const FixedRemapOptions& options, std::vector<std::int64_t> image,
                          std::vector<std::int64_t> map, std::vector<std::int64_t> map2 = {}) {
    if (map2.empty()) {
      map2 = map;
      map2.back() = 1;
    }
    return kr::fixed_remap_request(options, Facts{fact(std::move(image), rt::DType::UInt8),
                                                  fact(std::move(map), rt::DType::Int16),
                                                  fact(std::move(map2), rt::DType::UInt16)});
  };
  using I = FixedRemapInterpolation;
  using B = FixedRemapBorder;
  for (const auto interpolation : {I::Bilinear, I::Nearest})
    for (const auto border : {B::Constant, B::Replicate}) {
      const FixedRemapOptions o{interpolation, border, {1, 2, 3}};
      const auto label = std::string(interpolation == I::Bilinear ? " bilinear" : " nearest") +
                         (border == B::Constant ? " constant" : " replicate");
      admit_ev74_only(request(o, {1080, 1920, 1}, {1080, 1920, 2}),
                      "fixed_remap 1080p gray" + label);
      admit_ev74_only(request(o, {720, 1280, 3}, {1080, 1920, 2}),
                      "fixed_remap 720p RGB up" + label);
      admit_ev74_only(request(o, {3, 480, 640, 3}, {240, 320, 2}),
                      "fixed_remap shared map" + label);
      admit_ev74_only(request(o, {2, 3, 48, 64, 1}, {2, 3, 30, 40, 2}),
                      "fixed_remap per-image maps" + label);
    }
  require(provider_rejects(request({}, {64, 64, 1}, {8, 16384, 2})),
          "EV74 output rows are at most 16383 pixels");
  require(provider_rejects(request({}, {8, 21846, 3}, {8, 8, 2})),
          "EV74 source rows are at most 65535 bytes");
  require(provider_rejects(request({}, {64, 64, 1}, {8, 8, 2}, {8, 9, 1})),
          "map2 must match map1's extent");
  require(provider_rejects(request({}, {2, 64, 64, 1}, {3, 8, 8, 2})),
          "per-image maps must match the image batch");

  // Graph ingress: the image and both maps of one Sample, in order.
  const auto compiled = compile(
      FixedRemap({.border = B::Replicate}),
      {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64 * 3), {48, 64, 3}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::int16_t>(30 * 40 * 2), {30, 40, 2}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::uint16_t>(30 * 40), {30, 40, 1}, TensorMemory::CPU)});
  const auto& remapped = compiled.kernel->runtime_contract.logical_outputs.front();
  require(remapped.shape == std::vector<std::int64_t>{30, 40, 3} && remapped.dtype == "UINT8" &&
              compiled.kernel->recipe->target == rt::Target::EV74,
          "FixedRemap publishes the image at the maps' extent from the EV74");
  require_contains(
      ingress_error(
          FixedRemap(FixedRemapOptions{}),
          {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64, 1}, TensorMemory::CPU),
           Tensor::from_vector(std::vector<float>(30 * 40 * 2), {30, 40, 2}, TensorMemory::CPU),
           Tensor::from_vector(std::vector<std::uint16_t>(30 * 40), {30, 40, 1},
                               TensorMemory::CPU)},
          "FixedRemap accepted a float map"),
      "map1 must be INT16", "FixedRemap float map diagnostic");
  require_contains(ingress_error(FixedRemap(FixedRemapOptions{}),
                                 {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64),
                                                      {48, 64, 1}, TensorMemory::CPU)},
                                 "FixedRemap accepted an image without maps"),
                   "expects 3 input tensors", "FixedRemap arity diagnostic");
}

// Lut: images of every rank and channel count with a per-frame table, and its ingress.
void lut_contracts() {
  using Facts = std::vector<kr::TensorFact>;
  const auto table = fact({256}, rt::DType::UInt8);
  for (const auto& shape :
       {std::vector<std::int64_t>{1080, 1920, 1}, std::vector<std::int64_t>{720, 1280, 3},
        std::vector<std::int64_t>{4096}, std::vector<std::int64_t>{2, 3, 4, 5, 6, 3}})
    admit_ev74_only(kr::lut_request(Facts{fact(shape, rt::DType::UInt8), table}),
                    "lut rank " + std::to_string(shape.size()));

  const auto compiled = compile(
      Lut(),
      {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64 * 3), {48, 64, 3}, TensorMemory::CPU),
       Tensor::from_vector(std::vector<std::uint8_t>(256), {256}, TensorMemory::CPU)});
  const auto& mapped = compiled.kernel->runtime_contract.logical_outputs.front();
  require(mapped.shape == std::vector<std::int64_t>{48, 64, 3} && mapped.dtype == "UINT8" &&
              compiled.kernel->recipe->target == rt::Target::EV74,
          "Lut publishes the image's shape from the EV74");
  require_contains(
      ingress_error(
          Lut(),
          {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64}, TensorMemory::CPU),
           Tensor::from_vector(std::vector<std::uint8_t>(255), {255}, TensorMemory::CPU)},
          "Lut accepted a 255-entry table"),
      "table must be [256]", "Lut short table diagnostic");
  require_contains(ingress_error(Lut(),
                                 {Tensor::from_vector(std::vector<std::uint8_t>(48 * 64), {48, 64},
                                                      TensorMemory::CPU)},
                                 "Lut accepted an image without a table"),
                   "expects 2 input tensors", "Lut arity diagnostic");
}
} // namespace

int main() {
  try {
    fragments_and_definitions();
    scheduler_admission();
    ingress_contracts();
    semantic_contracts();
    resize_argmax_contracts();
    rank_filter_contracts();
    column_strips_contracts();
    fixed_remap_contracts();
    lut_contracts();
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] unit_bevfusion_kernel_nodes_test: " << error.what() << "\n";
    return 1;
  }
  std::cout << "[OK] unit_bevfusion_kernel_nodes_test\n";
  return 0;
}
