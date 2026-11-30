// The exact named kernels-library requests behind the SimaVoxelize, SimaPillarScatter,
// SimaBEVPoolPlan, SimaBEVPool, ResizeArgMax, RankFilter, ColumnStrips, ColumnUnstrips, FixedRemap
// and Lut Nodes, and the hand-computed known answers of the independent references their
// numerical tests use. Pure: no Scheduler call, GStreamer or device, so it runs on any host that
// has the Scheduler client value-type headers.
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include "support/bevfusion_kernel_reference.h"
#include "support/column_strips_reference.h"
#include "support/fixed_remap_reference.h"
#include "support/rank_filter_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace simaai::neat;
namespace kr = nodes_internal::kernel_requests;
namespace rt = ::simaai::scheduler::client;
namespace ref = ::bevfusion_test::reference;

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void require_contains(const std::string& haystack, const std::string& needle,
                      const std::string& message) {
  if (haystack.find(needle) == std::string::npos)
    throw std::runtime_error(message + " (missing: " + needle + ")");
}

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

const rt::Parameter& parameter(const kr::KernelRequestPlan& plan, const std::string& name) {
  for (const auto& p : plan.parameters)
    if (p.name == name)
      return p;
  throw std::runtime_error(plan.operation + " request lacks parameter " + name);
}

template <class T> T scalar(const kr::KernelRequestPlan& plan, const std::string& name) {
  const auto& value = std::get<rt::ParameterScalar>(parameter(plan, name).value.value).value;
  return std::get<T>(value);
}

std::vector<double> floats(const kr::KernelRequestPlan& plan, const std::string& name) {
  std::vector<double> out;
  for (const auto& v : std::get<rt::ParameterArray>(parameter(plan, name).value.value))
    out.push_back(std::get<double>(v.value));
  return out;
}

// --------------------------------------------------------------------------
// The exact named requests
// --------------------------------------------------------------------------
void voxelize_request() {
  auto opt = ref::voxelize_case().options;
  const std::array facts{fact({17, 4}, rt::DType::Float32), fact({1}, rt::DType::Int32)};
  const auto plan = kr::voxelize_request(opt, facts);
  require(plan.operation == "voxelize" && plan.target == rt::Target::A65, "voxelize identity");
  require(plan.inputs.size() == 2 && plan.inputs[0].shape == std::vector<std::int64_t>{17, 4} &&
              plan.inputs[0].dtype == rt::DType::Float32 &&
              plan.inputs[1].shape == std::vector<std::int64_t>{1} &&
              plan.inputs[1].dtype == rt::DType::Int32,
          "voxelize input specs");
  require(plan.outputs.size() == 3 &&
              plan.outputs[0].shape == std::vector<std::int64_t>{1, 3, 8, 10} &&
              plan.outputs[0].dtype == rt::DType::Int8 &&
              plan.outputs[1].shape == std::vector<std::int64_t>{3, 2} &&
              plan.outputs[2].shape == std::vector<std::int64_t>{1},
          "voxelize output specs");
  for (const auto& spec : plan.outputs)
    require(std::holds_alternative<rt::Contiguous>(spec.layout), "voxelize outputs contiguous");
  require(floats(plan, "voxel_size") == std::vector<double>{1, 1, 4} &&
              floats(plan, "point_cloud_range") == std::vector<double>{0, 0, -2, 4, 4, 2},
          "voxelize grid parameters");
  require(scalar<double>(plan, "quantization_multiplier") == 4.0 &&
              scalar<std::int64_t>(plan, "quantization_zero_point") == -3 &&
              scalar<std::string>(plan, "quantization_rounding") == "nearest_even",
          "voxelize quantization parameters");
  require(plan.published[0].name == "decorated" && plan.published[0].layout == "NHWC" &&
              plan.published[1].name == "coordinates" && plan.published[2].name == "count",
          "voxelize publication names");
  opt.target = SimaKernelTarget::EV74;
  opt.quantization.rounding = SimaQuantRounding::TowardNegative;
  const auto ev = kr::voxelize_request(opt, facts);
  require(ev.target == rt::Target::EV74 &&
              scalar<std::string>(ev, "quantization_rounding") == "toward_negative",
          "voxelize EV74 target and rounding");
  require_throws([&] { kr::voxelize_request(opt, std::span(facts).first(1)); },
                 "SimaVoxelize: expects 2 input tensors", "voxelize arity");
  require_throws(
      [&] {
        const std::array bad{fact({17, 3}, rt::DType::Float32), fact({1}, rt::DType::Int32)};
        kr::voxelize_request(opt, bad);
      },
      "points must be [N,4]", "voxelize point shape");
  require_throws(
      [&] {
        const std::array bad{fact({17, 4}, rt::DType::BFloat16), fact({1}, rt::DType::Int32)};
        kr::voxelize_request(opt, bad);
      },
      "points must be FP32", "voxelize point dtype");
  require_throws(
      [&] {
        const std::array bad{fact({17, 4}, rt::DType::Float32, {32, 4}),
                             fact({1}, rt::DType::Int32)};
        kr::voxelize_request(opt, bad);
      },
      "must be dense", "voxelize rejects padded points");
  require_throws(
      [&] {
        const std::array bad{fact({17, 4}, rt::DType::Float32), fact({2}, rt::DType::Int32)};
        kr::voxelize_request(opt, bad);
      },
      "point_count must hold one INT32 value", "voxelize count shape");
}

void pillar_scatter_request() {
  const auto opt = ref::pillar_scatter_case().options;
  {
    // Only singleton axes may join the rows: [5,1,16] is [M,C], [2,3,16] is not.
    const std::array squeezed{fact({5, 1, 16}, rt::DType::Int8), fact({1, 5, 2}, rt::DType::Int32),
                              fact({1}, rt::DType::Int32)};
    require(kr::pillar_scatter_request(opt, squeezed).inputs[0].shape ==
                std::vector<std::int64_t>{5, 16},
            "pillar_scatter accepts singleton axes after M");
    const std::array split{fact({2, 3, 16}, rt::DType::Int8), fact({6, 2}, rt::DType::Int32),
                           fact({1}, rt::DType::Int32)};
    require_throws([&] { kr::pillar_scatter_request(opt, split); },
                   "features may add only singleton axes to its rows",
                   "pillar_scatter refuses rows split across axes");
  }
  // vfe publishes [1,M,1,C]; the builder squeezes it to [M,C].
  const std::array facts{fact({1, 5, 1, 16}, rt::DType::Int8), fact({5, 2}, rt::DType::Int32),
                         fact({1, 1}, rt::DType::Int32)};
  const auto plan = kr::pillar_scatter_request(opt, facts);
  require(plan.operation == "pillar_scatter", "pillar_scatter identity");
  require(plan.inputs[0].shape == std::vector<std::int64_t>{5, 16} &&
              plan.inputs[1].shape == std::vector<std::int64_t>{5, 2} &&
              plan.inputs[2].shape == std::vector<std::int64_t>{1},
          "pillar_scatter squeezes singleton axes");
  const auto* tile = std::get_if<rt::MlaTiled>(&plan.outputs[0].layout);
  require(tile && plan.outputs[0].shape == std::vector<std::int64_t>{1, 4, 6, 16} &&
              tile->axes == std::array<std::int8_t, 4>{0, 1, 2, 3} &&
              tile->tile_shape == std::array<std::int64_t, 4>{1, 1, 1, 16} &&
              tile->channels == rt::MlaTiled::Channels::Compact,
          "pillar_scatter uses full-channel cell tiles without changing canvas bytes");
  require(plan.published[0].tiled && plan.published[0].layout == "NHWC" &&
              plan.published[0].shape == std::vector<std::int64_t>{1, 4, 6, 16},
          "pillar_scatter publishes the dense NHWC canvas");
  require(scalar<std::int64_t>(plan, "zero_point") == -7 && plan.parameters.size() == 1,
          "pillar_scatter zero point");
  require_throws(
      [&] {
        const std::array bad{fact({5, 16}, rt::DType::Int8), fact({4, 2}, rt::DType::Int32),
                             fact({1}, rt::DType::Int32)};
        kr::pillar_scatter_request(opt, bad);
      },
      "features hold 5 pillars but coordinates hold 4", "pillar_scatter pillar mismatch");
  require_throws(
      [&] {
        const std::array bad{fact({5, 16}, rt::DType::Int8), fact({5, 3}, rt::DType::Int32),
                             fact({1}, rt::DType::Int32)};
        kr::pillar_scatter_request(opt, bad);
      },
      "coordinates must end in an axis of 2", "pillar_scatter coordinate pairs");
  require_throws(
      [&] {
        const std::array bad{fact({5, 16}, rt::DType::UInt8), fact({5, 2}, rt::DType::Int32),
                             fact({1}, rt::DType::Int32)};
        kr::pillar_scatter_request(opt, bad);
      },
      "features must be INT8", "pillar_scatter feature dtype");
}

void bev_pool_plan_request() {
  auto c = ref::bev_pool_plan_case();
  const std::array facts{fact({2, 4, 4}, rt::DType::Float32), fact({2, 4, 4}, rt::DType::Float32),
                         fact({2, 4, 4}, rt::DType::Float32), fact({4, 4}, rt::DType::Float32)};
  auto plan = kr::bev_pool_plan_request(c.options, facts);
  // v1 worst case: 64 + 4 * (16 cells + 1) + 4 * (2 * 2 * 2 * 3 points).
  require(plan.operation == "bev_pool_plan" && plan.outputs.size() == 1 &&
              plan.outputs[0].shape == std::vector<std::int64_t>{64 + 4 * 17 + 4 * 24} &&
              plan.outputs[0].dtype == rt::DType::UInt8,
          "bev_pool_plan v1 capacity");
  require(floats(plan, "xs") == std::vector<double>{0, 2, 4} &&
              floats(plan, "ys") == std::vector<double>{0, 2} &&
              floats(plan, "ds") == std::vector<double>{1, 2} &&
              floats(plan, "bx") == std::vector<double>{0.5, 0.5, 0} &&
              floats(plan, "dx") == std::vector<double>{1, 1, 8},
          "bev_pool_plan frustum and grid");
  const auto& nx = std::get<rt::ParameterArray>(parameter(plan, "nx").value.value);
  require(nx.size() == 3 && std::get<std::int64_t>(nx[0].value) == 4 &&
              std::get<std::int64_t>(nx[2].value) == 1,
          "bev_pool_plan integer cell counts");
  require(scalar<std::int64_t>(plan, "format") == 1 && !scalar<bool>(plan, "cache_plan") &&
              scalar<std::int64_t>(plan, "workers") == 4 &&
              scalar<std::int64_t>(plan, "tile_h") == 8,
          "bev_pool_plan defaults");
  c.options.plan_capacity_bytes = 4096;
  c.options.cache_plan = true;
  plan = kr::bev_pool_plan_request(c.options, facts);
  require(plan.outputs[0].shape == std::vector<std::int64_t>{4096} &&
              scalar<bool>(plan, "cache_plan"),
          "bev_pool_plan explicit capacity and cache");

  // BEVFusion camera-only V2 production geometry:
  // tiles 32*32, records min(1024 * 528 * 1, 2,230,272) = 540,672.
  SimaBEVPoolPlanOptions v2;
  v2.xs.assign(88, 0.0f);
  v2.ys.assign(32, 0.0f);
  v2.ds.assign(118, 1.0f);
  v2.nx = {256, 256, 1};
  v2.format = SimaBEVPoolPlanFormat::V2;
  v2.context_channels = 80;
  const auto points = std::uint64_t(6) * 118 * 32 * 88;
  require(kr::bev_pool_plan_capacity_bytes(v2, 6) ==
              64 + 8 * 16 + 8 * 1024 + 20 * std::uint64_t(540672) + 8 * points,
          "bev_pool_plan v2 worst case");
  v2.format = SimaBEVPoolPlanFormat::V1;
  require(kr::bev_pool_plan_capacity_bytes(v2, 6) == 64 + 4 * (65536 + 1) + 4 * points,
          "bev_pool_plan v1 production worst case");
  require_throws(
      [&] {
        const std::array bad{fact({2, 4, 4}, rt::DType::Float32),
                             fact({3, 4, 4}, rt::DType::Float32),
                             fact({2, 4, 4}, rt::DType::Float32), fact({4, 4}, rt::DType::Float32)};
        kr::bev_pool_plan_request(c.options, bad);
      },
      "camera_intrinsics must be [N,4,4] with the same N", "bev_pool_plan camera mismatch");
}

void bev_pool_request() {
  auto opt = ref::bev_pool_case().options;
  // Dense NHWC camera outputs [N,fH,fW,D] / [N,fH,fW,C].
  const std::array facts{fact({2, 2, 3, 2}, rt::DType::Int8), fact({2, 2, 3, 16}, rt::DType::Int8),
                         fact({228}, rt::DType::UInt8)};
  auto plan = kr::bev_pool_request(opt, facts);
  require(plan.operation == "bev_pool", "bev_pool identity");
  const auto strides = [](const rt::TensorSpec& spec) {
    const auto* s = std::get_if<rt::Strided>(&spec.layout);
    require(s != nullptr, "bev_pool channels-last ports must be Strided");
    return std::vector<std::int64_t>(s->strides_bytes.begin(), s->strides_bytes.begin() + 4);
  };
  require(plan.inputs[0].shape == std::vector<std::int64_t>{2, 2, 2, 3} &&
              strides(plan.inputs[0]) == std::vector<std::int64_t>{12, 1, 6, 2},
          "bev_pool depth is logical [N,D,fH,fW] with channels-last strides");
  require(plan.inputs[1].shape == std::vector<std::int64_t>{2, 16, 2, 3} &&
              strides(plan.inputs[1]) == std::vector<std::int64_t>{96, 1, 48, 16},
          "bev_pool context is logical [N,C,fH,fW] with channels-last strides");
  require(plan.outputs[0].shape == std::vector<std::int64_t>{1, 16, 4, 4} &&
              strides(plan.outputs[0]) == std::vector<std::int64_t>{256, 1, 64, 16} &&
              plan.published[0].stride_bytes == std::vector<std::int64_t>{256, 1, 64, 16},
          "bev_pool bev is channels-last [1,nZ*C,nX,nY]");
  require(scalar<std::int64_t>(plan, "depth_zero_point") == -128 &&
              scalar<std::int64_t>(plan, "context_zero_point") == -5 &&
              scalar<std::int64_t>(plan, "plan_format") == 1 &&
              scalar<double>(plan, "quantization_multiplier") == 0.0625 &&
              scalar<std::int64_t>(plan, "quantization_zero_point") == 3,
          "bev_pool parameters");
  // A producer that already publishes logical [N,D,fH,fW] with channels-last
  // strides is the same request.
  const std::array strided{fact({2, 2, 2, 3}, rt::DType::Int8, {12, 1, 6, 2}),
                           fact({2, 16, 2, 3}, rt::DType::Int8, {96, 1, 48, 16}),
                           fact({228}, rt::DType::UInt8)};
  const auto same = kr::bev_pool_request(opt, strided);
  require(same.inputs == plan.inputs, "bev_pool accepts channels-last strided producers");

  opt.input_storage = opt.output_storage = SimaBEVPoolStorage::Contiguous;
  const std::array nchw{fact({2, 2, 2, 3}, rt::DType::Int8), fact({2, 16, 2, 3}, rt::DType::Int8),
                        fact({228}, rt::DType::UInt8)};
  plan = kr::bev_pool_request(opt, nchw);
  require(std::holds_alternative<rt::Contiguous>(plan.inputs[0].layout) &&
              std::holds_alternative<rt::Contiguous>(plan.outputs[0].layout) &&
              plan.published[0].stride_bytes.empty(),
          "bev_pool contiguous storage");
  opt.cells[2] = 2;
  plan = kr::bev_pool_request(opt, nchw);
  require(plan.outputs[0].shape == std::vector<std::int64_t>{1, 32, 4, 4},
          "bev_pool output channels are nZ * C");
  require_throws(
      [&] {
        const std::array bad{fact({2, 2, 2, 3}, rt::DType::Int8),
                             fact({2, 16, 2, 3}, rt::DType::Int8),
                             fact({2, 114}, rt::DType::UInt8)};
        kr::bev_pool_request(opt, bad);
      },
      "plan must be a rank-1 UINT8", "bev_pool plan rank");
  opt.input_storage = SimaBEVPoolStorage::ChannelsLast;
  require_throws(
      [&] {
        const std::array bad{fact({2, 2, 3, 2}, rt::DType::Int8, {24, 12, 4, 1}),
                             fact({2, 2, 3, 16}, rt::DType::Int8), fact({228}, rt::DType::UInt8)};
        kr::bev_pool_request(opt, bad);
      },
      "neither dense channels-last", "bev_pool rejects padded depth");
}

// Singleton dimensions cannot determine logical axis order from strides.
void bev_pool_logical_axes() {
  const auto options = ref::bev_pool_case().options;
  for (const auto geometry :
       {std::array<std::int64_t, 3>{1, 2, 3}, {16, 1, 3}, {16, 2, 1}, {16, 1, 1}, {1, 1, 1}}) {
    const auto [channels, height, width] = geometry;
    auto logical = fact({2, channels, height, width}, rt::DType::Int8,
                        {height * width * channels, 1, width * channels, channels});
    logical.layout = "CHW";
    auto dense_hwc = fact({2, height, width, channels}, rt::DType::Int8);
    dense_hwc.layout = "HWC";
    const auto bytes = fact({228}, rt::DType::UInt8);
    const std::array chw{logical, logical, bytes};
    const std::array hwc{dense_hwc, dense_hwc, bytes};
    const auto checked_chw = kr::bev_pool_request(options, chw);
    const auto checked_hwc = kr::bev_pool_request(options, hwc);
    require(checked_chw.inputs[0].shape == logical.shape &&
                checked_chw.inputs == checked_hwc.inputs,
            "tagged CHW and HWC must describe the same singleton geometry");
    require(checked_chw.published[0].layout == "CHW",
            "Pool output publishes logical CHW authority independently of storage");
  }
  auto depth = fact({2, 1, 2, 3}, rt::DType::Int8);
  depth.layout = "CHW";
  auto context = fact({2, 16, 2, 3}, rt::DType::Int8, {96, 1, 48, 16});
  context.layout = "CHW";
  std::array inputs{depth, context, fact({228}, rt::DType::UInt8)};
  require(kr::bev_pool_request(options, inputs).inputs[0].shape == depth.shape,
          "CHW singleton channel may omit redundant strides");
  inputs[1].stride_bytes.clear();
  require_throws([&] { kr::bev_pool_request(options, inputs); }, "channels-last strided",
                 "logical CHW cannot hide a conflicting physical layout");
  inputs[1] = context;
  inputs[1].layout = "HWC";
  require_throws([&] { kr::bev_pool_request(options, inputs); }, "must be dense",
                 "logical HWC cannot hide a conflicting physical layout");
  auto contiguous = options;
  contiguous.input_storage = SimaBEVPoolStorage::Contiguous;
  require_throws([&] { kr::bev_pool_request(contiguous, inputs); }, "logical CHW axes",
                 "contiguous BEV storage has explicit CHW logical order");
  inputs[1].layout = "HW";
  require_throws([&] { kr::bev_pool_request(options, inputs); }, "requires CHW or HWC",
                 "Pool refuses incompatible logical axes");
}

// Malformed metadata must be rejected before any signed shape/stride arithmetic,
// including when the caller leaves dense strides implicit. No payload allocation
// or provider is needed to exercise these cold request-construction boundaries.
void checked_extent_boundaries() {
  constexpr auto limit = std::numeric_limits<std::int64_t>::max();
  const std::array largest_byte_shape{limit};
  require(kr::checked_tensor_bytes(largest_byte_shape, rt::DType::UInt8, "test") ==
              static_cast<std::uint64_t>(limit),
          "the largest representable byte extent remains valid");
  const std::array largest_bf16_shape{limit / 2};
  require(kr::checked_tensor_bytes(largest_bf16_shape, rt::DType::BFloat16, "test") ==
              static_cast<std::uint64_t>(limit - 1),
          "the largest representable BF16 byte extent remains valid");
  for (const auto& shape : {std::vector<std::int64_t>{limit / 2 + 1},
                            std::vector<std::int64_t>{631832658, 1824726041, 16}})
    require_throws([&] { kr::checked_tensor_bytes(shape, rt::DType::BFloat16, "test"); },
                   "test: tensor extent overflows", "byte extent multiplication cannot wrap");
  for (const auto bad_dimension : {std::int64_t{0}, std::int64_t{-1}}) {
    const std::array shape{bad_dimension};
    require_throws([&] { kr::checked_tensor_bytes(shape, rt::DType::Int8, "test"); },
                   "nonpositive extent", "nonpositive dimensions are not byte extents");
  }
  require_throws(
      [&] { kr::checked_tensor_bytes(largest_byte_shape, static_cast<rt::DType>(-1), "test"); },
      "unsupported tensor dtype", "an unknown dtype cannot make every extent zero");

  const auto voxelize = ref::voxelize_case().options;
  for (const auto& strides : {std::vector<std::int64_t>{}, std::vector<std::int64_t>{16, 4}}) {
    const std::array at_limit{fact({limit / 16, 4}, rt::DType::Float32, strides),
                              fact({1}, rt::DType::Int32)};
    require(kr::voxelize_request(voxelize, at_limit).inputs[0].shape == at_limit[0].shape,
            "representable point extent is left to provider capacity admission");
    for (const auto rows : {limit / 16 + 1, std::int64_t{1} << 62}) {
      const std::array overflow{fact({rows, 4}, rt::DType::Float32, strides),
                                fact({1}, rt::DType::Int32)};
      require_throws([&] { kr::voxelize_request(voxelize, overflow); },
                     "SimaVoxelize: tensor extent overflows",
                     "implicit and explicit point strides reject overflow before multiplying");
    }
  }

  auto pool = ref::bev_pool_case().options;
  pool.cells = {1, 1, 4};
  const std::array channel_overflow{fact({1, 1, 1, 1}, rt::DType::Int8),
                                    fact({1, 1, 1, std::int64_t{1} << 62}, rt::DType::Int8),
                                    fact({64}, rt::DType::UInt8)};
  require_throws([&] { kr::bev_pool_request(pool, channel_overflow); },
                 "SimaBEVPool: tensor extent overflows", "nZ times context channels is checked");

  pool.cells = {1, 1, 1};
  const std::array wide_input{fact({1, 1, 1, std::int64_t{1} << 62}, rt::DType::BFloat16),
                              fact({1, 1, 1, 16}, rt::DType::BFloat16),
                              fact({64}, rt::DType::UInt8)};
  require_throws([&] { kr::bev_pool_request(pool, wide_input); },
                 "SimaBEVPool: tensor extent overflows",
                 "a representable element count does not authorize overflowing BF16 strides");

  pool.cells = {1, 1, 2};
  pool.output_dtype = TensorDType::BFloat16;
  const std::array wide_output{fact({1, 1, 1, 1}, rt::DType::BFloat16),
                               fact({1, 1, 1, std::int64_t{1} << 61}, rt::DType::BFloat16),
                               fact({64}, rt::DType::UInt8)};
  require_throws([&] { kr::bev_pool_request(pool, wide_output); },
                 "SimaBEVPool: tensor extent overflows", "output byte extent is checked too");

  auto plan = ref::bev_pool_plan_case().options;
  for (const auto format : {SimaBEVPoolPlanFormat::V1, SimaBEVPoolPlanFormat::V2}) {
    plan.format = format;
    require_throws([&] { kr::bev_pool_plan_capacity_bytes(plan, limit); },
                   "tensor or plan extent overflows", "plan point-count multiplication is checked");
  }

  pool = ref::bev_pool_case().options;
  for (const bool input : {false, true}) {
    auto invalid = pool;
    (input ? invalid.input_storage : invalid.output_storage) = static_cast<SimaBEVPoolStorage>(-1);
    require_throws([&] { kr::validate(invalid); }, "must be Contiguous or ChannelsLast",
                   "unknown storage is not silently interpreted as a supported layout");
  }
}

// --------------------------------------------------------------------------
// The references' own known answers, computed by hand
// --------------------------------------------------------------------------
void dtype_tokens() {
  require(kr::dtype_from_token("INT8", "T") == rt::DType::Int8 &&
              kr::dtype_from_token("EVXX_INT8", "T") == rt::DType::Int8 &&
              kr::dtype_from_token("evxx_float32", "T") == rt::DType::Float32 &&
              kr::dtype_from_token("BF16", "T") == rt::DType::BFloat16 &&
              kr::dtype_from_token("INT32", "T") == rt::DType::Int32 &&
              kr::dtype_from_token("UINT8", "T") == rt::DType::UInt8,
          "dtype tokens, including EV-qualified model tokens");
  require_throws([] { kr::dtype_from_token("FP64", "SimaBEVPool"); },
                 "SimaBEVPool: unsupported input dtype", "unsupported dtype token");
  for (const auto dtype : {rt::DType::Float32, rt::DType::BFloat16, rt::DType::Int8,
                           rt::DType::UInt8, rt::DType::Int16, rt::DType::Int32, rt::DType::UInt16})
    require(kr::dtype_from_token(kr::dtype_token(dtype), "T") == dtype, "dtype token round trip");
}

bool has_parameter(const kr::KernelRequestPlan& plan, const std::string& name) {
  for (const auto& p : plan.parameters)
    if (p.name == name)
      return true;
  return false;
}

std::vector<std::int64_t> strides(const rt::TensorSpec& spec) {
  const auto* s = std::get_if<rt::Strided>(&spec.layout);
  require(s != nullptr, "expected a Strided port");
  return {s->strides_bytes.begin(), s->strides_bytes.begin() + 4};
}

void bf16_requests() {
  // Voxelize: BF16 decorated; the identity quantization is forwarded unchanged.
  auto vox = ref::voxelize_case_bf16().options;
  const std::array vf{fact({17, 4}, rt::DType::Float32), fact({1}, rt::DType::Int32)};
  auto plan = kr::voxelize_request(vox, vf);
  require(plan.outputs[0].dtype == rt::DType::BFloat16 &&
              plan.outputs[1].dtype == rt::DType::Int32 &&
              scalar<double>(plan, "quantization_multiplier") == 1.0 &&
              scalar<std::int64_t>(plan, "quantization_zero_point") == 0,
          "SimaVoxelize BF16 request");
  vox.output_dtype = TensorDType::Float32;
  require_throws([&] { kr::validate(vox); }, "SimaVoxelize: output_dtype must be Int8 or BFloat16",
                 "SimaVoxelize rejects an FP32 decorated");

  // PillarScatter: the canvas follows the BF16 features.
  const auto ps = ref::pillar_scatter_case_bf16().options;
  const std::array pf{fact({1, 5, 1, 16}, rt::DType::BFloat16), fact({5, 2}, rt::DType::Int32),
                      fact({1}, rt::DType::Int32)};
  plan = kr::pillar_scatter_request(ps, pf);
  require(plan.inputs[0].dtype == rt::DType::BFloat16 &&
              plan.inputs[0].shape == std::vector<std::int64_t>{5, 16} &&
              plan.outputs[0].dtype == rt::DType::BFloat16 &&
              std::holds_alternative<rt::MlaTiled>(plan.outputs[0].layout) &&
              scalar<std::int64_t>(plan, "zero_point") == 0,
          "SimaPillarScatter BF16 request");
  require_throws(
      [&] {
        const std::array bad{fact({5, 16}, rt::DType::UInt8), fact({5, 2}, rt::DType::Int32),
                             fact({1}, rt::DType::Int32)};
        kr::pillar_scatter_request(ps, bad);
      },
      "features must be INT8 or BF16", "SimaPillarScatter rejects UINT8 features");
  require_throws(
      [&] {
        const std::array bad{fact({5, 16}, rt::DType::BFloat16, {64, 2}),
                             fact({5, 2}, rt::DType::Int32), fact({1}, rt::DType::Int32)};
        kr::pillar_scatter_request(ps, bad);
      },
      "must be dense", "SimaPillarScatter checks BF16 density with two-byte scalars");

  // BEVPoolPlan: input_dtype is named only for BF16; format 1 is dtype-independent.
  auto bp = ref::bev_pool_plan_case().options;
  const std::array cf{fact({2, 4, 4}, rt::DType::Float32), fact({2, 4, 4}, rt::DType::Float32),
                      fact({2, 4, 4}, rt::DType::Float32), fact({4, 4}, rt::DType::Float32)};
  require(!has_parameter(kr::bev_pool_plan_request(bp, cf), "input_dtype"),
          "SimaBEVPoolPlan INT8 keeps the kernels' default input_dtype");
  bp.input_dtype = TensorDType::BFloat16;
  plan = kr::bev_pool_plan_request(bp, cf);
  require(scalar<std::string>(plan, "input_dtype") == "bfloat16" &&
              plan.outputs[0].shape == std::vector<std::int64_t>{64 + 4 * 17 + 4 * 24},
          "SimaBEVPoolPlan BF16 request and dtype-independent v1 capacity");
  bp.input_dtype = TensorDType::Float32;
  require_throws([&] { kr::validate(bp); }, "SimaBEVPoolPlan: input_dtype must be Int8 or BFloat16",
                 "SimaBEVPoolPlan rejects FP32 inputs");
  // Format 2 at fH = 128: the 16 KiB depth window holds 128 INT8 or 64 BF16 bins.
  SimaBEVPoolPlanOptions tall;
  tall.xs.assign(8, 0.0f);
  tall.ys.assign(128, 0.0f);
  tall.ds.assign(200, 1.0f);
  tall.nx = {256, 256, 1};
  tall.format = SimaBEVPoolPlanFormat::V2;
  tall.context_channels = 16;
  const std::uint64_t points = 6ULL * 200 * 128 * 8, tiles = 32 * 32;
  require(kr::bev_pool_plan_capacity_bytes(tall, 6) ==
              64 + 8 * 16 + 8 * tiles + 20 * (tiles * 48 * 2) + 8 * points,
          "SimaBEVPoolPlan INT8 v2 worst case at fH = 128");
  tall.input_dtype = TensorDType::BFloat16;
  require(kr::bev_pool_plan_capacity_bytes(tall, 6) ==
              64 + 8 * 16 + 8 * tiles + 20 * (tiles * 48 * 4) + 8 * points,
          "SimaBEVPoolPlan BF16 v2 worst case at fH = 128");

  // BEVPool: BF16 inputs with two-byte channels-last strides, BF16 or INT8 bev.
  auto pool = ref::bev_pool_case_bf16().options;
  const std::array bf{fact({2, 2, 3, 2}, rt::DType::BFloat16),
                      fact({2, 2, 3, 16}, rt::DType::BFloat16), fact({228}, rt::DType::UInt8)};
  plan = kr::bev_pool_request(pool, bf);
  require(plan.inputs[0].dtype == rt::DType::BFloat16 &&
              strides(plan.inputs[0]) == std::vector<std::int64_t>{24, 2, 12, 4} &&
              strides(plan.inputs[1]) == std::vector<std::int64_t>{192, 2, 96, 32} &&
              plan.outputs[0].dtype == rt::DType::BFloat16 &&
              strides(plan.outputs[0]) == std::vector<std::int64_t>{512, 2, 128, 32} &&
              plan.published[0].stride_bytes == std::vector<std::int64_t>{512, 2, 128, 32} &&
              scalar<std::int64_t>(plan, "depth_zero_point") == 0 &&
              scalar<double>(plan, "quantization_multiplier") == 1.0,
          "SimaBEVPool BF16 request");
  pool.output_dtype = TensorDType::Int8;
  plan = kr::bev_pool_request(pool, bf);
  require(plan.outputs[0].dtype == rt::DType::Int8 &&
              strides(plan.outputs[0]) == std::vector<std::int64_t>{256, 1, 64, 16},
          "SimaBEVPool BF16 inputs with an INT8 bev");
}

void bf16_reference_known_answers() {
  require(ref::to_bf16(1.0f) == 0x3F80 && ref::to_bf16(1.00390625f) == 0x3F80 &&
              ref::to_bf16(1.01171875f) == 0x3F82 && ref::to_bf16(-0.0f) == 0x8000 &&
              ref::to_bf16(std::numeric_limits<float>::infinity()) == 0x7F80 &&
              ref::to_bf16(std::nanf("")) == 0x7FC0 && ref::to_bf16(-std::nanf("")) == 0x7FC0 &&
              ref::to_bf16(std::numeric_limits<float>::max()) == 0x7F80,
          "BF16 nearest-even narrowing, overflow and canonical NaN");
  require(ref::from_bf16(0x3D80) == 0.0625f && std::isnan(ref::from_bf16(0x7FC1)), "BF16 widening");
  const auto v = ref::voxelize_case_bf16();
  const auto r = ref::voxelize(v.options, v.points, v.point_count);
  // Pillar 2 is (3.5, 0.5, 1.5, 0): [3.5,0.5,1.5,0,0,0,0,0,0,1.5].
  const std::array<std::uint16_t, 10> pillar2{0x4060, 0x3F00, 0x3FC0, 0, 0, 0, 0, 0, 0, 0x3FC0};
  for (std::size_t c = 0; c < 10; ++c)
    require(r.decorated_bf16[(2 * 8) * 10 + c] == pillar2[c], "SimaVoxelize BF16 decoration");
  require(r.decorated.empty() && r.decorated_bf16[(2 * 8 + 1) * 10] == 0,
          "SimaVoxelize BF16 pads with +0.0");
  // The first point's x is 2.00390625, which narrows to 2.0 (a tie, to even).
  require(r.decorated_bf16[0] == 0x4000, "SimaVoxelize BF16 rounds to nearest-even");
  const std::vector<std::uint16_t> canvas{0x1234, 0xABCD};
  require(ref::whole_tile_bf16_bytes(canvas, 2) ==
              std::vector<std::uint8_t>{0x34, 0xCD, 0x12, 0xAB},
          "MlaTiled BF16 payload: low bytes, then high bytes");
  // Pillar 0 lands in cell (0,5), 32 bytes per cell: channel 0 is 0x7FC1 and
  // channel 1 is -14.75 (0xC16C). Interleaved NHWC would put 0x7F at byte 161.
  const auto ps = ref::pillar_scatter_case_bf16();
  const auto stored = ref::pillar_scatter_bf16_bytes(ps.options, ps.features_bf16, ps.coordinates,
                                                     ps.count, ps.channels);
  require(stored.size() == 4 * 6 * 16 * 2 && stored[160] == 0xC1 && stored[161] == 0x6C &&
              stored[176] == 0x7F && stored[177] == 0xC1 &&
              std::all_of(stored.begin(), stored.begin() + 160, [](auto b) { return b == 0; }),
          "SimaPillarScatter BF16 canvas bytes are the MlaTiled payload");
  const auto acc = ref::bev_pool_case_bf16_accumulation();
  require(ref::bev_pool_bf16(acc)[(0 * 4 + 1) * 4 + 1] == 0x3F80,
          "SimaBEVPool BF16 sums in binary32: 1 + 2^-8 + 10 * 2^-30 stays on the tie");
}

void reference_known_answers() {
  const SimaKernelQuantization q{2.0f, -3, SimaQuantRounding::NearestEven};
  require(ref::quantize(1.25f, q) == -1, "Quant rounds before adding the zero point");
  require(ref::quantize(0.75f, q) == -1 && ref::quantize(-0.25f, q) == -3,
          "Quant nearest-even ties");
  require(ref::quantize(1e9f, q) == 127 && ref::quantize(-1e9f, q) == -128, "Quant saturates");
  require(ref::quantize(std::nanf(""), q) == -3, "Quant maps NaN to the zero point");

  const auto v = ref::voxelize_case();
  const auto vr = ref::voxelize(v.options, v.points, v.point_count);
  // Pillars by first appearance: cell (x=2,y=1), (0,3), (3,0); rows are (y, x).
  require(vr.count == 3 && vr.coordinates == std::vector<std::int32_t>{1, 2, 3, 0, 0, 3},
          "SimaVoxelize first-appearance pillars and (row, column) order");
  // Pillar 2 holds one point (3.5, 0.5, 1.5, 0): mean offsets are zero and the
  // centre is (3.5, 0.5, 0), so its decoration is [3.5,0.5,1.5,0,0,0,0,0,0,1.5].
  const std::array<std::int8_t, 10> pillar2{11, -1, 3, -3, -3, -3, -3, -3, -3, 3};
  for (std::size_t c = 0; c < 10; ++c)
    require(vr.decorated[(2 * 8 + 0) * 10 + c] == pillar2[c],
            "SimaVoxelize single-point decoration");
  require(vr.decorated[(2 * 8 + 1) * 10] == -3, "SimaVoxelize pads with the zero point");

  const auto p = ref::bev_pool_plan_case();
  const auto plan = ref::bev_pool_plan(p.options, p.calibration);
  // Camera 0 keeps x*d in {0, 2} and camera 1 keeps x*d + 1 in {1, 3}; y*d in
  // {0, 2}: 10 of 24 frustum points land in the 4x4 grid.
  require(plan.size() == 64 + 4 * 17 + 4 * 10, "SimaBEVPoolPlan reference keeps 10 points");
}

} // namespace

// INT8 outputs publish `real = (code - zero_point) * scale`, with scale the
// inverse of the fused multiplier times the real value of one summed unit.
void published_quantization() {
  const auto close = [](const std::optional<kr::Quantization>& q, double scale,
                        std::int64_t zero_point) {
    return q && std::abs(q->scale - scale) <= 1e-12 * scale && q->zero_point == zero_point;
  };
  auto voxelize = ref::voxelize_case().options;
  const std::array points{fact({17, 4}, rt::DType::Float32), fact({1}, rt::DType::Int32)};
  require(close(kr::voxelize_request(voxelize, points).published[0].quant, 0.25, -3),
          "voxelize decorated quant is 1/multiplier");
  require(!kr::voxelize_request(voxelize, points).published[1].quant,
          "voxelize coordinates carry no quant");
  voxelize.output_dtype = TensorDType::BFloat16;
  voxelize.quantization = {};
  require(!kr::voxelize_request(voxelize, points).published[0].quant,
          "voxelize BF16 output carries no quant");

  const auto scatter = ref::pillar_scatter_case().options;
  std::array features{fact({5, 16}, rt::DType::Int8), fact({5, 2}, rt::DType::Int32),
                      fact({1}, rt::DType::Int32)};
  require(!kr::pillar_scatter_request(scatter, features).published[0].quant,
          "pillar_scatter without feature quant publishes none");
  features[0].quant = kr::Quantization{0.125, -7};
  require(close(kr::pillar_scatter_request(scatter, features).published[0].quant, 0.125, -7),
          "pillar_scatter canvas keeps the features' quant");

  // A channel-preserving scatter moves only the quantization axis, not values.
  kr::Quantization per_channel;
  per_channel.axis = 1;
  per_channel.scales.assign(16, 0.125);
  per_channel.scales[7] = 0.25;
  per_channel.zero_points.assign(16, scatter.zero_point);
  features[0].quant = per_channel;
  auto published = kr::pillar_scatter_request(scatter, features).published[0].quant;
  require(published && published->axis == 3 && published->scales == per_channel.scales &&
              published->zero_points == per_channel.zero_points,
          "Scatter preserves channel scales and remaps [M,C] quantization to canvas axis3");
  features[0].shape = {1, 5, 1, 16};
  features[0].quant->axis = 3;
  published = kr::pillar_scatter_request(scatter, features).published[0].quant;
  require(published && published->axis == 3 && published->scales == per_channel.scales,
          "Scatter singleton-extended channel quantization remains axis3");
  const auto valid = features[0];
  features[0].quant->axis = 1;
  require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "trailing channel axis",
                 "Scatter cannot preserve quantization over the scattered pillar axis");
  features[0] = valid;
  features[0].quant->scales.pop_back();
  require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "one scale and zero point",
                 "Scatter validates channel quantization extent");
  features[0] = valid;
  features[0].quant->zero_points.pop_back();
  require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "one scale and zero point",
                 "Scatter validates channel zero-point extent");
  for (const auto scale : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
    features[0] = valid;
    features[0].quant->scales[0] = scale;
    require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "finite and positive",
                   "Scatter refuses malformed channel scales");
  }
  features[0] = valid;
  features[0].quant->zero_points[0] = 128;
  require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "fit INT8",
                 "Scatter refuses out-of-range channel zero points");
  features[0] = valid;
  features[0].quant->zero_points[0] = scatter.zero_point == 0 ? 1 : 0;
  require_throws([&] { kr::pillar_scatter_request(scatter, features); }, "scalar empty-cell",
                 "Scatter cannot fill channel-dependent zero codes with a scalar");

  auto pool = ref::bev_pool_case().options;
  pool.quantization.multiplier = 0.5f;
  pool.quantization.zero_point = 4;
  std::array inputs{fact({2, 2, 3, 2}, rt::DType::Int8), fact({2, 2, 3, 16}, rt::DType::Int8),
                    fact({228}, rt::DType::UInt8)};
  require(!kr::bev_pool_request(pool, inputs).published[0].quant,
          "bev_pool INT8 inputs without scales publish no quant");
  inputs[0].quant = kr::Quantization{0.01, -128};
  inputs[1].quant = kr::Quantization{0.2, 3};
  require(close(kr::bev_pool_request(pool, inputs).published[0].quant, 0.01 * 0.2 / 0.5, 4),
          "bev_pool INT8 quant is depth_scale*context_scale/multiplier");
  for (std::size_t port = 0; port < 2; ++port) {
    const auto saved = inputs[port].quant;
    inputs[port].quant = per_channel;
    require_throws([&] { kr::bev_pool_request(pool, inputs); }, "per-axis quantization",
                   "Pool explicitly rejects unsupported per-axis scale algebra");
    inputs[port].quant = saved;
  }

  inputs[0] = fact({2, 2, 3, 2}, rt::DType::BFloat16);
  inputs[1] = fact({2, 2, 3, 16}, rt::DType::BFloat16);
  pool.depth_zero_point = pool.context_zero_point = 0;
  require(close(kr::bev_pool_request(pool, inputs).published[0].quant, 2.0, 4),
          "bev_pool INT8 from BF16 quant is 1/multiplier");
}

// SegFormer's decode: the MLA output's slice stage publishes 150 of 160 stored
// channels as a strided view, which the request must carry unchanged.
void resize_argmax_request() {
  using Facts = std::vector<kr::TensorFact>;
  ResizeArgMaxOptions opt;
  opt.output_width = 1280;
  opt.output_height = 720;
  auto segformer = fact({1, 128, 128, 150}, rt::DType::Int8, {2621440, 20480, 160, 1});
  segformer.quant = kr::Quantization{0.0625, -3};
  auto plan = kr::resize_argmax_request(opt, Facts{segformer});
  require(plan.operation == "resize_argmax" && plan.target == rt::Target::EV74,
          "resize_argmax runs on the EV74");
  const auto* strided = std::get_if<rt::Strided>(&plan.inputs[0].layout);
  require(strided != nullptr && std::vector<std::int64_t>(strided->strides_bytes.begin(),
                                                          strided->strides_bytes.begin() + 4) ==
                                    std::vector<std::int64_t>{2621440, 20480, 160, 1},
          "resize_argmax reads the padded MLA output in place");
  require(plan.outputs[0].shape == std::vector<std::int64_t>{1, 720, 1280} &&
              plan.outputs[0].dtype == rt::DType::UInt8 && plan.published[0].name == "class_map" &&
              plan.published[0].shape == plan.outputs[0].shape,
          "resize_argmax emits a UINT8 [N,H,W] class map");
  require(!scalar<bool>(plan, "align_corners"), "resize_argmax defaults to half-pixel centres");

  opt.align_corners = true;
  plan = kr::resize_argmax_request(opt, Facts{fact({128, 128, 300}, rt::DType::BFloat16)});
  require(plan.target == rt::Target::EV74 && scalar<bool>(plan, "align_corners") &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[0].layout) &&
              plan.outputs[0].shape == std::vector<std::int64_t>{720, 1280} &&
              plan.outputs[0].dtype == rt::DType::Int32,
          "rank-3 scores give [H,W]; more than 256 classes need INT32 indices");
  plan = kr::resize_argmax_request(opt, Facts{fact({2, 4, 4, 256}, rt::DType::UInt8)});
  require(plan.outputs[0].dtype == rt::DType::UInt8 &&
              plan.outputs[0].shape == std::vector<std::int64_t>{2, 720, 1280},
          "256 classes still fit UINT8 indices; the batch axis is kept");

  require_throws([&] { kr::resize_argmax_request(opt, Facts{fact({128, 150}, rt::DType::Int8)}); },
                 "[h,w,C] or [N,h,w,C]", "resize_argmax rejects rank-2 scores");
  require_throws(
      [&] { kr::resize_argmax_request(opt, Facts{fact({1, 4, 4, 2}, rt::DType::Float16)}); },
      "INT8, UINT8, BF16 or FP32", "resize_argmax rejects FP16 scores");
  auto chw = fact({1, 150, 128, 128}, rt::DType::Float32);
  chw.layout = "CHW";
  require_throws([&] { kr::resize_argmax_request(opt, Facts{chw}); }, "channels last",
                 "resize_argmax rejects CHW scores");
  require_throws([&] { kr::resize_argmax_request(opt, {}); }, "exactly one",
                 "resize_argmax takes one score tensor");
  auto short_strides = segformer;
  short_strides.stride_bytes.pop_back();
  require_throws([&] { kr::resize_argmax_request(opt, Facts{short_strides}); },
                 "strides do not match rank", "resize_argmax rejects partial strides");

  // Raw integer scores rank classes like their dequantized values only under one
  // positive scale; anything else must be dequantized before the decode.
  auto per_axis = segformer;
  per_axis.quant = kr::Quantization{1.0, 0, 3, std::vector<double>(150, 0.0625),
                                    std::vector<std::int64_t>(150, 0)};
  require_throws([&] { kr::resize_argmax_request(opt, Facts{per_axis}); }, "per-axis",
                 "resize_argmax rejects per-class INT8 quantization");
  auto negative = segformer;
  negative.quant->scale = -0.0625;
  require_throws([&] { kr::resize_argmax_request(opt, Facts{negative}); },
                 "positive quantization scale", "resize_argmax rejects a negative score scale");
  auto unquantized = segformer;
  unquantized.quant.reset();
  kr::resize_argmax_request(opt, Facts{unquantized});
  auto bf16_per_axis = fact({1, 4, 4, 3}, rt::DType::BFloat16);
  bf16_per_axis.quant = per_axis.quant;
  kr::resize_argmax_request(opt, Facts{bf16_per_axis});

  opt.output_width = 0;
  require_throws([&] { kr::validate(opt); }, "must be positive",
                 "resize_argmax rejects an empty output size");
  opt.output_width = 1280;
  opt.output_height = -1;
  require_throws([&] { kr::validate(opt); }, "ResizeArgMax: output_width",
                 "resize_argmax rejects a negative output height");
}

// RankFilter: one dense UINT8 [outer...,H,W,1] image, forwarded unchanged in shape.
void rank_filter_request() {
  using Facts = std::vector<kr::TensorFact>;
  RankFilterOptions opt;
  auto frame = fact({1080, 1920, 1}, rt::DType::UInt8);
  frame.layout = "HWC";
  auto plan = kr::rank_filter_request(opt, Facts{frame});
  require(plan.operation == "rank_filter" && plan.target == rt::Target::EV74,
          "rank_filter runs on the EV74");
  require(plan.inputs.size() == 1 && plan.outputs.size() == 1 && plan.published.size() == 1 &&
              plan.inputs[0].shape == frame.shape && plan.inputs[0].dtype == rt::DType::UInt8 &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[0].layout) &&
              plan.outputs[0].shape == frame.shape && plan.outputs[0].dtype == rt::DType::UInt8,
          "rank_filter maps one dense UINT8 image to one of the same shape");
  require(plan.published[0].name == "filtered" && plan.published[0].shape == frame.shape &&
              plan.published[0].layout == "HWC" && plan.published[0].stride_bytes.empty(),
          "rank_filter publishes a dense image with the input's logical layout");
  require(scalar<std::string>(plan, "mode") == "median" &&
              scalar<std::int64_t>(plan, "window") == 3,
          "rank_filter defaults to a 3x3 median");
  const std::vector<std::pair<RankFilterMode, std::string>> modes{
      {RankFilterMode::Min, "min"},
      {RankFilterMode::Max, "max"},
      {RankFilterMode::Median, "median"}};
  for (const auto& [mode, name] : modes) {
    opt.mode = mode;
    opt.window = 7;
    plan = kr::rank_filter_request(opt, Facts{fact({2, 3, 720, 1280, 1}, rt::DType::UInt8)});
    require(scalar<std::string>(plan, "mode") == name &&
                scalar<std::int64_t>(plan, "window") == 7 &&
                plan.outputs[0].shape == std::vector<std::int64_t>{2, 3, 720, 1280, 1},
            "rank_filter forwards mode " + name + ", the window and the batch axes");
  }
  // The EV74 window bounds (Median 3 or 5, Min/Max up to 7) are the provider's admission.
  opt.window = 9;
  kr::rank_filter_request(opt, Facts{frame});

  require_throws([&] { kr::rank_filter_request(opt, {}); }, "exactly one image",
                 "rank_filter takes one image");
  require_throws([&] { kr::rank_filter_request(opt, Facts{frame, frame}); }, "exactly one image",
                 "rank_filter rejects a second image");
  require_throws([&] { kr::rank_filter_request(opt, Facts{fact({1080, 1920}, rt::DType::UInt8)}); },
                 "add a trailing channel axis", "rank_filter rejects an [H,W] frame");
  require_throws(
      [&] { kr::rank_filter_request(opt, Facts{fact({1080, 1920, 3}, rt::DType::UInt8)}); },
      "one channel", "rank_filter rejects a colour image");
  require_throws(
      [&] { kr::rank_filter_request(opt, Facts{fact({1, 1, 1, 1, 8, 8, 1}, rt::DType::UInt8)}); },
      "rank 3 to 6", "rank_filter rejects rank 7");
  require_throws([&] { kr::rank_filter_request(opt, Facts{fact({8, 8, 1}, rt::DType::Int8)}); },
                 "image must be UINT8", "rank_filter rejects INT8 pixels");
  require_throws(
      [&] { kr::rank_filter_request(opt, Facts{fact({8, 8, 1}, rt::DType::UInt8, {16, 1, 1})}); },
      "must be dense", "rank_filter rejects a strided image");

  opt.window = 4;
  require_throws([&] { kr::validate(opt); }, "RankFilter: window must be odd and at least 3",
                 "rank_filter rejects an even window");
  opt.window = 1;
  require_throws([&] { kr::validate(opt); }, "window must be odd and at least 3",
                 "rank_filter rejects a 1x1 window");
  opt.window = 3;
  opt.mode = static_cast<RankFilterMode>(7);
  require_throws([&] { kr::validate(opt); }, "mode must be Min, Max or Median",
                 "rank_filter rejects an unknown mode");
}

// Hand-computed answers of the independent rank-filter oracle the device suite uses.
void rank_filter_reference_known_answers() {
  namespace rf = ::rank_filter_test::reference;
  const std::vector<std::uint8_t> ramp{1, 2, 3, 4, 5, 6, 7, 8, 9};
  // Corner (0,0) with a replicated border sees {1,1,2,1,1,2,4,4,5}.
  require(rf::rank_filter(ramp, 1, 3, 3, rf::Mode::Min, 3) ==
              std::vector<std::uint8_t>{1, 1, 2, 1, 1, 2, 4, 4, 5},
          "3x3 erosion of a ramp");
  require(rf::rank_filter(ramp, 1, 3, 3, rf::Mode::Max, 3) ==
              std::vector<std::uint8_t>{5, 6, 6, 8, 9, 9, 8, 9, 9},
          "3x3 dilation of a ramp");
  require(rf::rank_filter(ramp, 1, 3, 3, rf::Mode::Median, 3) ==
              std::vector<std::uint8_t>{2, 3, 3, 4, 5, 6, 7, 7, 8},
          "3x3 median of a ramp");
  // A single bright pixel vanishes under a median and an erosion, and grows under a dilation.
  std::vector<std::uint8_t> spot(25, 10);
  spot[12] = 200;
  require(rf::rank_filter(spot, 1, 5, 5, rf::Mode::Median, 3) == std::vector<std::uint8_t>(25, 10),
          "3x3 median removes an isolated spot");
  const auto grown = rf::rank_filter(spot, 1, 5, 5, rf::Mode::Max, 3);
  require(std::count(grown.begin(), grown.end(), 200) == 9 && grown[0] == 10,
          "3x3 dilation grows a spot to 3x3");
  // Images of a batch are independent: no window reaches into the neighbouring image.
  std::vector<std::uint8_t> pair(18, 0);
  std::fill(pair.begin() + 9, pair.end(), 255);
  require(rf::rank_filter(pair, 2, 3, 3, rf::Mode::Max, 5) == pair,
          "batched images are independent");
}

// ColumnStrips: one dense UINT8 [outer...,H,W,1] image -> [outer...,H+2r,W/n+2r,n] strips.
void column_strips_request() {
  using Facts = std::vector<kr::TensorFact>;
  ColumnStripsOptions opt;
  auto frame = fact({1080, 1920, 1}, rt::DType::UInt8);
  frame.layout = "HWC";
  auto plan = kr::column_strips_request(opt, Facts{frame});
  require(plan.operation == "column_strips" && plan.target == rt::Target::EV74,
          "column_strips runs on the EV74");
  require(plan.inputs.size() == 1 && plan.outputs.size() == 1 && plan.published.size() == 1 &&
              plan.inputs[0].shape == frame.shape && plan.inputs[0].dtype == rt::DType::UInt8 &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[0].layout) &&
              plan.outputs[0].shape == std::vector<std::int64_t>{1080, 120, 16} &&
              plan.outputs[0].dtype == rt::DType::Int8 &&
              std::holds_alternative<rt::Contiguous>(plan.outputs[0].layout),
          "column_strips defaults to 16 INT8 strips without a halo");
  require(plan.published[0].name == "strips" && plan.published[0].shape == plan.outputs[0].shape &&
              plan.published[0].layout == "HWC" && plan.published[0].stride_bytes.empty() &&
              !plan.published[0].tiled,
          "column_strips publishes dense channels-last strips");
  require(scalar<std::int64_t>(plan, "strips") == 16 && scalar<std::int64_t>(plan, "halo") == 0 &&
              scalar<double>(plan, "quantization_multiplier") == 1.0 &&
              scalar<std::int64_t>(plan, "quantization_zero_point") == 0 &&
              scalar<std::string>(plan, "quantization_rounding") == "nearest_even",
          "column_strips forwards every parameter");
  require(plan.published[0].quant && plan.published[0].quant->scale == 1.0 &&
              plan.published[0].quant->zero_point == 0,
          "INT8 strips carry the identity quantization");

  opt.strips = 48;
  opt.halo = 3;
  opt.quantization = {0.5f, -128, SimaQuantRounding::TowardNegative};
  plan = kr::column_strips_request(opt, Facts{fact({2, 3, 720, 1296, 1}, rt::DType::UInt8)});
  require(plan.outputs[0].shape == std::vector<std::int64_t>{2, 3, 726, 33, 48},
          "column_strips pads by the halo on both sides and keeps the batch axes");
  require(scalar<std::int64_t>(plan, "strips") == 48 && scalar<std::int64_t>(plan, "halo") == 3 &&
              scalar<double>(plan, "quantization_multiplier") == 0.5 &&
              scalar<std::int64_t>(plan, "quantization_zero_point") == -128 &&
              scalar<std::string>(plan, "quantization_rounding") == "toward_negative",
          "column_strips forwards strips, halo and the quantization");
  require(plan.published[0].quant && plan.published[0].quant->scale == 2.0 &&
              plan.published[0].quant->zero_point == -128,
          "INT8 strips dequantize with 1 / multiplier");

  opt.output_dtype = TensorDType::BFloat16;
  opt.quantization = {};
  plan = kr::column_strips_request(opt, Facts{frame});
  require(plan.outputs[0].dtype == rt::DType::BFloat16 &&
              plan.outputs[0].shape == std::vector<std::int64_t>{1086, 46, 48} &&
              !plan.published[0].quant,
          "BF16 strips carry no quantization");
  // Strip counts, halos and widths beyond the EV74 implementation are the provider's admission.
  opt.strips = 1;
  opt.halo = 1079;
  kr::column_strips_request(opt, Facts{frame});

  opt = {};
  require_throws([&] { kr::column_strips_request(opt, {}); }, "expects 1 input tensor (image)",
                 "column_strips takes one image");
  require_throws([&] { kr::column_strips_request(opt, Facts{frame, frame}); },
                 "expects 1 input tensor", "column_strips rejects a second image");
  require_throws([&] { kr::column_strips_request(opt, Facts{fact({64, 64}, rt::DType::UInt8)}); },
                 "add a trailing channel axis", "column_strips rejects an [H,W] frame");
  require_throws(
      [&] { kr::column_strips_request(opt, Facts{fact({64, 64, 3}, rt::DType::UInt8)}); },
      "one channel", "column_strips rejects a colour image");
  require_throws([&] { kr::column_strips_request(opt, Facts{fact({64, 64, 1}, rt::DType::Int8)}); },
                 "image must be UINT8", "column_strips rejects INT8 pixels");
  require_throws(
      [&] {
        kr::column_strips_request(opt, Facts{fact({8, 16, 1}, rt::DType::UInt8, {32, 1, 1})});
      },
      "must be dense", "column_strips rejects a strided image");
  require_throws(
      [&] { kr::column_strips_request(opt, Facts{fact({64, 72, 1}, rt::DType::UInt8)}); },
      "image width 72 must be a multiple of strips (16)", "column_strips needs whole strips");

  opt.strips = 0;
  require_throws([&] { kr::validate(opt); }, "ColumnStrips: strips must be at least 1",
                 "column_strips rejects zero strips");
  opt.strips = 16;
  opt.halo = -1;
  require_throws([&] { kr::validate(opt); }, "ColumnStrips: halo must not be negative",
                 "column_strips rejects a negative halo");
  opt.halo = 0;
  opt.output_dtype = TensorDType::UInt8;
  require_throws([&] { kr::validate(opt); }, "output_dtype must be Int8 or BFloat16",
                 "column_strips rejects UINT8 strips");
}

// ColumnUnstrips: dense INT8 or BF16 [outer...,H,w,n] strips -> one [outer...,H,n*w,1] image.
void column_unstrips_request() {
  using Facts = std::vector<kr::TensorFact>;
  ColumnUnstripsOptions opt;
  auto strips = fact({1080, 120, 16}, rt::DType::Int8);
  strips.layout = "HWC";
  auto plan = kr::column_unstrips_request(opt, Facts{strips});
  require(plan.operation == "column_unstrips" && plan.target == rt::Target::EV74,
          "column_unstrips runs on the EV74");
  require(plan.inputs.size() == 1 && plan.outputs.size() == 1 && plan.published.size() == 1 &&
              plan.inputs[0].shape == strips.shape && plan.inputs[0].dtype == rt::DType::Int8 &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[0].layout) &&
              plan.outputs[0].shape == std::vector<std::int64_t>{1080, 1920, 1} &&
              plan.outputs[0].dtype == rt::DType::UInt8,
          "column_unstrips writes INT8 strips into one UINT8 image by default");
  require(plan.published[0].name == "image" && plan.published[0].shape == plan.outputs[0].shape &&
              plan.published[0].layout == "HWC" && !plan.published[0].quant,
          "column_unstrips publishes a dense image without quantization");
  require(scalar<double>(plan, "dequantization_scale") == 1.0 &&
              scalar<std::int64_t>(plan, "dequantization_zero_point") == 0,
          "column_unstrips forwards the identity dequantization");

  opt.scale = 0.25f;
  opt.zero_point = -128;
  opt.output_dtype = TensorDType::Float32;
  plan = kr::column_unstrips_request(opt, Facts{fact({2, 720, 20, 64}, rt::DType::BFloat16)});
  require(plan.inputs[0].dtype == rt::DType::BFloat16 &&
              plan.outputs[0].dtype == rt::DType::Float32 &&
              plan.outputs[0].shape == std::vector<std::int64_t>{2, 720, 1280, 1} &&
              scalar<double>(plan, "dequantization_scale") == 0.25 &&
              scalar<std::int64_t>(plan, "dequantization_zero_point") == -128,
          "column_unstrips keeps the batch axes and forwards the dequantization");

  require_throws([&] { kr::column_unstrips_request(opt, {}); }, "expects 1 input tensor (strips)",
                 "column_unstrips takes one strip tensor");
  require_throws([&] { kr::column_unstrips_request(opt, Facts{fact({120, 16}, rt::DType::Int8)}); },
                 "rank 3 to 6", "column_unstrips rejects rank 2");
  require_throws(
      [&] {
        kr::column_unstrips_request(opt, Facts{fact({1, 1, 1, 1, 8, 8, 16}, rt::DType::Int8)});
      },
      "rank 3 to 6", "column_unstrips rejects rank 7");
  require_throws(
      [&] { kr::column_unstrips_request(opt, Facts{fact({8, 8, 16}, rt::DType::UInt8)}); },
      "strips must be INT8 or BF16, got UINT8", "column_unstrips rejects UINT8 strips");
  require_throws(
      [&] {
        kr::column_unstrips_request(opt, Facts{fact({8, 8, 16}, rt::DType::Int8, {256, 32, 1})});
      },
      "must be dense", "column_unstrips rejects strided strips");

  opt.output_dtype = TensorDType::BFloat16;
  require_throws([&] { kr::validate(opt); },
                 "ColumnUnstrips: output_dtype must be UInt8 or Float32",
                 "column_unstrips rejects a BF16 image");
}

// Hand-computed answers of the independent strip oracles the device suites use.
void column_strips_reference_known_answers() {
  namespace cs = ::column_strips_test::reference;
  // One 3x4 image, two strips of two columns, halo 1: reflect-101 repeats the neighbour, not the
  // edge, so padded row -1 is row 1 and padded column -1 is column 1.
  const std::vector<std::uint8_t> image{0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23};
  const auto strips = cs::column_strips_int8(image, 1, 3, 4, 2, 1, {});
  // Output [5][4][2]: strip 0 covers padded columns -1..2, strip 1 columns 1..4.
  const std::vector<std::int8_t> row0{11, 11, 10, 12, 11, 13, 12, 12};
  const std::vector<std::int8_t> row1{1, 1, 0, 2, 1, 3, 2, 2};
  require(strips.size() == 40 && std::equal(row0.begin(), row0.end(), strips.begin()) &&
              std::equal(row1.begin(), row1.end(), strips.begin() + 8) &&
              std::equal(row0.begin(), row0.end(), strips.begin() + 16) &&
              std::equal(row0.begin(), row0.end(), strips.begin() + 32),
          "reflect-101 strips of a 3x4 ramp");
  // Quant's equation: binary32 product first, then the selected rounding, then saturation.
  require(cs::quantize(5, {0.1f, 0, cs::Rounding::NearestEven}) == 0,
          "5 * 0.1f is the binary32 value 0.5, which rounds to even 0");
  require(cs::quantize(3, {0.5f, 0, cs::Rounding::NearestEven}) == 2 &&
              cs::quantize(3, {0.5f, 0, cs::Rounding::TowardZero}) == 1 &&
              cs::quantize(3, {0.5f, 0, cs::Rounding::TowardPositive}) == 2 &&
              cs::quantize(3, {0.5f, 0, cs::Rounding::TowardNegative}) == 1,
          "1.5 under every rounding");
  require(cs::quantize(255, {1.0f, -128, cs::Rounding::NearestEven}) == 127 &&
              cs::quantize(0, {1.0f, -128, cs::Rounding::NearestEven}) == -128 &&
              cs::quantize(200, {1.0f, 0, cs::Rounding::NearestEven}) == 127,
          "zero point and saturation");
  require(cs::column_strips_bf16({1, 2, 255, 128}, 1, 1, 4, 4, 0) ==
              std::vector<std::uint16_t>{0x3f80, 0x4000, 0x437f, 0x4300},
          "BF16 strips hold the pixel values exactly");
  // Unstrips: [H=1][w=2][n=2] -> one row [c0x0, c0x1, c1x0, c1x1].
  const std::vector<std::int8_t> codes{-128, 0, 127, 1};
  require(cs::column_unstrips_int8<std::uint8_t>(codes, 1, 1, 2, 2, 1.0f, -128) ==
              std::vector<std::uint8_t>{0, 255, 128, 129},
          "INT8 strips back side by side, dequantized and saturated");
  require(cs::column_unstrips_int8<float>(codes, 1, 1, 2, 2, 0.5f, 0) ==
              std::vector<float>{-64.0f, 63.5f, 0.0f, 0.5f},
          "INT8 strips dequantized to FP32");
  require(cs::saturate_u8(2.5f) == 2 && cs::saturate_u8(3.5f) == 4 && cs::saturate_u8(-0.4f) == 0 &&
              cs::saturate_u8(255.5f) == 255 &&
              cs::saturate_u8(std::numeric_limits<float>::quiet_NaN()) == 0,
          "saturate_cast<uchar> rounds ties to even, clamps and maps NaN to 0");
  require(cs::column_unstrips_bf16<float>({0x3f80, 0x4040, 0xbf80, 0x4300}, 1, 1, 2, 2) ==
              std::vector<float>{1.0f, -1.0f, 3.0f, 128.0f},
          "BF16 strips widened to FP32");
}

std::vector<std::int64_t> ints(const kr::KernelRequestPlan& plan, const std::string& name) {
  std::vector<std::int64_t> out;
  for (const auto& v : std::get<rt::ParameterArray>(parameter(plan, name).value.value))
    out.push_back(std::get<std::int64_t>(v.value));
  return out;
}

// FixedRemap: a UINT8 image and OpenCV's fixed-point maps -> the image at the maps' extent.
void fixed_remap_request() {
  using Facts = std::vector<kr::TensorFact>;
  FixedRemapOptions opt;
  auto image = fact({1080, 1920, 3}, rt::DType::UInt8);
  image.layout = "HWC";
  const auto map1 = fact({720, 1280, 2}, rt::DType::Int16);
  const auto map2 = fact({720, 1280, 1}, rt::DType::UInt16);
  auto plan = kr::fixed_remap_request(opt, Facts{image, map1, map2});
  require(plan.operation == "fixed_remap" && plan.target == rt::Target::EV74,
          "fixed_remap runs on the EV74");
  require(plan.inputs.size() == 3 && plan.outputs.size() == 1 && plan.published.size() == 1 &&
              plan.inputs[0].shape == image.shape && plan.inputs[0].dtype == rt::DType::UInt8 &&
              plan.inputs[1].shape == map1.shape && plan.inputs[1].dtype == rt::DType::Int16 &&
              plan.inputs[2].shape == map2.shape && plan.inputs[2].dtype == rt::DType::UInt16 &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[1].layout) &&
              plan.outputs[0].shape == std::vector<std::int64_t>{720, 1280, 3} &&
              plan.outputs[0].dtype == rt::DType::UInt8,
          "fixed_remap maps a 1080p RGB image through 720p maps");
  require(plan.published[0].name == "remapped" &&
              plan.published[0].shape == plan.outputs[0].shape && plan.published[0].layout == "HWC",
          "fixed_remap publishes a dense image with the source's logical layout");
  require(scalar<std::string>(plan, "interpolation") == "bilinear" &&
              scalar<std::string>(plan, "border") == "constant" &&
              ints(plan, "border_value") == std::vector<std::int64_t>{0, 0, 0},
          "fixed_remap defaults to bilinear with a black constant border");

  opt = {FixedRemapInterpolation::Nearest, FixedRemapBorder::Replicate, {7, 128, 255}};
  plan = kr::fixed_remap_request(opt, Facts{fact({2, 3, 48, 64, 1}, rt::DType::UInt8),
                                            fact({2, 3, 30, 40, 2}, rt::DType::Int16),
                                            fact({2, 3, 30, 40, 1}, rt::DType::UInt16)});
  require(plan.outputs[0].shape == std::vector<std::int64_t>{2, 3, 30, 40, 1} &&
              scalar<std::string>(plan, "interpolation") == "nearest" &&
              scalar<std::string>(plan, "border") == "replicate" &&
              ints(plan, "border_value") == std::vector<std::int64_t>{7, 128, 255},
          "fixed_remap keeps the batch axes and forwards every parameter");
  // One map for every image of a batch; the map forms and extent bounds are the provider's.
  plan = kr::fixed_remap_request(opt, Facts{fact({4, 48, 64, 3}, rt::DType::UInt8),
                                            fact({30, 40, 2}, rt::DType::Int16),
                                            fact({30, 40, 1}, rt::DType::UInt16)});
  require(plan.outputs[0].shape == std::vector<std::int64_t>{4, 30, 40, 3},
          "fixed_remap applies one map to every image");

  require_throws([&] { kr::fixed_remap_request(opt, Facts{image, map1}); },
                 "expects 3 input tensors (image, map1, map2), got 2", "fixed_remap needs map2");
  require_throws(
      [&] { kr::fixed_remap_request(opt, Facts{fact({48, 64, 2}, rt::DType::UInt8), map1, map2}); },
      "one or three channels", "fixed_remap rejects two channels");
  require_throws(
      [&] { kr::fixed_remap_request(opt, Facts{fact({48, 64}, rt::DType::UInt8), map1, map2}); },
      "add a trailing channel axis", "fixed_remap rejects an [H,W] frame");
  require_throws(
      [&] {
        kr::fixed_remap_request(opt, Facts{image, fact({720, 1280, 2}, rt::DType::Float32), map2});
      },
      "map1 must be INT16, got FP32", "fixed_remap rejects a float map");
  require_throws(
      [&] {
        kr::fixed_remap_request(opt, Facts{image, map1, fact({720, 1280}, rt::DType::Int16)});
      },
      "map2 must be UINT16, got INT16", "fixed_remap rejects a signed fraction map");
  require_throws(
      [&] {
        kr::fixed_remap_request(opt, Facts{image, fact({720, 1280}, rt::DType::Int16), map2});
      },
      "map1 must be [Ho,Wo,2] or [N...,Ho,Wo,2]", "fixed_remap rejects a one-channel map1");
  require_throws(
      [&] {
        kr::fixed_remap_request(
            opt, Facts{image, fact({720, 1280, 2}, rt::DType::Int16, {10240, 4, 2}), map2});
      },
      "must be dense", "fixed_remap rejects a strided map");

  opt.interpolation = static_cast<FixedRemapInterpolation>(5);
  require_throws([&] { kr::validate(opt); },
                 "FixedRemap: interpolation must be Bilinear or Nearest",
                 "fixed_remap rejects an unknown interpolation");
  opt.interpolation = FixedRemapInterpolation::Bilinear;
  opt.border = static_cast<FixedRemapBorder>(5);
  require_throws([&] { kr::validate(opt); }, "FixedRemap: border must be Constant or Replicate",
                 "fixed_remap rejects an unknown border");
}

// Hand-computed answers of the independent remap oracle the device suite uses.
void fixed_remap_reference_known_answers() {
  namespace fr = ::fixed_remap_test::reference;
  using I = fr::Interpolation;
  using B = fr::Border;
  // OpenCV's weight table: exact products except index 0, and every row sums to 2^15.
  require(fr::bilinear_weights(0) == std::array<int, 4>{32767, 0, 0, 1} &&
              fr::bilinear_weights(16) == std::array<int, 4>{16384, 16384, 0, 0} &&
              fr::bilinear_weights(5 * 32 + 3) ==
                  std::array<int, 4>{32 * 29 * 27, 32 * 3 * 27, 32 * 29 * 5, 32 * 3 * 5},
          "bilinear weight table");
  for (unsigned a = 0; a < 1024; ++a) {
    const auto w = fr::bilinear_weights(a);
    require(w[0] + w[1] + w[2] + w[3] == 32768, "bilinear weights sum to 2^15");
  }
  // One row [10, 20] (H = 1, W = 2), one output pixel per case.
  const std::vector<std::uint8_t> row{10, 20};
  const fr::Geometry g{1, 1, 2, 1, 1, 1, false};
  const auto remap = [&](std::int16_t x, std::uint16_t a, I interpolation, B border) {
    return fr::fixed_remap(row, {x, 0}, {a}, g, interpolation, border, {100, 0, 0}).front();
  };
  require(remap(0, 0, I::Bilinear, B::Constant) == 10, "index 0 copies the pixel");
  // (16384 * 10 + 16384 * 20 + 2^14) >> 15 = 15.5 -> 15.
  require(remap(0, 16, I::Bilinear, B::Constant) == 15, "half-pixel blend rounds down");
  // Left tap outside: (16384 * 100 + 16384 * 10 + 2^14) >> 15 = 55.
  require(remap(-1, 16, I::Bilinear, B::Constant) == 55, "constant border blends in");
  require(remap(-2, 16, I::Bilinear, B::Constant) == 100, "far outside is the border value");
  require(remap(2, 0, I::Bilinear, B::Constant) == 100, "X >= W is the border value");
  require(remap(-1, 16, I::Bilinear, B::Replicate) == 10, "replicate clamps every tap");
  require(remap(5, 0, I::Bilinear, B::Replicate) == 20, "replicate clamps far outside");
  // The row below (Y + 1 = 1 >= H) reads the border with weight 32 * 16 * fy.
  require(remap(0, 16 * 32, I::Bilinear, B::Constant) == 55, "vertical blend with the border");
  require(remap(0, 16, I::Nearest, B::Constant) == 20 &&
              remap(0, 15, I::Nearest, B::Constant) == 10,
          "nearest rounds a fraction of 16/32 up");
  require(remap(1, 16, I::Nearest, B::Constant) == 100 &&
              remap(1, 16, I::Nearest, B::Replicate) == 20,
          "nearest outside: border value or clamp");
  require(remap(0, 1024 + 16, I::Nearest, B::Constant) == 20 &&
              remap(0, 0xfc00, I::Bilinear, B::Constant) == 10,
          "only the low 10 bits of map2 are used");
  require(remap(32767, 16, I::Nearest, B::Replicate) == 10,
          "nearest wraps 32767 + 1 to -32768 like OpenCV");
  // RGB: the same taps per channel, and per-image maps.
  const std::vector<std::uint8_t> rgb{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const fr::Geometry two{2, 1, 2, 3, 1, 1, true};
  require(fr::fixed_remap(rgb, {1, 0, 0, 0}, {0, 0}, two, I::Nearest, B::Constant, {0, 0, 0}) ==
              std::vector<std::uint8_t>{4, 5, 6, 7, 8, 9},
          "per-image maps pick a different pixel in each image");
}

// Lut: a dense UINT8 image of any rank 1 to 6 and a [256] table -> the mapped image.
void lut_request() {
  using Facts = std::vector<kr::TensorFact>;
  auto image = fact({1080, 1920, 3}, rt::DType::UInt8);
  image.layout = "HWC";
  const auto table = fact({256}, rt::DType::UInt8);
  auto plan = kr::lut_request(Facts{image, table});
  require(plan.operation == "lut" && plan.target == rt::Target::EV74, "lut runs on the EV74");
  require(plan.inputs.size() == 2 && plan.outputs.size() == 1 && plan.published.size() == 1 &&
              plan.inputs[0].shape == image.shape && plan.inputs[0].dtype == rt::DType::UInt8 &&
              plan.inputs[1].shape == std::vector<std::int64_t>{256} &&
              plan.inputs[1].dtype == rt::DType::UInt8 &&
              std::holds_alternative<rt::Contiguous>(plan.inputs[1].layout) &&
              plan.outputs[0].shape == image.shape && plan.outputs[0].dtype == rt::DType::UInt8 &&
              plan.parameters.empty(),
          "lut maps an image through a table, without parameters");
  require(plan.published[0].name == "mapped" && plan.published[0].shape == image.shape &&
              plan.published[0].layout == "HWC",
          "lut publishes the image's shape and logical layout");
  for (const auto& shape : {std::vector<std::int64_t>{7}, std::vector<std::int64_t>{3, 5},
                            std::vector<std::int64_t>{1, 2, 3, 4, 5, 6}})
    require(kr::lut_request(Facts{fact(shape, rt::DType::UInt8), table}).outputs[0].shape == shape,
            "lut takes any rank from 1 to 6");

  require_throws([&] { kr::lut_request(Facts{image}); }, "expects 2 input tensors (image, table)",
                 "lut needs a table");
  require_throws(
      [&] { kr::lut_request(Facts{fact({1, 1, 1, 1, 1, 2, 3}, rt::DType::UInt8), table}); },
      "image must have rank 1 to 6", "lut rejects rank 7");
  require_throws([&] { kr::lut_request(Facts{fact({8, 8, 1}, rt::DType::Int8), table}); },
                 "image must be UINT8", "lut rejects INT8 pixels");
  require_throws([&] { kr::lut_request(Facts{image, fact({255}, rt::DType::UInt8)}); },
                 "table must be [256], got [255]", "lut rejects a short table");
  require_throws([&] { kr::lut_request(Facts{image, fact({1, 256}, rt::DType::UInt8)}); },
                 "table must be [256], got [1,256]", "lut rejects a two-axis table");
  require_throws([&] { kr::lut_request(Facts{image, fact({256}, rt::DType::Int8)}); },
                 "table must be UINT8", "lut rejects an INT8 table");
  require_throws(
      [&] { kr::lut_request(Facts{fact({8, 8, 3}, rt::DType::UInt8, {32, 3, 1}), table}); },
      "must be dense", "lut rejects a strided image");
}

int main() {
  try {
    voxelize_request();
    pillar_scatter_request();
    bev_pool_plan_request();
    bev_pool_request();
    bev_pool_logical_axes();
    checked_extent_boundaries();
    dtype_tokens();
    reference_known_answers();
    bf16_requests();
    bf16_reference_known_answers();
    published_quantization();
    resize_argmax_request();
    rank_filter_request();
    rank_filter_reference_known_answers();
    column_strips_request();
    column_unstrips_request();
    column_strips_reference_known_answers();
    fixed_remap_request();
    fixed_remap_reference_known_answers();
    lut_request();
  } catch (const std::exception& error) {
    std::cerr << "[FAIL] unit_bevfusion_kernel_requests_test: " << error.what() << "\n";
    return 1;
  }
  std::cout << "[OK] unit_bevfusion_kernel_requests_test\n";
  return 0;
}
