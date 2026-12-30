#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// Pure construction of the named kernels-library requests behind the SimaVoxelize,
// SimaPillarScatter, SimaBEVPoolPlan, SimaBEVPool and SimaCenterHeadDecode Nodes. No Scheduler
// call, GStreamer or runtime state is involved, so the exact request Core forwards is testable in
// isolation. Numerical admission remains the kernels provider's: these builders
// only derive tensor specifications from the upstream contract and the options.

#include "nodes/sima/ResizeArgMax.h"
#include "nodes/sima/SimaBEVPool.h"
#include "nodes/sima/SimaBEVPoolPlan.h"
#include "nodes/sima/SimaCenterHeadDecode.h"
#include "nodes/sima/SimaPillarScatter.h"
#include "nodes/sima/SimaVoxelize.h"

#include <simaai/scheduler/client/parameters.h>
#include <simaai/scheduler/client/tensor.h>

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace simaai::neat::nodes_internal::kernel_requests {
namespace rt = ::simaai::scheduler::client;

/// Numerical metadata only; per-axis values use the authored logical axis.
struct Quantization {
  double scale = 1.0;
  std::int64_t zero_point = 0;
  int axis = -1; ///< Negative for scalar scale/zero_point; otherwise per-axis.
  std::vector<double> scales;
  std::vector<std::int64_t> zero_points;
};

/// One upstream tensor, as the Node's contract compiler observed it.
struct TensorFact {
  std::vector<std::int64_t> shape;
  rt::DType dtype = rt::DType::Float32;
  std::vector<std::int64_t> stride_bytes; ///< Empty or per-axis byte strides.
  std::string name;
  std::optional<Quantization> quant; ///< Set when the producer declares one.
  std::string layout; ///< Logical axis order (canonical CHW/HWC), not physical storage.
};

/// How the Node publishes one checked kernel output.
struct PublishedOutput {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> stride_bytes; ///< Empty for dense publication.
  std::string layout;                     ///< Logical layout token (for example CHW or NHWC).
  /// The checked output is MLA-tiled; publication needs an explicit physical view.
  bool tiled = false;
  /// The quantization of an INT8 output, when the request determines it.
  std::optional<Quantization> quant;
};

/// The complete named request a Node forwards to `check_kernel`.
struct KernelRequestPlan {
  std::string operation;
  rt::Target target = rt::Target::A65;
  std::vector<rt::TensorSpec> inputs, outputs;
  std::vector<rt::Parameter> parameters;
  std::vector<PublishedOutput> published; ///< One per output, same order.
};

/// Options that cannot form the kernel's request (Graph::build: misconfig.kernel_request), as
/// opposed to upstream tensors the Node cannot accept (misconfig.pipeline_shape).
struct KernelRequestError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

/// The format in a plan's first eight bytes (little-endian u32 "BVPL" 0x4C505642, then version
/// 1 or 2); nullopt otherwise, leaving the plan to the kernel.
std::optional<SimaBEVPoolPlanFormat>
bev_pool_plan_header_format(std::span<const std::uint8_t> prefix);

/// The declared format, or for Auto the plan's own, else V2. Throws KernelRequestError naming
/// both when they differ; `plan_format_source` (e.g. "the plan header records format") leads.
SimaBEVPoolPlanFormat resolve_bev_pool_plan_format(SimaBEVPoolPlanFormat declared,
                                                   std::optional<SimaBEVPoolPlanFormat> plan,
                                                   const std::string& plan_format_source);

// Each builder throws std::invalid_argument, prefixed with the Node kind, when
// the upstream tensors cannot form the operation's request (KernelRequestError
// when the options cannot).
KernelRequestPlan voxelize_request(const SimaVoxelizeOptions&, std::span<const TensorFact>);
KernelRequestPlan pillar_scatter_request(const SimaPillarScatterOptions&,
                                         std::span<const TensorFact>);
KernelRequestPlan bev_pool_plan_request(const SimaBEVPoolPlanOptions&, std::span<const TensorFact>);
/// The part of bev_pool_plan_request that needs no tensors, so Graph::build can refuse it before
/// any segment is prepared: throws KernelRequestError (V2 without context_channels).
void require_plan_request_options(const SimaBEVPoolPlanOptions&);
/// `plan_format` must already be resolved to V1 or V2 (resolve_bev_pool_plan_format).
KernelRequestPlan bev_pool_request(const SimaBEVPoolOptions&, std::span<const TensorFact>);
KernelRequestPlan centerhead_decode_request(const SimaCenterHeadDecodeOptions&,
                                            std::span<const TensorFact>);
/// One `[h,w,C]` or `[N,h,w,C]` score tensor -> one dense class map `[H,W]` or `[N,H,W]`.
KernelRequestPlan resize_argmax_request(const ResizeArgMaxOptions&, std::span<const TensorFact>);

/// Worst-case plan bytes for `cameras` cameras, from the kernels' published plan layouts.
std::uint64_t bev_pool_plan_capacity_bytes(const SimaBEVPoolPlanOptions&, std::int64_t cameras);

// Option checks shared by the Node constructors (structural fields only).
void validate(const SimaVoxelizeOptions&);
void validate(const SimaPillarScatterOptions&);
void validate(const SimaBEVPoolPlanOptions&);
void validate(const SimaBEVPoolOptions&);
void validate(const SimaCenterHeadDecodeOptions&);
void validate(const ResizeArgMaxOptions&);

rt::Target kernel_target(SimaKernelTarget);
const char* rounding_name(SimaQuantRounding);
std::size_t scalar_bytes(rt::DType);
/// Positive dense extent, checked before multiplication against Core's signed
/// shape/byte-stride range. Provider-specific capacity limits remain in Kernels.
std::uint64_t checked_tensor_bytes(std::span<const std::int64_t>, rt::DType, const char* node);
/// Core's dtype token ("INT8", "FP32", ...) for a kernel dtype.
std::string dtype_token(rt::DType);
/// Inverse of `dtype_token`; throws on an unsupported token.
rt::DType dtype_from_token(const std::string& token, const char* node);

} // namespace simaai::neat::nodes_internal::kernel_requests
