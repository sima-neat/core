#pragma once
// The plan format a SimaBEVPool is prepared for: its declared plan_format, or for Auto the format
// of the plan it is known to read at Graph::build (core#1528).
#include "nodes/sima/SimaBEVPool.h"
#include "pipeline/GraphOptions.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace simaai::neat::pipeline_internal::sima {

/// The format recorded by a plan in the build's input tensors (one read-only map of eight
/// bytes); nullopt when there is none, it cannot be mapped, or the header is unrecognised.
std::optional<SimaBEVPoolPlanFormat> ingress_bev_pool_plan_format(const Sample& ingress);

/// The format to prepare: resolve_bev_pool_plan_format against the ingress plan's header.
/// Throws kernel_requests::KernelRequestError when an explicit format contradicts it.
SimaBEVPoolPlanFormat prepared_bev_pool_plan_format(const SimaBEVPoolOptions& options,
                                                    const Sample* ingress);

/// Gives each SimaBEVPool vertex fed by one SimaBEVPoolPlan, through endpoints and
/// graphs::Combine (`edges` are from/to vertex indices), the producer's format; `linear_nodes`
/// follow the replaced vertex. Throws misconfig.kernel_request when an explicit format conflicts.
void resolve_connected_bev_pool_plan_formats(
    std::vector<std::shared_ptr<Node>>& vertices, std::vector<std::shared_ptr<Node>>& linear_nodes,
    std::span<const std::pair<std::size_t, std::size_t>> edges);

} // namespace simaai::neat::pipeline_internal::sima
