#pragma once
// The plan format a SimaBEVPool is prepared for: its declared plan_format, or for Auto the format
// of the plan it is known to read at Graph::build, else V2 (core#1528).
#include "nodes/sima/SimaBEVPool.h"
#include "pipeline/GraphOptions.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace simaai::neat::pipeline_internal::sima {

/// The format recorded by a plan in a segment's build input (one read-only map of eight
/// bytes); nullopt when there is none, it cannot be mapped, or the header is unrecognised.
std::optional<SimaBEVPoolPlanFormat> ingress_bev_pool_plan_format(const Sample& ingress);

/// The format to prepare: resolve_bev_pool_plan_format against the ingress plan's header.
/// Throws kernel_requests::KernelRequestError naming inputs[2], the expected and the received
/// format when an explicit format contradicts it.
SimaBEVPoolPlanFormat prepared_bev_pool_plan_format(const SimaBEVPoolOptions& options,
                                                    const Sample* ingress);

/// Resolves each SimaBEVPool fed by SimaBEVPoolPlan Nodes through endpoints (graphs::Combine)
/// to their format; throws misconfig.kernel_request on a conflict. `edges` are vertex indices.
/// With `seedless_build` (Graph::build(RunOptions)), an Auto pool without such a producer is
/// resolved to V2, so the Run's first push cannot choose its format.
void resolve_connected_bev_pool_plan_formats(
    std::vector<std::shared_ptr<Node>>& vertices, std::vector<std::shared_ptr<Node>>& linear_nodes,
    std::span<const std::pair<std::size_t, std::size_t>> edges, bool seedless_build = false);

} // namespace simaai::neat::pipeline_internal::sima
