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

/// Resolves each SimaBEVPool fed by SimaBEVPoolPlan Nodes through endpoints (graphs::Combine) and
/// Queues to their format; throws misconfig.kernel_request on a conflict. `edges` are vertex
/// indices.
/// Without such a producer, a pool that reads the graph's only root Input through endpoints and
/// Queues is prepared_bev_pool_plan_format against `build_input` (the inputs Graph::build(inputs)
/// received for a connected graph), so a fan-out of that Input cannot defer the check to the
/// first push.
/// With `seedless_build` (Graph::build(RunOptions)), an Auto pool without either is resolved to
/// V2, so the Run's first push cannot choose its format.
void resolve_connected_bev_pool_plan_formats(
    std::vector<std::shared_ptr<Node>>& vertices, std::vector<std::shared_ptr<Node>>& linear_nodes,
    std::span<const std::pair<std::size_t, std::size_t>> edges, bool seedless_build = false,
    const Sample* build_input = nullptr);

/// Refuses SimaBEVPoolPlan options that cannot form a kernel request whatever its tensors
/// (kernel_requests::require_plan_request_options) with misconfig.kernel_request, so a build
/// whose segments are prepared at their first push still fails at Graph::build.
void require_bev_pool_plan_request_options(const std::vector<std::shared_ptr<Node>>& vertices);

/// Whether any vertex is a SimaBEVPool or SimaBEVPoolPlan, so a graph without one skips both
/// passes above.
bool has_bev_pool_nodes(const std::vector<std::shared_ptr<Node>>& vertices);

} // namespace simaai::neat::pipeline_internal::sima
