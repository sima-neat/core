#include "pipeline/internal/sima/BevPoolPlanFormat.h"

#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBEVPoolPlan.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/TensorUtil.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::neat::pipeline_internal::sima {
namespace kr = nodes_internal::kernel_requests;

std::optional<SimaBEVPoolPlanFormat> ingress_bev_pool_plan_format(const Sample& ingress) {
  const auto tensors = tensors_from_sample(ingress, true);
  if (tensors.size() != 3)
    return std::nullopt;
  Tensor prefix = tensors[2];
  constexpr std::int64_t header_bytes = 8;
  if (prefix.shape.size() != 1 || prefix.shape[0] < header_bytes)
    return std::nullopt;
  prefix.shape = {header_bytes};
  std::array<std::uint8_t, header_bytes> bytes{};
  try {
    const Mapping mapping = map_dense_tensor_read(prefix);
    if (!mapping.data || mapping.size_bytes < static_cast<std::size_t>(header_bytes))
      return std::nullopt;
    const auto* data = static_cast<const std::uint8_t*>(mapping.data);
    std::copy(data, data + header_bytes, bytes.begin());
  } catch (const std::exception&) {
    return std::nullopt; // An unmappable plan is checked by the kernel when it runs.
  }
  return kr::bev_pool_plan_header_format(bytes);
}

SimaBEVPoolPlanFormat prepared_bev_pool_plan_format(const SimaBEVPoolOptions& options,
                                                    const Sample* ingress) {
  const auto header = ingress ? ingress_bev_pool_plan_format(*ingress) : std::nullopt;
  const auto declared = options.plan_format;
  // The first push after Graph::build(RunOptions) also arrives here, with Auto already V2.
  if (declared != SimaBEVPoolPlanFormat::Auto && header && *header != declared) {
    const auto name = [](SimaBEVPoolPlanFormat format) {
      return format == SimaBEVPoolPlanFormat::V1 ? std::string("V1") : std::string("V2");
    };
    const std::string want = name(declared), have = name(*header);
    throw kr::KernelRequestError(
        "SimaBEVPool: the plan in inputs[2] has the wrong format: expected " + want +
        ", the format the pool was built for, received " + have +
        "; build the plan with SimaBEVPoolPlanOptions.format = " + want +
        ", or set SimaBEVPoolOptions.plan_format = " + have +
        " (Auto builds for V2 unless Graph::build receives a plan or a connected SimaBEVPoolPlan)");
  }
  // Any conflict was refused above; Auto takes the header's format, or V2 without one.
  return declared == SimaBEVPoolPlanFormat::Auto ? header.value_or(SimaBEVPoolPlanFormat::V2)
                                                 : declared;
}

namespace {
// The formats of the SimaBEVPoolPlan Nodes that reach `pool` through Input/Output endpoints only.
std::vector<SimaBEVPoolPlanFormat>
connected_plan_formats(const std::vector<std::shared_ptr<Node>>& vertices,
                       std::span<const std::pair<std::size_t, std::size_t>> edges,
                       std::size_t pool) {
  std::vector<SimaBEVPoolPlanFormat> formats;
  std::vector<bool> seen(vertices.size(), false);
  std::vector<std::size_t> pending{pool};
  while (!pending.empty()) {
    const auto to = pending.back();
    pending.pop_back();
    for (const auto& [from, edge_to] : edges) {
      if (edge_to != to || from >= vertices.size() || seen[from])
        continue;
      seen[from] = true;
      const Node* node = vertices[from].get();
      if (const auto* plan = dynamic_cast<const SimaBEVPoolPlan*>(node))
        formats.push_back(plan->options().format);
      else if (dynamic_cast<const Input*>(node) || dynamic_cast<const Output*>(node))
        pending.push_back(from);
    }
  }
  return formats;
}
} // namespace

void resolve_connected_bev_pool_plan_formats(
    std::vector<std::shared_ptr<Node>>& vertices, std::vector<std::shared_ptr<Node>>& linear_nodes,
    std::span<const std::pair<std::size_t, std::size_t>> edges, bool seedless_build) {
  for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex) {
    const auto* pool = dynamic_cast<const SimaBEVPool*>(vertices[vertex].get());
    if (!pool)
      continue;
    auto formats = connected_plan_formats(vertices, edges, vertex);
    std::sort(formats.begin(), formats.end());
    formats.erase(std::unique(formats.begin(), formats.end()), formats.end());
    // A seedless build has no plan to read, so Auto means V2 now: the Run prepares the pool
    // from its first push, and that frame must not choose the format.
    if (formats.empty() && !seedless_build)
      continue;
    const std::string label =
        pool->user_label().empty() ? "graph vertex " + std::to_string(vertex) : pool->user_label();
    const auto refuse = [&](const std::string& reason) {
      error_util::throw_session_error(
          error_codes::kKernelRequest, "SimaBEVPool (" + label + "): " + reason, {},
          "Choose one plan format on SimaBEVPoolPlan and leave SimaBEVPool's plan_format Auto.");
    };
    // A pool is prepared for one format, so every connected producer must agree.
    if (formats.size() > 1)
      refuse("the connected SimaBEVPoolPlan Nodes have formats V1 and V2; a pool reads one format");
    auto options = pool->options();
    try {
      options.plan_format = kr::resolve_bev_pool_plan_format(
          options.plan_format,
          formats.empty() ? std::nullopt : std::optional<SimaBEVPoolPlanFormat>(formats.front()),
          "the connected SimaBEVPoolPlan has format");
    } catch (const kr::KernelRequestError& error) {
      std::string reason = error.what();
      constexpr std::string_view prefix = "SimaBEVPool: ";
      if (reason.rfind(prefix, 0) == 0)
        reason.erase(0, prefix.size());
      refuse(reason);
    }
    if (options.plan_format == pool->options().plan_format)
      continue;
    // The contract compile checks a readable plan header against this format; an unmappable
    // device plan is left to the kernel. The caller's Node keeps Auto.
    auto resolved = std::make_shared<SimaBEVPool>(options);
    for (auto& node : linear_nodes) {
      if (node.get() == pool)
        node = resolved;
    }
    vertices[vertex] = std::move(resolved);
  }
}

} // namespace simaai::neat::pipeline_internal::sima
