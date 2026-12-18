#include "pipeline/internal/sima/BevPoolPlanFormat.h"

#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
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
  // A plan is UInt8 bytes; any other tensor is left to the kernel's contract, never mapped here.
  if (prefix.dtype != TensorDType::UInt8 || prefix.shape.size() != 1 ||
      prefix.shape[0] < header_bytes)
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
// The formats of the SimaBEVPoolPlan Nodes that reach `pool` through Input/Output endpoints and
// Queues only, which forward the plan unchanged.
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
      else if (dynamic_cast<const Input*>(node) || dynamic_cast<const Output*>(node) ||
               dynamic_cast<const Queue*>(node))
        pending.push_back(from);
    }
  }
  return formats;
}

// Whether `pool` reads the graph's only root Input unchanged: one source at each step, through
// Input/Output endpoints and Queues only, which forward the payload as is. A fan-out of that
// Input still hands the pool its build input.
bool reads_the_build_input(const std::vector<std::shared_ptr<Node>>& vertices,
                           std::span<const std::pair<std::size_t, std::size_t>> edges,
                           std::size_t pool) {
  const auto sources = [&](std::size_t to) {
    std::vector<std::size_t> from;
    for (const auto& [edge_from, edge_to] : edges)
      if (edge_to == to && std::find(from.begin(), from.end(), edge_from) == from.end())
        from.push_back(edge_from);
    return from;
  };
  const auto is_input = [&](std::size_t vertex) {
    return dynamic_cast<const Input*>(vertices[vertex].get()) != nullptr;
  };
  std::size_t roots = 0;
  for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex)
    roots += is_input(vertex) && sources(vertex).empty();
  if (roots != 1)
    return false;
  std::size_t at = pool;
  for (std::size_t step = 0; step < vertices.size(); ++step) {
    const auto from = sources(at);
    if (from.size() != 1 || from.front() >= vertices.size())
      return false;
    at = from.front();
    if (is_input(at) && sources(at).empty())
      return true;
    const Node* node = vertices[at].get();
    if (!is_input(at) && !dynamic_cast<const Output*>(node) && !dynamic_cast<const Queue*>(node))
      return false;
  }
  return false;
}
} // namespace

void resolve_connected_bev_pool_plan_formats(
    std::vector<std::shared_ptr<Node>>& vertices, std::vector<std::shared_ptr<Node>>& linear_nodes,
    std::span<const std::pair<std::size_t, std::size_t>> edges, bool seedless_build,
    const Sample* build_input) {
  for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex) {
    const auto* pool = dynamic_cast<const SimaBEVPool*>(vertices[vertex].get());
    if (!pool)
      continue;
    auto formats = connected_plan_formats(vertices, edges, vertex);
    std::sort(formats.begin(), formats.end());
    formats.erase(std::unique(formats.begin(), formats.end()), formats.end());
    // A pool behind a fan-out of the seeded Input is prepared at its first push, so its plan
    // header is checked here, against the build's own inputs.
    const bool seeded =
        formats.empty() && build_input && reads_the_build_input(vertices, edges, vertex);
    // A seedless build has no plan to read, so Auto means V2 now: the Run prepares the pool
    // from its first push, and that frame must not choose the format.
    if (formats.empty() && !seeded && !seedless_build)
      continue;
    const std::string label =
        pool->user_label().empty() ? "graph vertex " + std::to_string(vertex) : pool->user_label();
    const auto refuse = [&](const std::string& reason) {
      error_util::throw_session_error(
          error_codes::kKernelRequest, "SimaBEVPool (" + label + "): " + reason, {},
          seeded ? "Pass Graph::build a plan in the pool's plan_format, or leave plan_format Auto."
                 : "Choose one plan format on SimaBEVPoolPlan and leave SimaBEVPool's plan_format "
                   "Auto.");
    };
    // A pool is prepared for one format, so every connected producer must agree.
    if (formats.size() > 1)
      refuse("the connected SimaBEVPoolPlan Nodes have formats V1 and V2; a pool reads one format");
    auto options = pool->options();
    try {
      options.plan_format =
          seeded ? prepared_bev_pool_plan_format(options, build_input)
                 : kr::resolve_bev_pool_plan_format(
                       options.plan_format,
                       formats.empty() ? std::nullopt
                                       : std::optional<SimaBEVPoolPlanFormat>(formats.front()),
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

bool has_bev_pool_nodes(const std::vector<std::shared_ptr<Node>>& vertices) {
  return std::any_of(vertices.begin(), vertices.end(), [](const std::shared_ptr<Node>& node) {
    return dynamic_cast<const SimaBEVPool*>(node.get()) ||
           dynamic_cast<const SimaBEVPoolPlan*>(node.get());
  });
}

void require_bev_pool_plan_request_options(const std::vector<std::shared_ptr<Node>>& vertices) {
  for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex) {
    const auto* plan = dynamic_cast<const SimaBEVPoolPlan*>(vertices[vertex].get());
    if (!plan)
      continue;
    try {
      kr::require_plan_request_options(plan->options());
    } catch (const kr::KernelRequestError& error) {
      // Name the Node as the pool refusals do: "SimaBEVPoolPlan (label): reason".
      const std::string label = plan->user_label().empty()
                                    ? "graph vertex " + std::to_string(vertex)
                                    : plan->user_label();
      std::string reason = error.what();
      constexpr std::string_view prefix = "SimaBEVPoolPlan: ";
      if (reason.rfind(prefix, 0) == 0)
        reason.erase(0, prefix.size());
      error_util::throw_session_error(
          error_codes::kKernelRequest, "SimaBEVPoolPlan (" + label + "): " + reason, {},
          "Set SimaBEVPoolPlanOptions.context_channels to the context channel count of the "
          "SimaBEVPool that reads the plan, or set format = V1.");
    }
  }
}

} // namespace simaai::neat::pipeline_internal::sima
