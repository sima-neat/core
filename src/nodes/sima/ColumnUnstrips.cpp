#include "nodes/sima/ColumnUnstrips.h"

#include "nodes/sima/internal/KernelNodeDescription.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include <array>
#include <utility>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
constexpr std::array<const char*, 1> kInputs{"strips"};
constexpr std::array<const char*, 1> kOutputs{"image"};
} // namespace

ColumnUnstrips::ColumnUnstrips(ColumnUnstripsOptions opt) : opt_(std::move(opt)) {
  kr::validate(opt_);
}

std::string ColumnUnstrips::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "column_unstrips", "ColumnUnstrips");
}

std::vector<std::string> ColumnUnstrips::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "column_unstrips")};
}

OutputSpec ColumnUnstrips::output_spec(const OutputSpec& input) const {
  return kr::kernel_output_spec(input, "COLUMN_UNSTRIPS");
}

NodeContractDefinition ColumnUnstrips::contract_definition() const {
  return kr::kernel_contract_definition(kind(), kInputs, kOutputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> ColumnUnstrips(ColumnUnstripsOptions opt) {
  return std::make_shared<simaai::neat::ColumnUnstrips>(std::move(opt));
}
} // namespace simaai::neat::nodes
