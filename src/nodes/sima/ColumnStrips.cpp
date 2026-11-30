#include "nodes/sima/ColumnStrips.h"

#include "nodes/sima/internal/KernelNodeDescription.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include <array>
#include <utility>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
constexpr std::array<const char*, 1> kInputs{"image"};
constexpr std::array<const char*, 1> kOutputs{"strips"};
} // namespace

ColumnStrips::ColumnStrips(ColumnStripsOptions opt) : opt_(std::move(opt)) {
  kr::validate(opt_);
}

std::string ColumnStrips::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "column_strips", "ColumnStrips");
}

std::vector<std::string> ColumnStrips::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "column_strips")};
}

OutputSpec ColumnStrips::output_spec(const OutputSpec& input) const {
  return kr::kernel_output_spec(input, "COLUMN_STRIPS");
}

NodeContractDefinition ColumnStrips::contract_definition() const {
  return kr::kernel_contract_definition(kind(), kInputs, kOutputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> ColumnStrips(ColumnStripsOptions opt) {
  return std::make_shared<simaai::neat::ColumnStrips>(std::move(opt));
}
} // namespace simaai::neat::nodes
