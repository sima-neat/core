#include "nodes/sima/FixedRemap.h"

#include "nodes/sima/internal/KernelNodeDescription.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include <array>
#include <utility>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
constexpr std::array<const char*, 3> kInputs{"image", "map1", "map2"};
constexpr std::array<const char*, 1> kOutputs{"remapped"};
} // namespace

FixedRemap::FixedRemap(FixedRemapOptions opt) : opt_(std::move(opt)) {
  kr::validate(opt_);
}

std::string FixedRemap::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "fixed_remap", "FixedRemap");
}

std::vector<std::string> FixedRemap::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "fixed_remap")};
}

OutputSpec FixedRemap::output_spec(const OutputSpec& input) const {
  return kr::kernel_output_spec(input, "FIXED_REMAP");
}

NodeContractDefinition FixedRemap::contract_definition() const {
  return kr::kernel_contract_definition(kind(), kInputs, kOutputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> FixedRemap(FixedRemapOptions opt) {
  return std::make_shared<simaai::neat::FixedRemap>(std::move(opt));
}
} // namespace simaai::neat::nodes
