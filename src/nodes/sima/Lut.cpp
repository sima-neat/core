#include "nodes/sima/Lut.h"

#include "nodes/sima/internal/KernelNodeDescription.h"

#include <array>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
constexpr std::array<const char*, 2> kInputs{"image", "table"};
constexpr std::array<const char*, 1> kOutputs{"mapped"};
} // namespace

std::string Lut::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "lut", "Lut");
}

std::vector<std::string> Lut::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "lut")};
}

OutputSpec Lut::output_spec(const OutputSpec& input) const {
  return kr::kernel_output_spec(input, "LUT");
}

NodeContractDefinition Lut::contract_definition() const {
  return kr::kernel_contract_definition(kind(), kInputs, kOutputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> Lut() {
  return std::make_shared<simaai::neat::Lut>();
}
} // namespace simaai::neat::nodes
