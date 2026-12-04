#include "nodes/sima/SimaRemap.h"

#include "nodes/sima/internal/KernelNodeDescription.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include <utility>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
} // namespace

SimaRemap::SimaRemap(SimaRemapOptions opt) : opt_(std::move(opt)) {
  kr::validate(opt_);
}

std::string SimaRemap::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "remap", "SimaRemap");
}

std::vector<std::string> SimaRemap::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "remap")};
}

OutputSpec SimaRemap::output_spec(const OutputSpec& input) const {
  OutputSpec out;
  out.media_type = "application/vnd.simaai.tensor";
  out.format = "REMAP";
  out.memory = input.memory;
  out.certainty = SpecCertainty::Hint;
  out.note = "neatkernelrunner";
  return out;
}

// Describes the NV12 ports; a Gray graph compiles image, grid -> image.
NodeContractDefinition SimaRemap::contract_definition() const {
  const auto ports = kr::remap_ports(true);
  return kr::kernel_contract_definition(kind(), ports.inputs, ports.outputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> SimaRemap(SimaRemapOptions opt) {
  return std::make_shared<simaai::neat::SimaRemap>(std::move(opt));
}
} // namespace simaai::neat::nodes
