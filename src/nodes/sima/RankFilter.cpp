#include "nodes/sima/RankFilter.h"

#include "nodes/sima/internal/KernelNodeDescription.h"
#include "nodes/sima/internal/LidarBevKernelRequests.h"

#include <array>
#include <utility>

namespace simaai::neat {
namespace {
namespace kr = nodes_internal::kernel_requests;
constexpr std::array<const char*, 1> kInputs{"image"};
constexpr std::array<const char*, 1> kOutputs{"filtered"};
} // namespace

RankFilter::RankFilter(RankFilterOptions opt) : opt_(std::move(opt)) {
  kr::validate(opt_);
}

std::string RankFilter::backend_fragment(int node_index) const {
  return kr::kernel_runner_fragment(node_index, "rank_filter", "RankFilter");
}

std::vector<std::string> RankFilter::element_names(int node_index) const {
  return {kr::kernel_runner_element_name(node_index, "rank_filter")};
}

OutputSpec RankFilter::output_spec(const OutputSpec& input) const {
  OutputSpec out;
  out.media_type = "application/vnd.simaai.tensor";
  out.format = "RANK_FILTER";
  out.memory = input.memory;
  out.certainty = SpecCertainty::Hint;
  out.note = "neatkernelrunner";
  return out;
}

NodeContractDefinition RankFilter::contract_definition() const {
  return kr::kernel_contract_definition(kind(), kInputs, kOutputs);
}

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> RankFilter(RankFilterOptions opt) {
  return std::make_shared<simaai::neat::RankFilter>(std::move(opt));
}
} // namespace simaai::neat::nodes
