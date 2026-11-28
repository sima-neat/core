/**
 * @file
 * @ingroup nodes_sima
 * @brief `RankFilter` Node — minimum, maximum or median of a square window on the EV74.
 *
 * Runs the kernels-library `rank_filter` operation on the EV74: erosion, dilation and median
 * blurring of UINT8 grayscale images with a replicated border, bit-exact with OpenCV's
 * `cv::erode`, `cv::dilate` (full rectangular kernel) and `cv::medianBlur`. There is no A65
 * implementation and no fallback.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/// Rank statistic a `RankFilter` takes over each window.
enum class RankFilterMode {
  Min,    ///< Erosion (`cv::erode` with a full rectangular kernel).
  Max,    ///< Dilation (`cv::dilate` with a full rectangular kernel).
  Median, ///< Median (`cv::medianBlur`).
};

/**
 * @brief Construction options for a `RankFilter` Node.
 *
 * The input Sample holds one dense UINT8 `image` tensor, `[H,W,1]` or with leading batch axes
 * (rank 3 to 6, every outer coordinate an independent image). The output Sample holds one dense
 * `image` tensor of the same shape and type. Out-of-image pixels repeat the nearest edge pixel.
 * The EV74 implements Min and Max windows of 3, 5 or 7 and Median windows of 3 or 5, for rows of
 * at most 4096 pixels; other requests are rejected when the graph is built.
 *
 * @ingroup nodes_sima
 */
struct RankFilterOptions {
  RankFilterMode mode = RankFilterMode::Median; ///< Statistic taken over each window.
  int window = 3;                               ///< Side of the square window; odd and at least 3.
};

/**
 * @brief Kernel Node that filters UINT8 grayscale images with a square rank filter on the EV74.
 *
 * @ingroup nodes_sima
 */
class RankFilter final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Construct with `RankFilterOptions`; throws `std::invalid_argument` on an unknown mode or an
  /// even or too small window.
  explicit RankFilter(RankFilterOptions opt);

  /// Type label for this Node kind.
  std::string kind() const override {
    return "RankFilter";
  }
  /// Whether the Node negotiates static or dynamic caps.
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  /// GStreamer fragment this Node emits.
  std::string backend_fragment(int node_index) const override;
  /// Deterministic element names this Node will create.
  std::vector<std::string> element_names(int node_index) const override;
  /// Negotiated downstream caps produced by this Node.
  OutputSpec output_spec(const OutputSpec& input) const override;

  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput&, CompiledNodeContract*,
                             std::string* error) const override;

  /// Inspect the Node's options.
  const RankFilterOptions& options() const {
    return opt_;
  }

private:
  RankFilterOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `RankFilter` Node.
std::shared_ptr<simaai::neat::Node> RankFilter(RankFilterOptions opt = {});
} // namespace simaai::neat::nodes
