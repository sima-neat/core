/**
 * @file
 * @ingroup nodes_sima
 * @brief `FixedRemap` Node — `cv::remap` with OpenCV's fixed-point maps on the EV74.
 *
 * Runs the kernels-library `fixed_remap` operation on the EV74: it resamples UINT8 gray or
 * packed three-channel images through the per-pixel source coordinates `cv::convertMaps` makes
 * (`CV_16SC2` integer coordinates plus `CV_16UC1` fraction indices), bit-exact with
 * `cv::remap`. Lens-distortion correction, perspective warps, rotations and resizes are remaps
 * whose maps the application builds once. There is no A65 implementation and no fallback.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/// How a `FixedRemap` samples the source at a map coordinate.
enum class FixedRemapInterpolation {
  Bilinear, ///< `cv::INTER_LINEAR`: OpenCV's 15-bit weights over the four neighbours.
  Nearest,  ///< `cv::INTER_NEAREST`: the neighbour the 1/32-pixel fraction rounds to.
};

/// What a `FixedRemap` reads for source coordinates outside the image.
enum class FixedRemapBorder {
  Constant,  ///< `cv::BORDER_CONSTANT` with `border_value`.
  Replicate, ///< `cv::BORDER_REPLICATE`: the nearest edge pixel.
};

/**
 * @brief Construction options for a `FixedRemap` Node.
 *
 * The input Sample holds three dense tensors, in order:
 * - `image`: UINT8 `[H,W,C]` or with leading batch axes (rank 3 to 6), `C` = 1 or 3, every
 *   leading coordinate an independent image;
 * - `map1`: INT16 `[Ho,Wo,2]` (one map for every image) or `[N...,Ho,Wo,2]` (one map per
 *   image), the integer source column and row of each output pixel;
 * - `map2`: UINT16 of `map1`'s shape with a trailing 1 instead of 2, the fraction index
 *   (`cv::convertMaps` with `CV_16SC2`; add the trailing axis to its `[Ho,Wo]` map).
 *
 * The output Sample holds one dense UINT8 `remapped` tensor `[N...,Ho,Wo,C]`. `H`, `W`, `Ho` and
 * `Wo` are at most 32767; the EV74 also needs `Wo` at most 16383 and source rows of at most 65535
 * bytes. Other requests are rejected when the graph is built.
 *
 * @ingroup nodes_sima
 */
struct FixedRemapOptions {
  FixedRemapInterpolation interpolation = FixedRemapInterpolation::Bilinear; ///< Sampling.
  FixedRemapBorder border = FixedRemapBorder::Constant; ///< Out-of-image reads.
  std::array<std::uint8_t, 3> border_value{0, 0, 0};    ///< Per channel; gray uses element 0.
};

/**
 * @brief Kernel Node that remaps UINT8 images through OpenCV fixed-point maps on the EV74.
 *
 * @ingroup nodes_sima
 */
class FixedRemap final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Construct with `FixedRemapOptions`; throws `std::invalid_argument` on an unknown
  /// interpolation or border.
  explicit FixedRemap(FixedRemapOptions opt);

  /// Type label for this Node kind.
  std::string kind() const override {
    return "FixedRemap";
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

  /// Structural contract definition for this Node.
  NodeContractDefinition contract_definition() const override;
  /// Prepare the checked kernel request from the upstream tensor contract.
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* error) const override;

  /// Inspect the Node's options.
  const FixedRemapOptions& options() const {
    return opt_;
  }

private:
  FixedRemapOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `FixedRemap` Node.
std::shared_ptr<simaai::neat::Node> FixedRemap(FixedRemapOptions opt = {});
} // namespace simaai::neat::nodes
