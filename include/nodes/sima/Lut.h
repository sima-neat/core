/**
 * @file
 * @ingroup nodes_sima
 * @brief `Lut` Node — map every byte of a UINT8 tensor through a 256-entry table on the EV74.
 *
 * Runs the kernels-library `lut` operation on the EV74: `out[i] = table[in[i]]`, which is
 * `cv::LUT` with a single-channel table applied to every channel. Tone curves (gamma, contrast,
 * inversion, thresholds) and the last step of histogram equalization are such tables. The table
 * is an input tensor, so it may change with every frame. There is no A65 implementation and no
 * fallback.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief Kernel Node that maps UINT8 tensors through a 256-entry table on the EV74.
 *
 * The input Sample holds two dense UINT8 tensors, in order: `image`, of rank 1 to 6 and any
 * shape (for example `[H,W,C]` with interleaved channels), and `table`, `[256]`. The output
 * Sample holds one dense UINT8 `mapped` tensor of the image's shape. Every byte is mapped
 * through the one table, whatever its axis or channel. Other tensors are rejected when the graph
 * is built.
 *
 * @ingroup nodes_sima
 */
class Lut final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Type label for this Node kind.
  std::string kind() const override {
    return "Lut";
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
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `Lut` Node.
std::shared_ptr<simaai::neat::Node> Lut();
} // namespace simaai::neat::nodes
