/**
 * @file
 * @ingroup nodes_sima
 * @brief `ColumnStrips` Node — a grayscale frame as overlapping column strips for an MLA filter.
 *
 * Runs the kernels-library `column_strips` operation on the EV74: it pads a UINT8 frame by a halo
 * with OpenCV's `BORDER_REFLECT_101`, cuts it into `n` column strips with that halo on each side
 * and writes them channels last, converted to INT8 or BF16. That is the input of an MLA graph that
 * filters the frame on `n` channels instead of one; `ColumnUnstrips` writes such a graph's output
 * back into an image. There is no A65 implementation and no fallback.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"
#include "nodes/sima/SimaKernelTypes.h"
#include "pipeline/TensorTypes.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief Construction options for a `ColumnStrips` Node.
 *
 * The input Sample holds one dense UINT8 `image` tensor, `[H,W,1]` or with leading batch axes
 * (rank 3 to 6, every outer coordinate an independent image). The output Sample holds one dense
 * `strips` tensor `[outer...,H+2r,W/n+2r,n]` with `n = strips` and `r = halo`: strip `c` holds
 * the reflect-101 padded frame's columns `[c*W/n, c*W/n + W/n + 2r)`, so neighbouring strips
 * share `2r` columns.
 *
 * An INT8 output stores `saturate_int8(round(binary32(pixel * multiplier)) + zero_point)` and
 * carries `Tensor::semantic.quant` with scale `1 / multiplier`. A BF16 output holds the pixel
 * values exactly; `quantization` must then stay the identity.
 *
 * The EV74 implements 16, 32, 48 or 64 strips, a halo of at most 8 and rows of at most 4096
 * pixels; other requests, and a halo not smaller than the frame's height and width, are rejected
 * when the graph is built.
 *
 * @ingroup nodes_sima
 */
struct ColumnStripsOptions {
  int strips = 16; ///< Number of strips `n`, at least 1; the frame width must be a multiple.
  int halo = 0;    ///< Columns and rows `r` added on each side of a strip, at least 0.
  /// Quantization of the pixels on store (INT8 output only).
  SimaKernelQuantization quantization;
  /// Element type of `strips`: `TensorDType::Int8` or `TensorDType::BFloat16`.
  TensorDType output_dtype = TensorDType::Int8;
};

/**
 * @brief Kernel Node that writes UINT8 grayscale frames as overlapping column strips on the EV74.
 *
 * @ingroup nodes_sima
 */
class ColumnStrips final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Construct with `ColumnStripsOptions`; throws `std::invalid_argument` on fewer than one strip,
  /// a negative halo or an output type other than INT8 or BF16.
  explicit ColumnStrips(ColumnStripsOptions opt);

  /// Type label for this Node kind.
  std::string kind() const override {
    return "ColumnStrips";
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
  const ColumnStripsOptions& options() const {
    return opt_;
  }

private:
  ColumnStripsOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `ColumnStrips` Node.
std::shared_ptr<simaai::neat::Node> ColumnStrips(ColumnStripsOptions opt = {});
} // namespace simaai::neat::nodes
