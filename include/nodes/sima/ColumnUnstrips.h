/**
 * @file
 * @ingroup nodes_sima
 * @brief `ColumnUnstrips` Node — an MLA filter's column-strip output back into an image.
 *
 * Runs the kernels-library `column_unstrips` operation on the EV74, the way back from
 * `ColumnStrips`: it writes the `n` strips an MLA filter graph produced, channels last, side by
 * side into one image, dequantized and converted to UINT8 (a filtered image) or FP32 (a response).
 * There is no A65 implementation and no fallback.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"
#include "pipeline/TensorTypes.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief Construction options for a `ColumnUnstrips` Node.
 *
 * The input Sample holds one dense INT8 or BF16 `strips` tensor `[H,w,n]` or with leading batch
 * axes (rank 3 to 6): `n` strips of `w` columns in the channels. The output Sample holds one
 * dense `image` tensor `[outer...,H,n*w,1]` with `image[y][c*w + x] = convert(strips[y][x][c])`.
 *
 * The value of an INT8 element is `(code - zero_point) * scale`, each step rounded to binary32;
 * a BF16 element is its own value, and `scale` and `zero_point` must then stay 1 and 0. A UINT8
 * image rounds the value to the nearest integer (ties to even) and clamps it to `[0, 255]`, NaN
 * to 0, as OpenCV's `saturate_cast<uchar>`; an FP32 image holds the value.
 *
 * The EV74 implements 16, 32, 48 or 64 strips and rows of at most 4096 pixels; other requests,
 * and a non-positive or non-finite scale, are rejected when the graph is built.
 *
 * @ingroup nodes_sima
 */
struct ColumnUnstripsOptions {
  float scale = 1.0f; ///< Dequantization scale of an INT8 input (a multiplier).
  int zero_point = 0; ///< Dequantization zero point of an INT8 input.
  /// Element type of `image`: `TensorDType::UInt8` or `TensorDType::Float32`.
  TensorDType output_dtype = TensorDType::UInt8;
};

/**
 * @brief Kernel Node that writes an MLA filter's column strips back into an image on the EV74.
 *
 * @ingroup nodes_sima
 */
class ColumnUnstrips final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Construct with `ColumnUnstripsOptions`; throws `std::invalid_argument` on an output type
  /// other than UINT8 or FP32.
  explicit ColumnUnstrips(ColumnUnstripsOptions opt);

  /// Type label for this Node kind.
  std::string kind() const override {
    return "ColumnUnstrips";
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
  const ColumnUnstripsOptions& options() const {
    return opt_;
  }

private:
  ColumnUnstripsOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `ColumnUnstrips` Node.
std::shared_ptr<simaai::neat::Node> ColumnUnstrips(ColumnUnstripsOptions opt = {});
} // namespace simaai::neat::nodes
