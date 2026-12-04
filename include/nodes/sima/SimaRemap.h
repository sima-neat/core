/**
 * @file
 * @ingroup nodes_sima
 * @brief `SimaRemap` Node — warp a Gray or NV12 image through a per-frame coordinate grid.
 *
 * Runs the kernels-library `remap` operation on the EV74 or the A65. Typical uses are video
 * stabilization, rolling-shutter correction, lens undistortion and crop/zoom/rotation, where
 * the application computes a new map for every frame. Both targets return the same bytes.
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"
#include "nodes/sima/SimaKernelTypes.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/// Source sampling of `SimaRemap`.
enum class SimaRemapInterpolation {
  Bilinear, ///< Bilinear blend with 1/128-pixel weights (default).
  Nearest,  ///< Nearest source pixel.
};

/// Source taps outside the image.
enum class SimaRemapBorder {
  Constant,  ///< Read `fill` (default).
  Replicate, ///< Clamp to the nearest edge pixel.
};

/**
 * @brief Construction options for a `SimaRemap` Node.
 *
 * The input Sample holds, in order, UINT8 image planes and one FP32 grid. An optional leading
 * batch axis `N` must be the same on every tensor:
 * - NV12: `y` `[H,W,1]`, `uv` `[H/2,W/2,2]` (interleaved U, V) and `grid` `[Gy,Gx,2]`;
 * - Gray: `image` `[H,W,1]` and `grid` `[Gy,Gx,2]`.
 *
 * The number of tensors selects the format. A tensor with a route name must use its port name.
 * The output Sample holds `y` `[Ho,Wo,1]` and `uv` `[Ho/2,Wo/2,2]`, or `image` `[Ho,Wo,1]`,
 * UINT8. Every tensor is dense; strided, MLA-tiled, quantized or channels-first tensors are
 * rejected when the graph is built.
 *
 * The grid holds absolute source `(x, y)` coordinates in luma pixels. Grid point `(i, j)`
 * sits at destination pixel `((i + 0.5) * Wo / Gx - 0.5, (j + 0.5) * Ho / Gy - 0.5)`, and
 * coordinates between grid points are interpolated bilinearly. So a dense grid (`Gx = Wo`,
 * `Gy = Ho`) is a classic remap, and a coarse grid such as `Wo/4 x Ho/4` or 16 x 9 is a mesh.
 * UV is sampled at the chroma position of the same coordinates, `(c - 0.5) * 0.5`. A NaN or
 * infinite coordinate, or one beyond `2^20` in its own plane, produces `fill` for the pixel.
 *
 * Grid values may change on every submission without rebuilding the graph; tensor shapes and
 * dtypes stay fixed for a prepared Run. The kernels library admits `1 <= H, W, Ho, Wo <=
 * 4096` (even for NV12), `1 <= Gx <= Wo` and `1 <= Gy <= Ho`, and reports a violation when the
 * graph is built.
 *
 * @ingroup nodes_sima
 */
struct SimaRemapOptions {
  int output_width = 0;  ///< Output width `Wo`; 0 keeps the source width.
  int output_height = 0; ///< Output height `Ho`; 0 keeps the source height.
  SimaRemapInterpolation interpolation = SimaRemapInterpolation::Bilinear; ///< Source sampling.
  SimaRemapBorder border = SimaRemapBorder::Constant; ///< Taps outside the source.
  /// Value of a `Constant` tap outside the image and of an invalid coordinate: Y (or Gray), U,
  /// V. The default is black for full-range NV12.
  std::array<std::uint8_t, 3> fill{0, 128, 128};
  /// Execution target; no fallback.
  SimaKernelTarget target = SimaKernelTarget::EV74;
};

/**
 * @brief Kernel Node that warps a Gray or NV12 image through a coordinate grid.
 *
 * @ingroup nodes_sima
 */
class SimaRemap final : public Node, public OutputSpecProvider, public NodeContractProvider {
public:
  /// Construct with `SimaRemapOptions`; throws `std::invalid_argument` on a negative size or an
  /// unknown interpolation, border or target.
  explicit SimaRemap(SimaRemapOptions opt = {});

  /// Type label for this Node kind.
  std::string kind() const override {
    return "SimaRemap";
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
  const SimaRemapOptions& options() const {
    return opt_;
  }

private:
  SimaRemapOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a `SimaRemap` Node.
std::shared_ptr<simaai::neat::Node> SimaRemap(SimaRemapOptions opt = {});
} // namespace simaai::neat::nodes
