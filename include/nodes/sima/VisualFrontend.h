/**
 * @file
 * @ingroup nodes_sima
 * @brief EV74 visual-frontend processcvu Nodes (`FeatureHistogram`, `GriderFast`,
 *        `TrackDescriptor`, `TrackKLT`, `MetoakDepth`, `MetoakAlignedRgbd`).
 */
#pragma once

#include "builder/Node.h"
#include "builder/NodeContractConfigurable.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief Shared options for EV74 visual-frontend tensor Nodes.
 *
 * The public tensor shape is always logical and batch-aware: grayscale images
 * are `[batch_size, height, width]`.  The implementation may pack the batch for
 * the EV74 graph ABI, but callers should not pre-pack dimensions themselves.
 */
struct VisualFrontendCommonOptions {
  /// Input image width in pixels. Must be positive and within the graph-specific EV envelope.
  int width = 0;
  /// Input image height in pixels. Must be positive and within the graph-specific EV envelope.
  int height = 0;
  /// Number of packed grayscale images in one dispatch. Public tensor shape uses this as `N`.
  int batch_size = 1;
  /// EV graph debug level. Current native visual graphs accept values in `[0,2]`.
  int debug = 0;
  /// Optional processcvu queue/buffer override. `0` keeps the plugin/runtime default.
  int num_buffers = 0;
  /// Optional GStreamer/processcvu element name. Empty means Neat generates a stable name.
  std::string element_name;
};

/**
 * @brief 8-bit grayscale histogram Node options.
 *
 * Public ABI:
 * - input:  `input_name`, UInt8 `[batch_size,height,width]`
 * - output: `output_name`, Int32 `[batch_size,256]`
 */
struct FeatureHistogramOptions : public VisualFrontendCommonOptions {
  /// Input grayscale image tensor name.
  std::string input_name = "input_image";
  /// Output histogram tensor name.
  std::string output_name = "output_hist";

  /// Human-readable, non-throwing summary for logs, diagnostics, and Python `repr`.
  std::string summary() const;
};

/**
 * @brief Grid-distributed FAST feature detector options.
 *
 * `GriderFast` follows the OpenVINS-style `Grider_FAST` naming while using
 * normal Neat/PascalCase spelling.  Feature records are published as Int32
 * `[count, x0, y0, score0, x1, y1, score1, ...]` per batch item.
 *
 * Public ABI:
 * - input:  `input_name`, UInt8 `[batch_size,height,width]`
 * - output: `output_name`, Int32 `[batch_size,1 + max_features*3]`
 */
struct GriderFastOptions : public VisualFrontendCommonOptions {
  /// FAST detector threshold in `[0,255]`.
  int threshold = 30;
  /// Maximum features emitted per batch item.
  int max_features = 500;
  /// Horizontal grid cells for feature distribution.
  int grid_x = 8;
  /// Vertical grid cells for feature distribution.
  int grid_y = 6;
  /// Minimum pixel distance between accepted features. Must be non-negative.
  int min_px_dist = 10;
  /// Input grayscale image tensor name.
  std::string input_name = "input_image";
  /// Output feature-list tensor name.
  std::string output_name = "output_features";

  /// Human-readable, non-throwing summary for logs, diagnostics, and Python `repr`.
  std::string summary() const;
};

/**
 * @brief FAST + BRIEF-style descriptor frontend options.
 *
 * Public ABI:
 * - input:       `input_name`, UInt8 `[batch_size,height,width]`
 * - features:    `features_output_name`, Int32 `[batch_size,1 + max_features*3]`
 * - descriptors: `descriptors_output_name`, Int32 `[batch_size,max_features,8]`
 *
 * The current EV74 graph ABI fixes `descriptor_words == 8`; changing it is an
 * ABI change and is rejected before processcvu dispatch.
 */
struct TrackDescriptorOptions : public VisualFrontendCommonOptions {
  /// FAST detector threshold in `[0,255]`.
  int threshold = 30;
  /// Maximum features/descriptors emitted per batch item.
  int max_features = 500;
  /// Horizontal grid cells for feature distribution.
  int grid_x = 8;
  /// Vertical grid cells for feature distribution.
  int grid_y = 6;
  /// Minimum pixel distance between accepted features. Must be non-negative.
  int min_px_dist = 10;
  /// Descriptor words per feature. Must remain `8` for the current EV74 ABI.
  int descriptor_words = 8;
  /// Input grayscale image tensor name.
  std::string input_name = "input_image";
  /// Output feature-list tensor name.
  std::string features_output_name = "output_features";
  /// Output descriptor tensor name.
  std::string descriptors_output_name = "output_descriptors";

  /// Human-readable, non-throwing summary for logs, diagnostics, and Python `repr`.
  std::string summary() const;
};

/**
 * @brief Pyramidal Lucas-Kanade / KLT tracker options.
 *
 * Public ABI:
 * - inputs:
 *   - `prev_image_name`, UInt8 `[batch_size,height,width]`
 *   - `cur_image_name`, UInt8 `[batch_size,height,width]`
 *   - `input_points_name`, Int32 `[batch_size,num_points,2]`
 * - outputs when `detect_new_features == 0`:
 *   - `output_points_name`, Float32 `[batch_size,num_points,2]`
 *   - `output_status_name`, Int32 `[batch_size,num_points,1]`
 * - outputs when `detect_new_features == 1` additionally include:
 *   - `output_features_name`, Int32 `[batch_size,1 + max_features*3]`
 *
 * When `publish_error` is true, append Float32 `[batch_size,num_points,1]`
 * residuals after the existing outputs. Disabled detection does not allocate a
 * hidden feature output. Status reports solver/geometry validity by default;
 * enable explicit quality thresholds to reject weak or inconsistent matches.
 */
struct TrackKLTOptions {
  /// Input image width in pixels.
  int width = 0;
  /// Input image height in pixels.
  int height = 0;
  /// Number of packed image/point sets in one dispatch. Public tensor shape uses this as `N`.
  int batch_size = 1;
  /// Number of input points tracked per batch item.
  int num_points = 0;
  /// Half-window radius for LK tracking. Must fit the EV74 graph envelope.
  int win_half = 10;
  /// Maximum LK solver iterations per pyramid level. Must be positive.
  int max_iters = 30;
  /// Maximum pyramid level. Must fit the EV74 graph envelope.
  int max_level = 3;
  /// When non-zero, publish detected replacement/new features as a third output.
  int detect_new_features = 0;
  /// FAST threshold used only by the detect-new-features path.
  int fast_threshold = 30;
  /// Maximum detected replacement/new features per batch item.
  int max_features = 500;
  /// Horizontal grid cells for detect-new-features distribution.
  int grid_x = 8;
  /// Vertical grid cells for detect-new-features distribution.
  int grid_y = 6;
  /// Minimum pixel distance for detect-new-features. Must be non-negative.
  int min_px_dist = 10;
  /// EV graph debug level. Current native visual graphs accept values in `[0,2]`.
  int debug = 0;
  /// Optional processcvu queue/buffer override. `0` keeps the plugin/runtime default.
  int num_buffers = 0;
  /// Optional GStreamer/processcvu element name. Empty means Neat generates a stable name.
  std::string element_name;
  /// Previous grayscale image tensor name.
  std::string prev_image_name = "prev_image";
  /// Current grayscale image tensor name.
  std::string cur_image_name = "cur_image";
  /// Input point tensor name.
  std::string input_points_name = "input_points";
  /// Output tracked-point tensor name.
  std::string output_points_name = "output_points";
  /// Output point-status tensor name.
  std::string output_status_name = "output_status";
  /// Optional published feature-list tensor name when `detect_new_features != 0`.
  std::string output_features_name = "output_features";
  /// Append mean absolute photometric residuals at the returned coordinates.
  bool publish_error = false;
  /// Residual output name. Unevaluated residuals are positive infinity.
  std::string output_error_name = "output_error";
  /// Maximum mean absolute UInt8 intensity residual [0,255]; -1 disables filtering.
  float error_threshold = -1.0f;
  /// Minimum texture eigenvalue divided by window area and 255 squared; 0 disables.
  float min_eig_threshold = 0.0f;
  /// Require convergence of the final full-resolution solve, not every coarse level.
  bool require_convergence = false;

  /// Human-readable, non-throwing summary for logs, diagnostics, and Python `repr`.
  std::string summary() const;
};

/**
 * @brief Metoak S315 depth: separated I420, unsigned disparity and calibration
 *        tensors to RGB, metric depth and XYZ, executed on EV74.
 *
 * Batch one; even width 8..2048 and height 8..1536. Ordered inputs:
 * UInt8 Y[H,W], U[H/2,W/2], V[H/2,W/2], UInt16 disparity[H,W],
 * Float32 BF[1], projection[3] = {focal_length, cx, cy}. Disparity scale is 32.
 * Ordered outputs: UInt8 RGB[H,W,3], UInt16 depth[H,W] in millimetres,
 * Float32 XYZ[H,W,3] in metres. Zero disparity produces zero depth and NaN XYZ.
 * Calibration is per-frame input, not a preparation-time constant.
 * Camera capture and raw-frame unpacking remain application responsibilities.
 */
struct MetoakDepthOptions {
  int width = 0;
  int height = 0;
  /// Retained for source compatibility; numerical execution has no debug parameter.
  int debug = 0;
  /// Stage execution depth override; zero uses the normal graph buffer policy.
  int num_buffers = 0;
  std::string element_name;
  /// Canonical port names, retained from the original C++ API.
  std::string y_name = "y_src";
  std::string u_name = "u_src";
  std::string v_name = "v_src";
  std::string disp_name = "disp_src";
  std::string bf_mm_name = "bf_mm_src";
  std::string proj_name = "proj_src";
  std::string rgb_output_name = "rgb_dst";
  std::string depth_output_name = "depth_dst";
  std::string points_output_name = "points_dst";

  std::string summary() const;
};

/**
 * @brief Metoak stereo camera, raw frames to aligned RGB-D on EV74: rectified color of one
 *        eye, metric depth and XYZ on one pinhole model, with optional disparity filtering.
 *
 * Use `MetoakDepth` when color is already rectified I420 of the disparity plane's size.
 * This node instead takes the camera's packed YUV 4:2:2 ISP frame and its disparity plane
 * as captured, rectifies and undistorts one eye, lays the disparity rows out in the output
 * height, and can filter the disparity first.
 *
 * Batch one. Ordered inputs: UInt8 ISP frame `[isp_height,isp_width,2]`, UInt16 disparity
 * `[disp_height,width]`, UInt8 `[208]` holding one `MetoakAlignedRgbdParams`, and the
 * temporal filter's state, UInt8 `[3*disp_height*width]`. Ordered outputs: UInt8 RGB
 * `[out_height,width,3]`, UInt16 depth `[out_height,width]` in millimetres, Float32 XYZ
 * `[out_height,width,3]` in metres, and the next temporal state in the state shape. Zero
 * depth means no data; its XYZ is NaN.
 *
 * Everything that tunes the result is in the parameter tensor and is read on every frame.
 * The temporal state is opaque tensor data: feed `state_dst` of one frame to `state_src` of
 * the next (all zeros is the empty state) and set `temporal_reset` on the first frame.
 * Camera capture, calibration readout and frame pairing remain application
 * responsibilities.
 */
struct MetoakAlignedRgbdOptions {
  /// Width of the whole ISP frame, all eyes side by side. Even, 8..4096.
  int isp_width = 0;
  /// Height of the ISP frame. 8..1536.
  int isp_height = 0;
  /// Width of the disparity plane and of every output. 8..640.
  int width = 0;
  /// Height of the disparity plane. 8..1536.
  int disp_height = 0;
  /// Height of the RGB, depth and XYZ outputs. 8..1536.
  int out_height = 0;
  /// Stage execution depth override; zero uses the normal graph buffer policy.
  int num_buffers = 0;
  std::string element_name;
  /// Canonical port names.
  std::string isp_name = "isp_src";
  std::string disp_name = "disp_src";
  std::string params_name = "params_src";
  std::string state_name = "state_src";
  std::string color_output_name = "color_dst";
  std::string depth_output_name = "depth_dst";
  std::string points_output_name = "points_dst";
  std::string state_output_name = "state_dst";

  std::string summary() const;
};

class FeatureHistogram final : public Node,
                               public OutputSpecProvider,
                               public NodeContractProvider,
                               public NodeContractConfigurable {
public:
  explicit FeatureHistogram(FeatureHistogramOptions opt = {});
  std::string kind() const override {
    return "FeatureHistogram";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const FeatureHistogramOptions& options() const {
    return opt_;
  }

private:
  FeatureHistogramOptions opt_;
};

class GriderFast final : public Node,
                         public OutputSpecProvider,
                         public NodeContractProvider,
                         public NodeContractConfigurable {
public:
  explicit GriderFast(GriderFastOptions opt = {});
  std::string kind() const override {
    return "GriderFast";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const GriderFastOptions& options() const {
    return opt_;
  }

private:
  GriderFastOptions opt_;
};

class TrackDescriptor final : public Node,
                              public OutputSpecProvider,
                              public NodeContractProvider,
                              public NodeContractConfigurable {
public:
  explicit TrackDescriptor(TrackDescriptorOptions opt = {});
  std::string kind() const override {
    return "TrackDescriptor";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const TrackDescriptorOptions& options() const {
    return opt_;
  }

private:
  TrackDescriptorOptions opt_;
};

class TrackKLT final : public Node,
                       public OutputSpecProvider,
                       public NodeContractProvider,
                       public NodeContractConfigurable {
public:
  explicit TrackKLT(TrackKLTOptions opt = {});
  std::string kind() const override {
    return "TrackKLT";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const TrackKLTOptions& options() const {
    return opt_;
  }

private:
  TrackKLTOptions opt_;
};

class MetoakDepth final : public Node,
                          public OutputSpecProvider,
                          public NodeContractProvider,
                          public NodeContractConfigurable {
public:
  explicit MetoakDepth(MetoakDepthOptions opt = {});
  std::string kind() const override {
    return "MetoakDepth";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const MetoakDepthOptions& options() const {
    return opt_;
  }

private:
  MetoakDepthOptions opt_;
};

class MetoakAlignedRgbd final : public Node,
                                public OutputSpecProvider,
                                public NodeContractProvider,
                                public NodeContractConfigurable {
public:
  explicit MetoakAlignedRgbd(MetoakAlignedRgbdOptions opt = {});
  std::string kind() const override {
    return "MetoakAlignedRgbd";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  NodeContractDefinition contract_definition() const override;
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;
  const MetoakAlignedRgbdOptions& options() const {
    return opt_;
  }

private:
  MetoakAlignedRgbdOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> FeatureHistogram(FeatureHistogramOptions opt = {});
std::shared_ptr<simaai::neat::Node> GriderFast(GriderFastOptions opt = {});
std::shared_ptr<simaai::neat::Node> TrackDescriptor(TrackDescriptorOptions opt = {});
std::shared_ptr<simaai::neat::Node> TrackKLT(TrackKLTOptions opt = {});
std::shared_ptr<simaai::neat::Node> MetoakDepth(MetoakDepthOptions opt = {});
std::shared_ptr<simaai::neat::Node> MetoakAlignedRgbd(MetoakAlignedRgbdOptions opt = {});
} // namespace simaai::neat::nodes
