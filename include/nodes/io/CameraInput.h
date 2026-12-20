/**
 * @file
 * @ingroup nodes_io
 * @brief MIPI/libcamera camera source node wrapper.
 */
#pragma once

#include "builder/Node.h"
#include "builder/OutputSpec.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {

/**
 * @brief Options for CameraInput, a live libcamera/MIPI source.
 *
 * The public contract is deliberately camera/frame oriented. libcamerasrc keeps
 * its own capture buffers; Neat's private camera bridge forwards each frame's
 * DMA-BUF downstream without copying; Neat's EV74 admission check accepts CMA
 * and the camera's contiguous capture buffers. When fallback is enabled, a
 * frame the bridge cannot forward as one DMA-BUF is copied into a CMA DMA-BUF
 * instead. Users do not expose an OsToSima node.
 */
struct CameraInputOptions {
  // Optional libcamera camera-name, e.g. "imx477 5-001a" from `cam -l`.
  // Leave unset to let libcamera select its default camera.
  std::optional<std::string> camera_name;

  std::uint32_t width = 1920;
  std::uint32_t height = 1080;
  std::uint32_t framerate_num = 30;
  std::uint32_t framerate_den = 1;
  std::string format = "NV12";

  // Name used by downstream CVU/MLA configs through GstSimaMeta.
  std::string buffer_name = "camera";

  // Insert a small live-source queue by default to avoid unbounded camera backpressure.
  bool insert_queue = true;
  bool leaky_queue = true;
  std::uint32_t queue_depth = 2;

  // False (default): strict zero-copy. The bridge forwards the camera's DMA-BUF
  // and fails on any frame it would have to copy.
  // True: permit Neat's private bridge to copy such frames into a CMA DMA-BUF.
  // This is an explicit compatibility escape hatch for camera stacks that do
  // not deliver each frame as one DMA-BUF.
  bool allow_cpu_fallback = false;

  // ── Camera controls ───────────────────────────────────────────────────────
  // Unset (default) adds no setting. A set value goes unchanged to libcamerasrc when the graph
  // starts; it cannot be changed or read back while the graph runs. The camera may ignore it.

  std::optional<bool> auto_exposure = std::nullopt;      ///< libcamerasrc `ae-enable`.
  std::optional<bool> auto_white_balance = std::nullopt; ///< libcamerasrc `awb-enable`.
  /// Exposure time in microseconds, positive (libcamerasrc `exposure-time`). Requires
  /// auto_exposure = false.
  std::optional<std::int32_t> exposure_time_us = std::nullopt;
  /// Analogue gain, at least 1 (libcamerasrc `analogue-gain`). Requires auto_exposure = false.
  /// The camera may round or limit it. Do not assume that 2 doubles the signal on Platform 3.0.1.
  /// Gain behavior was measured only on Platform 3.1.0 and is unverified on Platform 3.0.1.
  std::optional<float> analogue_gain = std::nullopt;
  /// Digital gain, at least 1, the minimum the Modalix camera reports (libcamerasrc
  /// `digital-gain`). Requires auto_exposure = false. A sensor without digital gain may ignore it.
  /// Gain behavior was measured only on Platform 3.1.0 and is unverified on Platform 3.0.1.
  std::optional<float> digital_gain = std::nullopt;
  /// Red (first) and blue (second) gains, nonnegative (libcamerasrc `colour-gains`); a Modalix
  /// camera reports 0 to 4095 with a default of 256. Requires auto_white_balance = false.
  /// Gain behavior was measured only on Platform 3.1.0 and is unverified on Platform 3.0.1.
  std::optional<std::pair<float, float>> color_gains = std::nullopt;
};

class CameraInput final : public Node, public OutputSpecProvider {
public:
  explicit CameraInput(CameraInputOptions opt = {});

  std::string kind() const override {
    return "CameraInput";
  }
  std::string user_label() const override;
  InputRole input_role() const override {
    return InputRole::Source;
  }
  bool is_live_source() const override {
    return true;
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  MemoryContract memory_contract() const override {
    return MemoryContract::PreferDeviceZeroCopy;
  }

  std::string buffer_name_hint(int node_index) const override;
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;

  const CameraInputOptions& options() const {
    return opt_;
  }
  std::string caps_string() const;

private:
  CameraInputOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt = {});

/**
 * @brief Create a camera input with an application-owned capture queue minimum.
 *
 * @param opt Camera format and delivery options.
 * @param capture_buffer_count Minimum number of ISP-output buffers. Zero keeps
 *        the camera pipeline default. Neat's provider supports at most 128.
 */
std::shared_ptr<simaai::neat::Node>
CameraInputWithCaptureBuffers(simaai::neat::CameraInputOptions opt,
                              std::uint32_t capture_buffer_count);
} // namespace simaai::neat::nodes
