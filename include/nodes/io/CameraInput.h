/**
 * @file
 * @ingroup nodes_io
 * @brief Live camera source node: a MIPI (libcamera) camera, or a USB (UVC) camera.
 */
#pragma once

#include "builder/Node.h"
#include "builder/OutputSpec.h"
#include "nodes/io/UsbCameraInput.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace simaai::neat {

/// The bus of the camera that CameraInput opens.
enum class CameraTransport : std::uint8_t {
  MIPI, ///< A libcamera camera on the board's MIPI ports (the default).
  USB,  ///< A UVC camera, named by its stable ID from usb_camera_ids(). Dataflow backend only.
};

/**
 * @brief Options for CameraInput, a live camera source.
 *
 * `transport` selects the camera's bus. A field that applies to one bus only is refused,
 * by name, when it is set for the other.
 *
 * The public contract is deliberately camera/frame oriented. libcamerasrc keeps
 * its own capture buffers; Neat's private camera bridge forwards each frame's
 * DMA-BUF downstream without copying; Neat's EV74 admission check accepts CMA
 * and the camera's contiguous capture buffers. When fallback is enabled, a
 * frame the bridge cannot forward as one DMA-BUF is copied into a CMA DMA-BUF
 * instead. Users do not expose an OsToSima node.
 *
 * A USB camera (CameraTransport::USB) captures into device memory and never copies. Its options
 * are checked when the node is created; the camera itself is found and opened when the Graph is
 * built, so a saved Graph finds it again by its ID. Use camera_info() to check a camera and to
 * read what it sends before building.
 */
struct CameraInputOptions {
  // MIPI: optional libcamera camera-name, e.g. "imx477 5-001a" from `cam -l`; leave unset to let
  // libcamera select its default camera.
  // USB: required, one of usb_camera_ids(). A USB camera has no default.
  std::optional<std::string> camera_name;

  // MIPI: the requested size and rate. USB: an exact mode the camera lists, all nonzero.
  std::uint32_t width = 1920;
  std::uint32_t height = 1080;
  std::uint32_t framerate_num = 30;
  std::uint32_t framerate_den = 1;

  // What the node outputs.
  // MIPI: a raw format such as "NV12".
  // USB, any case: "NV12" or "NV16": the camera's JPEG frames decoded by the hardware decoder.
  //      Which one the camera's JPEGs decode to is camera_info().decoded_format; most webcams send
  //      4:2:2 JPEGs, which decode to "NV16", and a Graph build refuses the other value.
  //    "MJPEG": the camera's JPEG frames as it sends them, to an Output, to a SimaDecode of type
  //      MJPEG for decoded frames, or to both.
  //    "YUYV": packed 4:2:2 frames as the camera sends them, to an Output or to a Model. On the
  //      Dataflow backend the Model's own preprocess takes the camera's colour; on GStreamer pass
  //      camera_info().color to PreprocOptions::input_color. YUYV requires an even width.
  std::string format = "NV12";

  // Name used by downstream CVU/MLA configs through GstSimaMeta.
  std::string buffer_name = "camera";

  // Insert a small live-source queue by default to avoid unbounded camera backpressure.
  // USB: queue_depth is at most 58.
  bool insert_queue = true;
  bool leaky_queue = true;
  std::uint32_t queue_depth = 2;

  // False (default): strict zero-copy. The bridge forwards the camera's DMA-BUF
  // and fails on any frame it would have to copy.
  // True: permit Neat's private bridge to copy such frames into a CMA DMA-BUF.
  // This is an explicit compatibility escape hatch for camera stacks that do
  // not deliver each frame as one DMA-BUF.
  // MIPI only: a USB camera never copies, and true is refused for it.
  bool allow_cpu_fallback = false;

  // The camera's bus; MIPI by default.
  CameraTransport transport = CameraTransport::MIPI;
};

/// A USB camera as CameraInput opens it: what camera_info() found.
using CameraInfo = UsbCameraInfo;

/**
 * @brief Check the USB camera that `opt` names, and read what it sends.
 *
 * Validates `opt` as nodes::CameraInput does, finds the camera by its ID and checks that it lists
 * the mode. For "NV12", "NV16" and "MJPEG" one frame is read: `decoded_format` is the layout the
 * camera's JPEGs decode to (set `format` to it for decoded frames). For "YUYV" the mode is
 * configured without reading a frame, and `row_stride`, `storage_bytes`, `color` and
 * `colorimetry` are recorded: pass `color` to `PreprocOptions::input_color` or
 * `ColorConvertOptions::color`.
 *
 * Pass the result to nodes::CameraInput(opt, info) so that the Graph build does not read a frame
 * from the camera a second time (it still opens the camera, without reading a frame).
 *
 * @throws std::invalid_argument when `opt` is not a USB camera's or is invalid; the message names
 *         the field.
 * @throws std::runtime_error when the camera is not connected (the message lists the connected
 *         IDs), is in use, lacks the mode (the message lists its modes), or sends no decodable
 *         frame.
 */
CameraInfo camera_info(const CameraInputOptions& opt);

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
/**
 * @brief Create a live camera source.
 *
 * For a USB camera the options are checked here and the camera is found when the Graph is built.
 * @throws std::invalid_argument for invalid USB options; the message names the field.
 */
std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt = {});

/**
 * @brief CameraInput for a USB camera that camera_info(opt) already checked.
 *
 * Pass the same `opt` that produced `info`. The Graph build reuses `info`, confirms that
 * `info.device` still belongs to the camera and opens it without reading a frame.
 * @throws std::invalid_argument for invalid options, a MIPI `opt`, or an `info` checked for
 *         another format or mode.
 */
std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt,
                                                const simaai::neat::CameraInfo& info);

/**
 * @brief Create a camera input with an application-owned capture queue minimum.
 *
 * @param opt Camera format and delivery options.
 * @param capture_buffer_count Minimum number of ISP-output buffers. Zero keeps
 *        the camera pipeline default. Neat's provider supports at most 128. MIPI only:
 *        a nonzero count is refused for a USB camera.
 */
std::shared_ptr<simaai::neat::Node>
CameraInputWithCaptureBuffers(simaai::neat::CameraInputOptions opt,
                              std::uint32_t capture_buffer_count);
} // namespace simaai::neat::nodes
