#pragma once
// What the Dataflow backend's USB camera source needs of a resolved camera and that the shared
// probe (UvcCamera.h, also the GStreamer node's) does not record: the node's bus, the size of a
// frame in the mode and the mode's colorimetry. Read once at Graph::build, without reading a
// frame; nothing stays open.

#include <cstdint>
#include <string>

namespace simaai::neat::internal::uvc {

struct CaptureFacts {
  std::string bus_info;          ///< VIDIOC_QUERYCAP's bus_info: which camera holds the node
  std::uint32_t frame_bytes = 0; ///< VIDIOC_S_FMT's sizeimage: the most bytes of one frame
  std::uint32_t row_bytes = 0;   ///< VIDIOC_S_FMT's bytesperline (0 for MJPEG)
  /// The mode's colorimetry as GStreamer's v4l2src states it in its caps (the YUYV probe's
  /// mapping of VIDIOC_S_FMT's colour fields); empty when the node states no colour space or one
  /// that mapping does not take.
  std::string colorimetry;
};

/// Checks that `device` (/dev/videoN) is a uvcvideo node by its sysfs driver link before opening
/// it, then opens it, reads its bus with VIDIOC_QUERYCAP, sets the MJPEG mode (`yuyv`: the YUYV
/// mode) `width` x `height` with VIDIOC_S_FMT and closes it. `id` names the camera in the texts.
/// @throws std::runtime_error "CameraInput: USB camera '<id>' ..." when the node is not uvcvideo's,
///         cannot be opened, is in use, or adjusts the mode.
CaptureFacts capture_facts(const std::string& id, const std::string& device, std::uint32_t width,
                           std::uint32_t height, bool yuyv, const std::string& sysfs_root = "/sys");

} // namespace simaai::neat::internal::uvc
