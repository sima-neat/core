#pragma once

#include "pipeline/TensorCore.h"

#include <exception>
#include <string>

namespace simaai::neat::genai::internal {

// A robot camera frame as the camera's Preproc chain on the EV74 takes it.
struct CameraFrame {
  int height = 0;
  int width = 0;
  // The EV74 reads the frame where it is. Otherwise its pixels are copied once into the camera's
  // own EV74 buffer.
  bool in_place = false;
};

/// Checks a camera frame from its metadata alone, without mapping it, and tells whether the EV74
/// reads it in place: a dense dma-buf in memory the EV74 reaches. A CPU frame, a strided view or
/// a dma-buf elsewhere (MLA memory, a system heap) is copied.
CameraFrame inspect_camera_frame(const Tensor& image);

/// Copies a frame's pixels into `buffer`, a camera's EV74 buffer of the frame's size, allocated
/// once with the camera's chain: one copy, no allocation.
void copy_camera_frame(const Tensor& image, const Tensor& buffer);

/// The load error for a camera whose Preproc chain could not be built. A refusal by the EV74
/// target, or an EV74 execution failure the runtime lays on the firmware, names the firmware to
/// install; any other failure keeps its own message.
std::string camera_chain_error(const std::string& camera, const std::exception& error);

} // namespace simaai::neat::genai::internal
