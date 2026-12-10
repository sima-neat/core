#include "genai/internal/CameraPreproc.h"

#include "genai/GenAIInternal.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/SampleUtil.h"

#include <opencv2/core.hpp>

#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace simaai::neat::genai::internal {

CameraFrame inspect_camera_frame(const Tensor& image) {
  validate_genai_rgb_image(image);
  return {static_cast<int>(image.shape[0]), static_cast<int>(image.shape[1]),
          pipeline_internal::tensor_dmabuf_reaches_ev74(image)};
}

void copy_camera_frame(const Tensor& image, const Tensor& buffer) {
  const auto source = map_genai_rgb_image(image);
  const auto bytes = static_cast<std::size_t>(source.mat.rows) * source.mat.cols * 3U;
  if (buffer.shape.size() != 3U || buffer.shape[0] != source.mat.rows ||
      buffer.shape[1] != source.mat.cols || buffer.shape[2] != 3)
    throw std::logic_error("camera buffer does not have the frame's size");
  Mapping target = buffer.map(MapMode::Write);
  if (!target.data || target.size_bytes < bytes)
    throw std::runtime_error("the camera's EV74 buffer cannot be mapped for writing");
  // A strided frame is packed row by row; a dense one is a single block.
  cv::Mat destination(source.mat.rows, source.mat.cols, CV_8UC3, target.data);
  source.mat.copyTo(destination);
}

std::string camera_chain_error(const std::string& camera, const std::exception& error) {
  // The EV74 target refuses a kernel, entry or option that its firmware does not provide.
  const std::string_view refused = error_codes::kKernelUnsupported;
  const auto* neat = dynamic_cast<const NeatError*>(&error);
  const std::string_view what = error.what();
  const bool target_refusal =
      (neat && neat->report().error_code == refused) ||
      (what.size() > refused.size() + 1 && what.front() == '[' &&
       what.substr(1, refused.size()) == refused && what[refused.size() + 1] == ']');
  if (!target_refusal)
    return "Camera " + camera + ": " + std::string(what);
  return "Camera " + camera + ": the EV74 cannot run this Neat release's Preproc kernel (" +
         std::string(what) +
         "). Install and activate the EV74 firmware (simaai-kernels-firmware) of this Neat "
         "release.";
}

} // namespace simaai::neat::genai::internal
