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
  const auto* neat = dynamic_cast<const NeatError*>(&error);
  const std::string_view what = error.what();
  const auto has_code = [&](std::string_view code) {
    return (neat && neat->report().error_code == code) ||
           (what.size() > code.size() + 1 && what.front() == '[' &&
            what.substr(1, code.size()) == code && what[code.size() + 1] == ']');
  };
  // The EV74 target refuses a kernel, entry or option that its firmware does not provide. Firmware
  // of another release can instead retire the chain's first EV74 graph with an error while the
  // chain is built; the runtime then names the firmware as the failing field.
  constexpr std::string_view firmware_field = "\nruntime-field: firmware";
  const auto field = what.find(firmware_field);
  const bool firmware_failed =
      has_code(error_codes::kAcceleratorExecutionFailed) && field != std::string_view::npos &&
      (field + firmware_field.size() == what.size() || what[field + firmware_field.size()] == '\n');
  if (!has_code(error_codes::kKernelUnsupported) && !firmware_failed)
    return "Camera " + camera + ": " + std::string(what);
  return "Camera " + camera + ": the EV74 cannot run this Neat release's Preproc kernel (" +
         std::string(what) +
         "). Install and activate the EV74 firmware (simaai-kernels-firmware) of this Neat "
         "release.";
}

} // namespace simaai::neat::genai::internal
