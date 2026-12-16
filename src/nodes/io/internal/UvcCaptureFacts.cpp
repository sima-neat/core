#include "nodes/io/internal/UvcCaptureFacts.h"

#include "nodes/io/internal/UvcMode.h"

#include <linux/videodev2.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace simaai::neat::internal::uvc {
namespace {

int xioctl(int fd, unsigned long request, void* arg) {
  int result = 0;
  do {
    result = ::ioctl(fd, request, arg);
  } while (result == -1 && errno == EINTR);
  return result;
}

} // namespace

CaptureFacts capture_facts(const std::string& id, const std::string& device, std::uint32_t width,
                           std::uint32_t height, bool yuyv, const std::string& sysfs_root) {
  const std::uint32_t pixelformat = yuyv ? V4L2_PIX_FMT_YUYV : V4L2_PIX_FMT_MJPEG;
  const std::string mode = yuyv ? "YUYV" : "MJPEG";
  const auto fail = [&](const std::string& what) {
    return std::runtime_error("CameraInput: USB camera '" + id + "' (" + device + ") " + what);
  };
  // No ioctl reaches a node of another driver (the SoC's ISP nodes): its driver link first.
  std::error_code ec;
  const fs::path driver = fs::canonical(fs::path(sysfs_root) / "class" / "video4linux" /
                                            fs::path(device).filename() / "device" / "driver",
                                        ec);
  if (ec || driver.filename() != "uvcvideo") {
    throw fail("is not a USB camera's node any more; it was unplugged, moved or renumbered");
  }
  const int fd = ::open(device.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    throw fail(std::string("cannot be opened: ") + std::strerror(errno));
  }
  CaptureFacts facts;
  v4l2_capability cap{};
  v4l2_format fmt{};
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  fmt.fmt.pix.width = width;
  fmt.fmt.pix.height = height;
  fmt.fmt.pix.pixelformat = pixelformat;
  fmt.fmt.pix.field = V4L2_FIELD_ANY;
  std::string error;
  if (xioctl(fd, VIDIOC_QUERYCAP, &cap) != 0) {
    error = std::string("refused VIDIOC_QUERYCAP: ") + std::strerror(errno);
  } else if (xioctl(fd, VIDIOC_S_FMT, &fmt) != 0) {
    error = errno == EBUSY ? std::string("is in use by another process")
                           : "rejected " + mode + " format: " + std::strerror(errno);
  } else if (fmt.fmt.pix.width != width || fmt.fmt.pix.height != height ||
             fmt.fmt.pix.pixelformat != pixelformat || fmt.fmt.pix.sizeimage == 0U) {
    error = "adjusted " + mode + " " + std::to_string(width) + "x" + std::to_string(height) +
            " to " + std::to_string(fmt.fmt.pix.width) + "x" + std::to_string(fmt.fmt.pix.height);
  }
  ::close(fd);
  if (!error.empty()) {
    throw fail(error);
  }
  const auto* bus = reinterpret_cast<const char*>(cap.bus_info);
  facts.bus_info.assign(bus, strnlen(bus, sizeof(cap.bus_info)));
  facts.frame_bytes = fmt.fmt.pix.sizeimage;
  facts.row_bytes = fmt.fmt.pix.bytesperline;
  // v4l2src states no colorimetry for a node of no colour space (V4L2_COLORSPACE_DEFAULT).
  if (fmt.fmt.pix.colorspace != V4L2_COLORSPACE_DEFAULT) {
    YuyvColor color = yuyv_color(fmt.fmt.pix);
    if (!color.error) {
      facts.colorimetry = std::move(color.colorimetry);
    }
  }
  return facts;
}

} // namespace simaai::neat::internal::uvc
