#include "pipeline/Graph.h"
#include "nodes/groups/ImageInputGroup.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

#include "asset_utils.h"
#include "test_utils.h"

#include <gst/gst.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

simaai::neat::Graph force_png_graph(const std::filesystem::path& path) {
  simaai::neat::nodes::groups::ImageInputGroupOptions opt;
  opt.path = path.string();
  opt.decoder = simaai::neat::nodes::groups::ImageInputGroupOptions::Decoder::ForcePng;
  opt.imagefreeze_num_buffers = 1;
  opt.fps = 30;
  opt.use_videoscale = true;
  opt.output_caps.width = 64;
  opt.output_caps.height = 64;
  simaai::neat::Graph p;
  p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
  p.add(simaai::neat::nodes::Output());
  return p;
}

int run_frames(simaai::neat::Graph& p) {
  int frames = 0;
  p.set_tensor_callback([&](const simaai::neat::Tensor&) {
    ++frames;
    return true;
  });
  p.run();
  return frames;
}

std::string run_error_code(simaai::neat::Graph& p) {
  try {
    const int frames = run_frames(p);
    return "no error, frames=" + std::to_string(frames);
  } catch (const simaai::neat::NeatError& e) {
    return e.report().error_code;
  }
}

// ForcePng must check the bytes filesrc reads when the graph runs, so a JPEG staged at the path
// after the group is built is refused (#1496).
int run_force_png(const std::string& jpeg_path) {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / ("unit_image_group_force_png_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path png = dir / "image.png";
  require(cv::imwrite(png.string(), cv::imread(jpeg_path)), "failed to write the PNG fixture");

  auto unchanged = force_png_graph(png);
  require(run_frames(unchanged) == 1, "ForcePng on an unchanged PNG should give one frame");

  const fs::path replaced = dir / "replaced.png";
  fs::copy_file(png, replaced);
  auto replaced_graph = force_png_graph(replaced);
  fs::copy_file(jpeg_path, replaced, fs::copy_options::overwrite_existing);
  const std::string replaced_code = run_error_code(replaced_graph);
  require(replaced_code == simaai::neat::error_codes::kDecodeFailed,
          "ForcePng on a PNG replaced by a JPEG should fail with codec.decode_failed, got: " +
              replaced_code);

  const fs::path absent = dir / "absent.png";
  auto absent_graph = force_png_graph(absent);
  fs::copy_file(jpeg_path, absent);
  const std::string absent_code = run_error_code(absent_graph);
  require(absent_code == simaai::neat::error_codes::kDecodeFailed,
          "ForcePng on a JPEG staged at an absent path should fail with codec.decode_failed, "
          "got: " +
              absent_code);

  fs::remove_all(dir);
  std::cout << "[OK] ImageInputGroup ForcePng checks the file it decodes\n";
  return 0;
}

using simaai::neat::DeviceType;
using simaai::neat::FormatTag;
using simaai::neat::Graph;
using simaai::neat::PlaneRole;
using simaai::neat::Tensor;
using simaai::neat::nodes::groups::ImageInputGroup;
using simaai::neat::nodes::groups::ImageInputGroupOptions;
using PixelFormat = simaai::neat::ImageSpec::PixelFormat;

constexpr int kStillFrames = 2;

class ImageFixtureDirectory {
public:
  ImageFixtureDirectory() {
    auto pattern =
        (std::filesystem::temp_directory_path() / "image_group_even_caps_XXXXXX").string();
    const char* dir = ::mkdtemp(pattern.data());
    require(dir != nullptr, "could not create still-image fixture directory");
    path = dir;
  }

  ~ImageFixtureDirectory() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  std::filesystem::path path;
};

void require_scaler(const std::string& launch, const std::string& label, bool before_freeze) {
  const auto scale = launch.find("videoscale name=");
  const auto freeze = launch.find("imagefreeze name=");
  require(scale != std::string::npos && freeze != std::string::npos &&
              launch.find("videoscale name=", scale + 1) == std::string::npos &&
              (scale < freeze) == before_freeze,
          label + ": expected exactly one scaler on the correct side of imagefreeze: " + launch);
}

std::int64_t check_plane(const simaai::neat::Plane& plane, PlaneRole role, int h, int w,
                         std::int64_t min_offset, std::int64_t payload_size,
                         const std::string& label) {
  require(plane.role == role && plane.shape == std::vector<std::int64_t>{h, w},
          label + ": wrong plane role or shape");
  require(plane.strides_bytes.size() == 2 && plane.strides_bytes[0] >= w &&
              plane.strides_bytes[1] == 1,
          label + ": wrong plane strides");
  const auto end = plane.byte_offset + (h - 1) * plane.strides_bytes[0] + w;
  require(plane.byte_offset >= min_offset && end <= payload_size,
          label + ": plane overlaps a previous plane or extends past the payload");
  return end;
}

// Axes that the chroma subsampling of a format requires to be even.
std::pair<bool, bool> even_axes(PixelFormat format) {
  const bool yuv420 = format == PixelFormat::NV12 || format == PixelFormat::I420;
  return {yuv420 || format == PixelFormat::NV16 || format == PixelFormat::YUYV, yuv420};
}

void check_yuv(const Tensor& tensor, std::int64_t payload_size, const std::string& label) {
  const auto h = tensor.height();
  const auto w = tensor.width();
  const auto format = *tensor.image_format();
  const bool nv16 = format == PixelFormat::NV16;
  require(w > 0 && !(w % 2) && h > 0 && (nv16 || !(h % 2)),
          label + ": dimensions are off the chroma grid");
  require(tensor.planes.size() == (format == PixelFormat::I420 ? 3U : 2U),
          label + ": wrong plane count");
  require(tensor.planes[0].byte_offset == 0, label + ": expected luma at payload start");
  const auto y_end = check_plane(tensor.planes[0], PlaneRole::Y, h, w, 0, payload_size, label);
  const auto chroma_h = nv16 ? h : h / 2;
  if (format != PixelFormat::I420) {
    check_plane(tensor.planes[1], PlaneRole::UV, chroma_h, w, y_end, payload_size, label);
    require(nv16 || tensor.map_nv12_read().has_value(), label + ": could not map NV12");
  } else {
    const auto u_end =
        check_plane(tensor.planes[1], PlaneRole::U, chroma_h, w / 2, y_end, payload_size, label);
    check_plane(tensor.planes[2], PlaneRole::V, chroma_h, w / 2, u_end, payload_size, label);
    require(tensor.map_i420_read().has_value(), label + ": could not map I420");
  }
}

// A zero expected axis accepts any size; an odd expected axis that the format requires to be
// even accepts one less or one more.
std::vector<std::uint8_t> check_still(Graph& graph, const std::string& label,
                                      const std::vector<PixelFormat>& formats, int width,
                                      int height, bool check_dsp = false) {
  graph.add(simaai::neat::nodes::Output());
  auto run = graph.build();

  std::vector<std::uint8_t> first_payload;
  for (int i = 0; i <= kStillFrames; ++i) {
    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    const auto status = run.pull(3000, sample, &error);
    if (i == kStillFrames) {
      require(status == simaai::neat::PullStatus::Closed,
              label + ": expected Closed after two frames: " + error.message);
      break;
    }
    require(status == simaai::neat::PullStatus::Ok,
            label + ": expected frame " + std::to_string(i + 1) + ": " + error.message);
    const auto tensors = simaai::neat::tensors_from_sample(sample, true);
    require(tensors.size() == 1, label + ": expected exactly one tensor");
    const auto& tensor = tensors.front();
    std::string why_invalid;
    const bool valid = tensor.validate(&why_invalid);
    const auto actual = tensor.image_format();
    std::cout << label << ": format=" << (actual ? static_cast<int>(*actual) : -1) << ' '
              << tensor.width() << 'x' << tensor.height() << " valid=" << std::boolalpha << valid
              << ' ' << why_invalid;
    for (const auto& plane : tensor.planes) {
      std::cout << " plane@" << plane.byte_offset << " shape=[";
      for (const auto dim : plane.shape)
        std::cout << ' ' << dim;
      std::cout << " ]";
    }
    std::cout << std::endl;
    require(valid, label + ": invalid tensor: " + why_invalid);
    require(actual.has_value() &&
                std::find(formats.begin(), formats.end(), *actual) != formats.end(),
            label + ": wrong pixel format");
    const auto [even_width, even_height] = even_axes(*actual);
    const auto matches = [](int got, int expected, bool even) {
      return expected == 0 ||
             (even && expected % 2 ? got == expected - 1 || got == expected + 1 : got == expected);
    };
    require(matches(tensor.width(), width, even_width) &&
                matches(tensor.height(), height, even_height),
            label + ": wrong output geometry");

    auto payload = tensor.copy_payload_bytes();
    require(!payload.empty(), label + ": empty payload");
    if (*actual == PixelFormat::YUYV) {
      // Packed 4:2:2: one HWC2 view, no planes.
      require(tensor.width() % 2 == 0 && tensor.planes.empty() &&
                  tensor.shape == std::vector<std::int64_t>{tensor.height(), tensor.width(), 2},
              label + ": wrong packed YUYV layout");
    } else if (even_width) {
      check_yuv(tensor, static_cast<std::int64_t>(payload.size()), label);
    }
    if (even_height) {
      // GStreamer can leave row padding unspecified, so compare only the packed pixels.
      payload = tensor.is_nv12() ? tensor.copy_nv12_contiguous() : tensor.copy_i420_contiguous();
      require(payload.size() == static_cast<std::size_t>(tensor.width()) * tensor.height() * 3 / 2,
              label + ": wrong size for packed 4:2:0 pixels");
    }
    if (check_dsp && i == 0) {
      // This is a tensor transfer only; nothing is submitted to the DSP.
      const auto dsp = tensor.dsp();
      require(dsp.device.type == DeviceType::DSP && dsp.validate(nullptr) &&
                  dsp.shape == tensor.shape && dsp.image_format() == actual &&
                  dsp.copy_nv12_contiguous() == payload,
              label + ": DSP transfer did not preserve the NV12 pixels");
    }
    if (i == 0)
      first_payload = std::move(payload);
    else
      require(payload == first_payload, label + ": repeated still payload changed");
  }
  run.stop();
  return first_payload;
}

void check_odd_caps_errors(ImageInputGroupOptions opt) {
  const auto require_caps_error = [&](const std::string& message) {
    require_neat_error([&] { (void)ImageInputGroup(opt); }, simaai::neat::error_codes::kCaps,
                       message);
  };
  opt.output_caps.width = 639;
  require_caps_error("ImageInputGroup: NV12 requires even output_caps.width and "
                     "output_caps.height, got 639x-1; set even values");
  opt.output_caps.width = 640;
  opt.output_caps.height = 427;
  opt.output_caps.format = FormatTag::I420;
  require_caps_error("ImageInputGroup: I420 requires even output_caps.width and "
                     "output_caps.height, got 640x427; set even values");
  opt.output_caps.format = FormatTag::NV16;
  opt.output_caps.width = 639;
  require_caps_error(
      "ImageInputGroup: NV16 requires an even output_caps.width, got 639x427; set an even width");
  opt.output_caps.format = FormatTag::YUYV;
  require_caps_error(
      "ImageInputGroup: YUYV requires an even output_caps.width, got 639x427; set an even width");
  opt.output_caps.width = 640;

  opt.sima_decoder.enable = true;
  opt.output_caps.format = FormatTag::RGB;
  opt.output_caps.width = -1;
  opt.fps = 0;
  require_caps_error("ImageInputGroup: sima_decoder requires output_caps.width/height");
  opt.output_caps.width = 640;
  require_caps_error("ImageInputGroup: sima_decoder requires fps or output_caps.fps");
  opt.fps = 30;
  require_caps_error("ImageInputGroup: NV12 requires even output_caps.width and "
                     "output_caps.height, got 640x427; set even values");
}

int run_even_caps() {
  using simaai::neat::nodes::Custom;
  const auto jpeg = sima_test::test_shared_asset_path("tests/images/people.jpg");
  require(std::filesystem::is_regular_file(jpeg), "missing still-image fixture: " + jpeg.string());
  ImageInputGroupOptions opt;
  opt.path = jpeg.string();
  opt.imagefreeze_num_buffers = kStillFrames;
  auto nv12 = ImageInputGroup(opt);
  check_still(nv12, "default NV12 odd-height JPEG", {PixelFormat::NV12}, 640, 427, true);
  require_scaler(nv12.describe_backend(), "default NV12", true);

  auto planar = opt;
  planar.output_caps.format = "YUV420";
  auto i420 = ImageInputGroup(planar);
  check_still(i420, "I420 odd-height JPEG", {PixelFormat::I420}, 640, 427);

  // Without a fixed format videoconvert keeps the decoder's native I420, which must still land on
  // the chroma grid.
  auto automatic = opt;
  automatic.output_caps.format = FormatTag::Auto;
  auto auto_graph = ImageInputGroup(automatic);
  check_still(auto_graph, "Auto format odd-height JPEG", {PixelFormat::I420}, 640, 427);
  automatic.use_videoconvert = false;
  auto native = ImageInputGroup(automatic);
  check_still(native, "Auto format without conversion", {PixelFormat::I420}, 640, 427);
  auto disabled = opt;
  disabled.output_caps.enable = false;
  auto disabled_graph = ImageInputGroup(disabled);
  check_still(disabled_graph, "disabled output caps", {PixelFormat::I420}, 640, 427);
  disabled.use_videorate = true;
  auto fps_constrained = ImageInputGroup(disabled);
  check_still(fps_constrained, "resolved fps enables NV12 caps", {PixelFormat::NV12}, 640, 427);
  require_scaler(fps_constrained.describe_backend(), "resolved fps enables NV12 caps", true);

  // With conversion and an odd fixed size, the group must choose a format Core can deliver.
  // videoconvert scores RGB and BGR equally from I420, so either may win; GRAY8 never does.
  automatic.use_videoconvert = true;
  automatic.output_caps.width = 639;
  automatic.output_caps.height = 427;
  auto odd_size = ImageInputGroup(automatic);
  check_still(odd_size, "Auto format, odd fixed size", {PixelFormat::RGB, PixelFormat::BGR}, 639,
              427);
  automatic.output_caps.width = 640;
  auto odd_height = ImageInputGroup(automatic);
  // A fixed size is never resized, so 4:2:0 cannot be offered for an odd height; NV16 and YUYV
  // score equally from I420 and both beat RGB.
  check_still(odd_height, "Auto format, odd fixed height", {PixelFormat::NV16, PixelFormat::YUYV},
              640, 427);
  automatic.output_caps.width = -1;
  automatic.output_caps.height = -1;

  // The same holds when the odd size is requested downstream of the group.
  auto caps_off = automatic;
  caps_off.output_caps.enable = false;
  auto odd_downstream = ImageInputGroup(caps_off);
  odd_downstream.add(
      simaai::neat::nodes::CapsRaw("", 639, 427, -1, simaai::neat::CapsMemory::SystemMemory));
  check_still(odd_downstream, "caps off, odd size downstream", {PixelFormat::RGB, PixelFormat::BGR},
              639, 427);

  // Downstream can still choose a 4:2:2 format at the decoded size (regression).
  automatic.use_videoconvert = true;
  auto downstream = ImageInputGroup(automatic);
  downstream.add(simaai::neat::nodes::CapsRaw("NV16", 640, 427));
  check_still(downstream, "Auto format, downstream NV16", {PixelFormat::NV16}, 640, 427);

  auto fixed = opt;
  fixed.output_caps.width = 320;
  fixed.output_caps.enable = false; // A fixed width still enables the output caps.
  fixed.use_videoscale = true;
  auto fixed_width = ImageInputGroup(fixed);
  check_still(fixed_width, "fixed width, inferred height", {PixelFormat::NV12}, 320, 427);
  require_scaler(fixed_width.describe_backend(), "fixed width with use_videoscale", true);

  const cv::Mat image = cv::imread(jpeg.string());
  require(image.cols == 640 && image.rows == 427, "unexpected JPEG fixture geometry");
  const ImageFixtureDirectory dir;
  auto png = opt;
  png.decoder = ImageInputGroupOptions::Decoder::ForcePng;
  png.path = (dir.path / "odd-width.png").string();
  auto odd_width = ImageInputGroup(png);
  require(cv::imwrite(png.path, image(cv::Rect(0, 0, 639, 426))),
          "could not stage odd-width PNG after constructing the graph");
  check_still(odd_width, "odd-width PNG", {PixelFormat::NV12}, 639, 426);

  auto nv16 = png;
  nv16.output_caps.format = FormatTag::NV16;
  auto nv16_odd_width = ImageInputGroup(nv16);
  check_still(nv16_odd_width, "NV16 odd-width PNG", {PixelFormat::NV16}, 639, 426);

  // RGB and GRAY8 have no chroma grid: an odd still passes through unscaled.
  for (const auto tag : {FormatTag::RGB, FormatTag::GRAY8}) {
    auto packed = png;
    packed.output_caps.format = tag;
    auto graph = ImageInputGroup(packed);
    const bool rgb = tag == FormatTag::RGB;
    const std::string label = rgb ? "odd-width RGB PNG" : "odd-width GRAY8 PNG";
    check_still(graph, label, {rgb ? PixelFormat::RGB : PixelFormat::GRAY8}, 639, 426);
    require(graph.describe_backend().find("videoscale name=") == std::string::npos,
            label + ": an unexpected scaler was inserted");
  }
  // An explicit odd axis without a fixed format keeps a decoded RGB still as it is.
  auto odd_auto = png;
  odd_auto.decoder = ImageInputGroupOptions::Decoder::Custom;
  odd_auto.custom_decoder_fragment = "pngparse ! pngdec ! videoconvert ! video/x-raw,format=RGB";
  odd_auto.use_videoconvert = false;
  odd_auto.output_caps.format = FormatTag::Auto;
  odd_auto.output_caps.width = 639;
  auto odd_auto_graph = ImageInputGroup(odd_auto);
  check_still(odd_auto_graph, "Auto format, explicit odd width", {PixelFormat::RGB}, 639, 426);

  png.output_caps.height = 214;
  auto fixed_height = ImageInputGroup(png);
  check_still(fixed_height, "fixed height, inferred width", {PixelFormat::NV12}, 0, 214);
  require_scaler(fixed_height.describe_backend(), "fixed height", true);

  png.path = (dir.path / "even.png").string();
  require(cv::imwrite(png.path, image(cv::Rect(0, 0, 640, 426))), "could not write even PNG");
  png.output_caps.height = -1;
  auto even = ImageInputGroup(png);
  const auto inferred_payload = check_still(even, "even PNG", {PixelFormat::NV12}, 640, 426);
  png.output_caps.width = 640;
  png.output_caps.height = 426;
  auto explicit_even = ImageInputGroup(png);
  require(check_still(explicit_even, "explicit even PNG", {PixelFormat::NV12}, 640, 426) ==
              inferred_payload,
          "even PNG changed pixels when its dimensions were inferred");
  // An explicit size is applied once to the decoded still, not to every repeated frame.
  require_scaler(explicit_even.describe_backend(), "fully explicit caps", true);

  for (const auto tag : {FormatTag::RGB, FormatTag::NV16}) {
    auto unaffected = opt;
    unaffected.output_caps.format = tag;
    auto graph = ImageInputGroup(unaffected);
    const bool rgb = tag == FormatTag::RGB;
    const std::string label = rgb ? "odd-height RGB" : "odd-height NV16";
    check_still(graph, label, {rgb ? PixelFormat::RGB : PixelFormat::NV16}, 640, 427);
  }
  auto nv16_height = opt;
  nv16_height.output_caps.format = FormatTag::NV16;
  nv16_height.output_caps.height = 427;
  auto explicit_nv16 = ImageInputGroup(nv16_height);
  check_still(explicit_nv16, "NV16 explicit odd height", {PixelFormat::NV16}, 640, 427);
  // Packed 4:2:2 keeps the odd height too; the YUYV option reaches GStreamer as YUY2.
  auto yuyv_height = nv16_height;
  yuyv_height.output_caps.format = FormatTag::YUYV;
  auto explicit_yuyv = ImageInputGroup(yuyv_height);
  check_still(explicit_yuyv, "YUYV explicit odd height", {PixelFormat::YUYV}, 640, 427);

  // A custom tail can take a format with alpha at the decoded size (regression).
  cv::Mat bgra;
  cv::cvtColor(image, bgra, cv::COLOR_BGR2BGRA);
  auto rgba = opt;
  rgba.decoder = ImageInputGroupOptions::Decoder::ForcePng;
  rgba.path = (dir.path / "rgba.png").string();
  require(cv::imwrite(rgba.path, bgra), "could not write RGBA PNG");
  rgba.output_caps.enable = false;
  rgba.use_videoconvert = false;
  auto rgba_graph = ImageInputGroup(rgba);
  rgba_graph.add(Custom(R"(capsfilter caps="video/x-raw,format=RGBA,width=640,height=427")"
                        " ! videoconvert ! video/x-raw,format=RGB"));
  check_still(rgba_graph, "RGBA PNG, custom tail", {PixelFormat::RGB}, 640, 427);

  check_odd_caps_errors(opt);
  std::cout << "[OK] ImageInputGroup respects the chroma grid\n";
  return 0;
}

void check_hardware_round_trip(const simaai::neat::nodes::groups::ImageInputGroupOptions& opt,
                               PixelFormat expected, const std::string& label) {
  simaai::neat::Graph p;
  p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
  p.add(simaai::neat::nodes::Output());

  auto run = p.build();
  int count = 0;
  for (;;) {
    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    const auto status = run.pull(5000, sample, &error);
    if (status == simaai::neat::PullStatus::Closed)
      break;
    require(status == simaai::neat::PullStatus::Ok,
            label + " image encode/decode failed: " + error.message);
    const auto frames = simaai::neat::tensors_from_sample(sample, true);
    require(frames.size() == 1 && frames.front().image_format() == expected,
            label + " image group returned wrong format");
    require(frames.front().width() == 256 && frames.front().height() == 256,
            label + " image group returned wrong geometry");
    ++count;
  }
  run.stop();
  require(count == 5, label + " image encode/decode lost finite-source frames");
  std::cout << "[OK] " << label << " ImageInputGroup hardware encode/decode frames=" << count
            << "\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    require(argc >= 2, "unit_image_group_runtime_test requires an image path");
    if (std::string(argv[1]) == "--even-caps") {
      return run_even_caps();
    }
    require(file_exists(argv[1]), "unit_image_group_runtime_test image not found");
    if (argc > 2 && std::string(argv[2]) == "--force-png") {
      return run_force_png(argv[1]);
    }

    simaai::neat::nodes::groups::ImageInputGroupOptions opt;
    opt.path = argv[1];
    opt.imagefreeze_num_buffers = 5;
    opt.fps = 30;
    opt.use_videoscale = true;
    opt.output_caps.width = 64;
    opt.output_caps.height = 64;
    const bool hardware = argc > 2 && std::string(argv[2]) == "--encoder";
    if (hardware) {
      opt.output_caps.width = 256;
      opt.output_caps.height = 256;
      opt.output_caps.format = "NV12";
      opt.sima_decoder.enable = true;
      opt.sima_decoder.raw_output = true;
    }

    if (hardware) {
      check_hardware_round_trip(opt, PixelFormat::NV12, "NV12");
      auto yuyv = opt;
      yuyv.sima_decoder.raw_output = false;
      yuyv.output_caps.format = simaai::neat::FormatTag::YUYV;
      check_hardware_round_trip(yuyv, PixelFormat::YUYV, "YUYV");
      return 0;
    }

    simaai::neat::Graph p;
    p.add(simaai::neat::nodes::groups::ImageInputGroup(opt));
    p.add(simaai::neat::nodes::Output());

    bool got = false;
    p.set_tensor_callback([&](const simaai::neat::Tensor&) {
      got = true;
      return false;
    });
    p.run();
    require(got, "no frame from image group runtime test");
    std::cout << "[OK] unit_image_group_runtime_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
