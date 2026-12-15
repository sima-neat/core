// CameraInput with CameraTransport::USB, the backend-neutral half (no camera needed): the public
// declarations, the factory's refusals (each names its field), the probe's refusals and its
// "not connected" text, the CameraInfo overload, the decoded-format refusal of the build step, the
// output description, Graph::save/load of the options (no device path), Graph::describe; and per
// backend (--backend=gstreamer|dataflow): GStreamer's build refusal, and on Dataflow the
// describe_backend() line and the not-carried text. MIPI rows check that nothing changed for it.

#include "nodes/common/Output.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/UsbCameraInput.h"
#include "nodes/io/internal/CameraInputUsb.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "test_utils.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>

using namespace simaai::neat;

static_assert(std::is_same_v<std::underlying_type_t<CameraTransport>, std::uint8_t>);
static_assert(static_cast<int>(CameraTransport::MIPI) == 0);
static_assert(static_cast<int>(CameraTransport::USB) == 1);
static_assert(std::is_same_v<CameraInfo, UsbCameraInfo>);
static_assert(
    std::is_same_v<decltype(camera_info(std::declval<const CameraInputOptions&>())), CameraInfo>);
static_assert(std::is_same_v<decltype(nodes::CameraInput(std::declval<CameraInputOptions>(),
                                                         std::declval<const CameraInfo&>())),
                             std::shared_ptr<Node>>);

namespace {

constexpr const char* kId = "/base/pci@7000000000-3.1:1.0-046d:08e5";
constexpr const char* kAbsentId = "/base/test-no-such-controller-9.9:1.0-0000:0000";

CameraInputOptions usb(const std::string& format = "NV16") {
  CameraInputOptions opt;
  opt.transport = CameraTransport::USB;
  opt.camera_name = kId;
  opt.width = 640;
  opt.height = 480;
  opt.format = format;
  return opt;
}

// An info as camera_info() returns it for an MJPEG-based format, at a device that is not there.
CameraInfo mjpeg_info(FormatTag decoded) {
  CameraInfo info;
  info.device = "/dev/video-test-absent";
  info.decoded_format = decoded;
  info.format = UsbCameraFormat::MJPEG;
  info.width = 640;
  info.height = 480;
  info.framerate_num = 30;
  info.framerate_den = 1;
  return info;
}

template <typename E>
void require_throws(const std::function<void()>& fn, const std::string& expected,
                    const std::string& row) {
  try {
    fn();
  } catch (const E& e) {
    require(std::string(e.what()) == expected,
            row + ": expected '" + expected + "', got '" + e.what() + "'");
    return;
  } catch (const std::exception& e) {
    throw std::runtime_error(row + ": wrong exception type: " + e.what());
  }
  throw std::runtime_error(row + ": no exception");
}

// The factory and the probe refuse the same options with the same text.
void require_refused(CameraInputOptions opt, const std::string& text, const std::string& row) {
  require_throws<std::invalid_argument>([&] { (void)nodes::CameraInput(opt); }, text,
                                        row + " (factory)");
  require_throws<std::invalid_argument>([&] { (void)camera_info(opt); }, text, row + " (probe)");
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string temp_path(const std::string& name) {
  return (std::filesystem::temp_directory_path() /
          ("unit_camera_input_usb_" + std::to_string(::getpid()) + "_" + name + ".json"))
      .string();
}

Graph usb_graph(const CameraInputOptions& opt, const GraphOptions& graph_opt = {}) {
  Graph g(graph_opt);
  g.add(nodes::CameraInput(opt));
  g.add(nodes::Output());
  return g;
}

const std::string kDescription =
    std::string("CameraInput (USB) '") + kId + "': carried by the Dataflow backend only";

// Graph::describe() lists the node by default and gives its one line when asked for the backend
// fragment; it never throws, on either backend.
void require_describes(const Graph& g, const std::string& row) {
  require_contains(g.describe(), "0) CameraInput", row + ": describe() lists the node");
  GraphPrinter::Options with_fragment;
  with_fragment.show_backend_fragment = true;
  require_contains(g.describe(with_fragment), kDescription,
                   row + ": describe() with the backend fragment");
}

GraphOptions with_name_transform() {
  GraphOptions opt;
  opt.element_name_prefix = "cam_";
  opt.element_name_suffix = "_t";
  return opt;
}

// ---- rows that hold on both backends ------------------------------------------------------------

void defaults_and_mipi_unchanged() {
  const CameraInputOptions def;
  require(def.transport == CameraTransport::MIPI, "transport defaults to MIPI");
  require(def.format == "NV12", "format still defaults to NV12");
  // MIPI gains no check: a format the factory never checked, fallback on, a capture count.
  CameraInputOptions mipi;
  mipi.format = "SOMETHING";
  mipi.allow_cpu_fallback = true;
  (void)nodes::CameraInput(mipi);
  (void)nodes::CameraInput(CameraInputOptions{});
  (void)nodes::CameraInputWithCaptureBuffers(CameraInputOptions{}, 0);
  require_throws<std::invalid_argument>(
      [&] { (void)camera_info(CameraInputOptions{}); },
      "CameraInput: camera_info() checks a USB camera; set transport to CameraTransport::USB",
      "camera_info of a MIPI camera");
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(CameraInputOptions{}, mjpeg_info(FormatTag::NV16)); },
      "CameraInput: a CameraInfo describes a USB camera; set transport to CameraTransport::USB",
      "info overload with MIPI options");
}

void usb_validation() {
  for (const char* format : {"NV12", "nv12", "NV16", "Nv16", "MJPEG", "mjpeg", "YUYV", "yuyv"}) {
    auto node = nodes::CameraInput(usb(format)); // the factory only validates: no camera opened
    require(node && node->kind() == "CameraInput", std::string("USB format accepted: ") + format);
    require(node->user_label() == kId, "a USB CameraInput's label is its camera ID");
  }
  CameraInputOptions opt = usb();
  opt.camera_name.reset();
  require_refused(opt, "CameraInput: a USB camera needs camera_name, one of usb_camera_ids()",
                  "camera_name unset");
  opt.camera_name = "";
  require_refused(opt, "CameraInput: a USB camera needs camera_name, one of usb_camera_ids()",
                  "camera_name empty");
  const std::string zero = "CameraInput: a USB camera needs a nonzero width, height and frame rate";
  opt = usb();
  opt.width = 0;
  require_refused(opt, zero, "width 0");
  opt = usb();
  opt.height = 0;
  require_refused(opt, zero, "height 0");
  opt = usb();
  opt.framerate_num = 0;
  require_refused(opt, zero, "framerate_num 0");
  opt = usb();
  opt.framerate_den = 0;
  require_refused(opt, zero, "framerate_den 0");
  opt = usb();
  opt.width = 0x80000000U;
  require_refused(opt,
                  "CameraInput: a USB camera's width, height and frame rate must each fit a "
                  "signed 32-bit integer",
                  "width over INT_MAX");
  for (const char* format : {"RGB", "I420", "YUY2", "JPEG", ""}) {
    require_refused(usb(format),
                    std::string("CameraInput: format '") + format +
                        "' is not a USB camera format; use NV12 or NV16 (decoded JPEG), MJPEG or "
                        "YUYV",
                    std::string("format '") + format + "'");
  }
  opt = usb("YUYV");
  opt.width = 641;
  require_refused(opt, "CameraInput: YUYV requires an even width", "YUYV odd width");
  opt = usb();
  opt.allow_cpu_fallback = true;
  require_refused(opt,
                  "CameraInput: allow_cpu_fallback applies to MIPI cameras; a USB camera "
                  "captures into device memory and never copies",
                  "allow_cpu_fallback");
  opt = usb();
  opt.queue_depth = 59;
  require_refused(opt, "CameraInput: queue_depth is at most 58 for a USB camera", "queue_depth");
  opt.insert_queue = false; // no queue: its depth is not used
  (void)nodes::CameraInput(opt);
  require_throws<std::invalid_argument>(
      [] { (void)nodes::CameraInputWithCaptureBuffers(usb(), 4); },
      "CameraInput: capture_buffer_count applies to MIPI cameras", "capture_buffer_count");
  auto zero_count = nodes::CameraInputWithCaptureBuffers(usb(), 0);
  require(internal::camera::usb_camera_input_options(*zero_count) != nullptr,
          "CameraInputWithCaptureBuffers(usb, 0) is a USB CameraInput");
  opt = usb();
  opt.transport = static_cast<CameraTransport>(7);
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(opt); },
      "CameraInput: transport must be CameraTransport::MIPI or CameraTransport::USB",
      "transport out of range");
}

void probe_of_an_absent_camera() {
  CameraInputOptions opt = usb();
  opt.camera_name = kAbsentId;
  const auto ids = usb_camera_ids();
  std::string connected;
  for (const auto& id : ids)
    connected += (connected.empty() ? "" : ", ") + id;
  for (const char* format : {"NV16", "MJPEG", "YUYV"}) {
    opt.format = format;
    require_throws<std::runtime_error>(
        [&] { (void)camera_info(opt); },
        std::string("CameraInput: no USB camera with ID '") + kAbsentId +
            "'; connected: " + (connected.empty() ? "none" : connected),
        std::string("probe of an absent camera, ") + format);
  }
}

void info_overload() {
  // The factory only checks that the info is for these options; the build confirms the device.
  auto node = nodes::CameraInput(usb("NV16"), mjpeg_info(FormatTag::NV16));
  require(node->kind() == "CameraInput", "info overload: kind");
  const CameraInfo* kept = internal::camera::usb_camera_input_info(*node);
  require(kept && kept->device == "/dev/video-test-absent", "info overload keeps the info");
  require(internal::camera::usb_camera_input_options(*node)->format == "NV16",
          "info overload keeps the options");
  require(internal::camera::usb_camera_input_info(*nodes::CameraInput(usb())) == nullptr,
          "no info without the overload");
  CameraInfo yuyv = mjpeg_info(FormatTag::YUYV);
  yuyv.format = UsbCameraFormat::YUYV;
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("MJPEG"), yuyv); },
      "CameraInput: capture info format does not match opt.format; call camera_info with these "
      "options",
      "info for another format");
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("YUYV"), yuyv); },
      "CameraInput: invalid YUYV capture info; call camera_info again", "YUYV info without layout");
  yuyv.width = 320;
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("YUYV"), yuyv); },
      "CameraInput: capture info describes another mode; call camera_info again",
      "YUYV info for another mode");
  yuyv.width = 640;
  yuyv.row_stride = 1280;
  yuyv.storage_bytes = 1280U * 480U;
  yuyv.colorimetry = "1:4:7:1";
  require(internal::camera::usb_camera_input_info(*nodes::CameraInput(usb("yuyv"), yuyv)) !=
              nullptr,
          "a complete YUYV info is accepted");
  yuyv.storage_bytes -= 1;
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("YUYV"), yuyv); },
      "CameraInput: invalid YUYV capture info; call camera_info again", "YUYV info too small");
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("MJPEG"), mjpeg_info(FormatTag::YUYV)); },
      "CameraInput: capture info format does not match the selected mode; call camera_info again",
      "MJPEG info with a packed decoded layout");
  CameraInfo other_size = mjpeg_info(FormatTag::NV16);
  other_size.height = 360;
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(usb("NV16"), other_size); },
      "CameraInput: capture info describes another mode; call camera_info again",
      "MJPEG-based info for another mode");
  CameraInputOptions bad = usb();
  bad.allow_cpu_fallback = true;
  require_throws<std::invalid_argument>(
      [&] { (void)nodes::CameraInput(bad, mjpeg_info(FormatTag::NV16)); },
      "CameraInput: allow_cpu_fallback applies to MIPI cameras; a USB camera captures into "
      "device memory and never copies",
      "info overload validates the options");
}

// What the Graph build does first: the decoded format must be what the camera's JPEGs decode to.
void build_step_refuses_the_other_chroma() {
  const CameraInfo nv16 = mjpeg_info(FormatTag::NV16);
  require_throws<std::runtime_error>(
      [&] { (void)internal::camera::resolve_usb_camera_input(usb("NV12"), &nv16); },
      std::string("CameraInput: USB camera '") + kId +
          "' sends 4:2:2 JPEGs, which decode to NV16; set format to \"NV16\"",
      "default NV12 on a 4:2:2 camera");
  const CameraInfo nv12 = mjpeg_info(FormatTag::NV12);
  require_throws<std::runtime_error>(
      [&] { (void)internal::camera::resolve_usb_camera_input(usb("nv16"), &nv12); },
      std::string("CameraInput: USB camera '") + kId +
          "' sends 4:2:0 JPEGs, which decode to NV12; set format to \"NV12\"",
      "NV16 on a 4:2:0 camera");
  // The right format goes on to the sysfs check, which finds no such device here.
  require_throws<std::runtime_error>(
      [&] { (void)internal::camera::resolve_usb_camera_input(usb("NV16"), &nv16); },
      std::string("CameraInput: USB camera '") + kId +
          "' is not at '/dev/video-test-absent' as its CameraInfo says; it was unplugged, moved "
          "or renumbered since, or the info is for another camera. Call camera_info again and "
          "pass the new info.",
      "stale info at build");
  // MJPEG passes JPEG frames on: any chroma.
  require_throws<std::runtime_error>(
      [&] { (void)internal::camera::resolve_usb_camera_input(usb("MJPEG"), &nv12); },
      std::string("CameraInput: USB camera '") + kId +
          "' is not at '/dev/video-test-absent' as its CameraInfo says; it was unplugged, moved "
          "or renumbered since, or the info is for another camera. Call camera_info again and "
          "pass the new info.",
      "MJPEG takes either chroma");
}

void output_description() {
  const auto spec = [](const std::string& format) {
    auto node = nodes::CameraInput(usb(format));
    return std::dynamic_pointer_cast<OutputSpecProvider>(node)->output_spec(OutputSpec{});
  };
  const OutputSpec jpeg = spec("mjpeg");
  require(jpeg.payload_type == PayloadType::Encoded && jpeg.media_type == "image/jpeg" &&
              jpeg.format == "JPEG",
          "MJPEG outputs JPEG frames");
  const OutputSpec yuyv = spec("YUYV");
  require(yuyv.media_type == "video/x-raw" && yuyv.format == "YUY2" && yuyv.depth == 2,
          "YUYV outputs packed YUY2 frames");
  const OutputSpec nv16 = spec("nv16");
  require(nv16.format == "NV16" && nv16.layout == "Planar" && nv16.width == 640 &&
              nv16.height == 480,
          "NV16 outputs decoded planar frames");
}

void save_and_load() {
  CameraInputOptions opt = usb("MJPEG");
  opt.buffer_name = "front";
  opt.queue_depth = 3;
  opt.leaky_queue = false;
  opt.framerate_num = 30000;
  opt.framerate_den = 1001;
  // With an Output (version 2) and alone (version 1).
  Graph alone;
  alone.add(nodes::CameraInput(opt));
  for (Graph* g : {static_cast<Graph*>(nullptr), &alone}) {
    Graph with_output = usb_graph(opt);
    const Graph& graph = g ? *g : with_output;
    const std::string first = temp_path(g ? "v1" : "v2");
    const std::string second = temp_path(g ? "v1b" : "v2b");
    graph.save(first);
    const std::string saved = read_file(first);
    require_contains(saved,
                     std::string("\"camera_input\":{\"transport\":\"USB\",\"camera_name\":\"") +
                         kId +
                         "\",\"width\":640,\"height\":480,\"framerate_num\":30000,"
                         "\"framerate_den\":1001,\"format\":\"MJPEG\",\"buffer_name\":\"front\","
                         "\"insert_queue\":true,\"leaky_queue\":false,\"queue_depth\":3}",
                     "saved options");
    require(saved.find("/dev/") == std::string::npos, "no device path is saved");
    require(saved.find("libcamerasrc") == std::string::npos, "no MIPI text is saved");
    const Graph loaded = Graph::load(first);
    loaded.save(second);
    require(read_file(second) == saved, "load then save gives the same file");
    require_describes(loaded, "the loaded USB CameraInput");
    std::remove(first.c_str());
    std::remove(second.c_str());
  }
  // A saved entry with invalid options is refused at load with the factory's text.
  CameraInputOptions bad = usb("MJPEG");
  const std::string path = temp_path("bad");
  usb_graph(bad).save(path);
  std::string text = read_file(path);
  const std::string from = "\"format\":\"MJPEG\"";
  text.replace(text.find(from), from.size(), "\"format\":\"RGB\"");
  std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
  require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse,
                     "node 'camera_input': CameraInput: format 'RGB' is not a USB "
                     "camera format");
  std::remove(path.c_str());
  // MIPI saves its GStreamer text as before.
  Graph mipi;
  mipi.add(nodes::CameraInput(CameraInputOptions{}));
  mipi.add(nodes::Output());
  const std::string mipi_path = temp_path("mipi");
  mipi.save(mipi_path);
  const std::string mipi_saved = read_file(mipi_path);
  require_contains(mipi_saved, "libcamerasrc", "MIPI saves its fragment");
  require(mipi_saved.find("camera_input") == std::string::npos, "MIPI saves no camera_input");
  std::remove(mipi_path.c_str());
}

void describe_names_the_node() {
  require_describes(usb_graph(usb()), "a built USB graph");
  require_describes(usb_graph(usb(), with_name_transform()), "a built USB graph, name transform");
  const std::string path = temp_path("named");
  usb_graph(usb(), with_name_transform()).save(path);
  require_describes(Graph::load(path), "a loaded USB graph, name transform");
  std::remove(path.c_str());
}

// ---- GStreamer --------------------------------------------------------------------------------

void gstreamer_refuses_at_build() {
  const std::string summary =
      std::string("CameraInput '") + kId +
      "': a USB camera (CameraTransport::USB) runs on the Dataflow backend only.";
  const std::string hint = "Hint: On the GStreamer backend use nodes::UsbCameraInput with the same "
                           "camera ID, or select the Dataflow backend (neat/runtime.h: "
                           "set_backend).";
  Graph g = usb_graph(usb());
  require_neat_error([&] { (void)g.build(); }, error_codes::kPipelineShape, summary, hint);
  require_neat_error([&] { (void)g.describe_backend(); }, error_codes::kPipelineShape, summary,
                     hint);
}

// ---- Dataflow ---------------------------------------------------------------------------------

void dataflow_describes_and_refuses() {
  require_contains(usb_graph(usb()).describe_backend(), kDescription,
                   "describe_backend() of a USB graph on Dataflow");
  // The planner carries it; the build stops where the camera will be opened (step C1), before
  // anything is opened.
  Graph g = usb_graph(usb());
  require_neat_error([&] { (void)g.build(); }, error_codes::kOptionOutOfRange,
                     std::string("node CameraInput '") + kId +
                         "' is not carried by the Dataflow backend: it is a USB camera, which "
                         "this backend does not open yet");
}

} // namespace

RUN_BACKEND_TEST("unit_camera_input_usb_test", ([] {
                   defaults_and_mipi_unchanged();
                   usb_validation();
                   probe_of_an_absent_camera();
                   info_overload();
                   build_step_refuses_the_other_chroma();
                   output_description();
                   save_and_load();
                   describe_names_the_node();
                   if (sima_test::on_dataflow()) {
                     dataflow_describes_and_refuses();
                   } else {
                     gstreamer_refuses_at_build();
                   }
                 }));
