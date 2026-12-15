// A local camera on the Dataflow backend (INTENT-CORE-LOCAL, step C1): a CameraInput, a MIPI camera
// or a USB camera (CameraInputOptions::transport), is one more camera chain of the camera graph IP
// cameras use. Which shapes the planner carries, and every refusal, in the one not-carried form
// with its exact code, subject and fact. Public API only; no camera is needed: nothing is opened.
//
// Rows:
//   carried   a carried graph's build goes as far as the camera's open, which this step does not do
//             yet: it ends with "it is a MIPI (USB) camera, which this backend does not open yet"
//             (misconfig.option_out_of_range). MIPI and USB to an Output, a capture buffer count,
//             allow_cpu_fallback, a lower-case nv12, a Queue node behind the camera (it decides
//             instead of the node's own queue), insert_queue = false, a lower-case USB format, two
//             cameras in two components and in one merge, a USB and an IP camera in one merge (the
//             local camera stops the build before any IP camera is connected)
//   refused   a MIPI format other than NV12; a USB camera's MJPEG and YUYV frames (steps C5, C6); a
//             SimaDecode behind a USB camera; UsbCameraInput, GStreamer's node, by name; a MIPI
//             camera merged with a USB or an IP camera (step C4); a local camera's own queue with
//             leaky_queue = false in front of a merge (a Block link: the queue mapping), while
//             leaky_queue = true and insert_queue = false are carried there (KeepLatest)
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/io/UsbCameraInput.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "test_utils.h"

#include <initializer_list>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

namespace {

using namespace simaai::neat;

constexpr const char* kId = "usb-0000:00:14.0-1";

const std::string kHint = ".\nHint: To run this program on the GStreamer backend, call "
                          "simaai::neat::set_backend(simaai::neat::RunBackend::GStreamer)";

// The build of `g` fails with `code`, and its text holds each of `fragments`.
void fails(const std::string& row, Graph g, const std::string& code,
           std::initializer_list<std::string> fragments) {
  std::string what;
  std::string got;
  try {
    (void)g.build(RunOptions{});
  } catch (const NeatError& e) {
    what = e.what();
    got = e.report().error_code;
  }
  require(!what.empty(), row + ": the build did not fail");
  require(got == code, row + ": code " + got + " where " + code + " is expected: " + what);
  for (const std::string& fragment : fragments) {
    require_contains(what, fragment, row);
  }
  std::cout << "[OK] " << row << "\n";
}

// Refused in the not-carried form: "<subject> is not carried by the Dataflow backend: <fact>."
void refused(const std::string& row, Graph g, const std::string& code, const std::string& subject,
             const std::string& fact) {
  fails(row, std::move(g), code,
        {"Graph::build: " + subject + " is not carried by the Dataflow backend: " + fact + kHint});
}

// Carried by the planner: the build goes on to open the camera named by `subject`, where this step
// stops.
void carried(const std::string& row, Graph g, const std::string& subject, bool mipi) {
  refused(row, std::move(g), error_codes::kOptionOutOfRange, subject,
          std::string("it is a ") + (mipi ? "MIPI" : "USB") +
              " camera, which this backend does not open yet");
}

CameraInputOptions mipi(const std::string& name = "camera") {
  CameraInputOptions opt;
  opt.buffer_name = name; // its label without a camera_name
  return opt;
}

CameraInputOptions usb(const std::string& format = "NV12", const std::string& id = kId) {
  CameraInputOptions opt;
  opt.transport = CameraTransport::USB;
  opt.camera_name = id;
  opt.width = 640;
  opt.height = 480;
  opt.format = format;
  return opt;
}

Graph to_output(std::shared_ptr<Node> camera) {
  Graph g;
  g.add(std::move(camera));
  g.add(nodes::Output());
  return g;
}

// The cameras' chains joined into one consumer by plain connect() calls (the composition promotes
// them to RealtimeLatestByStream).
Graph detector() {
  Graph g("detector");
  g.add(nodes::Input("detector_frame"));
  g.add(nodes::Output("detections"));
  return g;
}

Graph merged(std::initializer_list<CameraInputOptions> cameras) {
  Graph g;
  const Graph into = detector();
  for (const CameraInputOptions& opt : cameras) {
    Graph chain;
    chain.add(nodes::CameraInput(opt));
    g.connect(chain, into);
  }
  return g;
}

std::string node(const CameraInputOptions& opt) {
  return "node CameraInput '" + opt.camera_name.value_or(opt.buffer_name) + "'";
}

void carried_rows() {
  carried("MIPI: NV12 to an Output", to_output(nodes::CameraInput(mipi())), node(mipi()), true);
  carried("MIPI: a capture buffer count",
          to_output(nodes::CameraInputWithCaptureBuffers(mipi(), 12)), node(mipi()), true);
  {
    CameraInputOptions opt = mipi();
    opt.allow_cpu_fallback = true; // accepted, no effect: the ISP writes the frames' slots
    carried("MIPI: allow_cpu_fallback", to_output(nodes::CameraInput(opt)), node(opt), true);
  }
  {
    CameraInputOptions opt = mipi();
    opt.framerate_num = 30000;
    opt.framerate_den = 1001;
    opt.width = 1280;
    opt.height = 720;
    carried("MIPI: another size and rate", to_output(nodes::CameraInput(opt)), node(opt), true);
  }
  {
    // The format in any case, as the GStreamer backend takes it (it upper-cases it).
    CameraInputOptions opt = mipi();
    opt.format = "nv12";
    carried("MIPI: a lower-case nv12", to_output(nodes::CameraInput(opt)), node(opt), true);
  }
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    // A Queue node right behind the camera decides what happens to its frames (DECISIONS.md 70).
    QueueOptions q;
    q.overflow_policy = policy;
    q.max_buffers = 3;
    Graph g;
    g.add(nodes::CameraInput(mipi()));
    g.add(nodes::Queue(q));
    g.add(nodes::Output());
    carried("MIPI: a Queue node behind it, policy " + std::to_string(static_cast<int>(policy)),
            std::move(g), node(mipi()), true);
  }
  {
    CameraInputOptions opt = mipi();
    opt.insert_queue = false;
    carried("MIPI: insert_queue = false", to_output(nodes::CameraInput(opt)), node(opt), true);
  }
  carried("USB: NV12 to an Output", to_output(nodes::CameraInput(usb())), node(usb()), false);
  carried("USB: NV16 to an Output", to_output(nodes::CameraInput(usb("NV16"))), node(usb()), false);
  carried("USB: nv12 in lower case", to_output(nodes::CameraInput(usb("nv12"))), node(usb()),
          false);
  {
    CameraInputOptions opt = usb();
    opt.leaky_queue = false; // a Block link of depth 4 to its own Output
    opt.queue_depth = 4;
    carried("USB: leaky_queue = false to an Output", to_output(nodes::CameraInput(opt)), node(opt),
            false);
  }
  {
    // Two cameras, each with its own Output: two components; the first camera is opened first.
    Graph g;
    g.connect(nodes::CameraInput(mipi("cam0")), nodes::Output("a"));
    g.connect(nodes::CameraInput(mipi("cam1")), nodes::Output("b"));
    carried("two MIPI cameras in two components", std::move(g), node(mipi("cam0")), true);
  }
  {
    Graph g;
    g.connect(nodes::CameraInput(usb("NV12", "usb-a")), nodes::Output("a"));
    g.connect(nodes::CameraInput(mipi("cam1")), nodes::Output("b"));
    carried("a USB and a MIPI camera in two components", std::move(g), node(usb("NV12", "usb-a")),
            false);
  }
  carried("two MIPI cameras in one merge", merged({mipi("cam0"), mipi("cam1")}), node(mipi("cam0")),
          true);
  carried("two USB cameras in one merge", merged({usb("NV12", "usb-a"), usb("NV12", "usb-b")}),
          node(usb("NV12", "usb-a")), false);
  {
    CameraInputOptions opt = mipi("cam1");
    opt.insert_queue = false; // KeepLatest at the Output's depth: carried into a merge
    carried("a merge: insert_queue = false and the default queue", merged({mipi("cam0"), opt}),
            node(mipi("cam0")), true);
  }
  {
    // A USB camera and an IP camera in one merge: the local camera is opened first (here: the
    // build stops there), before the IP camera is connected (its URL listens nowhere).
    nodes::groups::RtspDecodedInputOptions rtsp;
    rtsp.url = "rtsp://127.0.0.1:9/cam";
    rtsp.codec = nodes::groups::RtspCodec::MJPEG;
    rtsp.source_fps = 30;
    Graph g;
    const Graph into = detector();
    Graph chain;
    chain.add(nodes::CameraInput(usb()));
    g.connect(chain, into);
    g.connect(nodes::groups::RtspDecodedInput(rtsp), into);
    carried("a USB and an IP camera in one merge", std::move(g), node(usb()), false);
  }
}

void refused_rows() {
  {
    CameraInputOptions opt = mipi();
    opt.format = "RGB888";
    refused("MIPI: RGB888", to_output(nodes::CameraInput(opt)), error_codes::kOptionOutOfRange,
            node(opt),
            "it captures RGB888 frames, and a MIPI camera on this backend gives NV12 frames");
  }
  refused("USB: MJPEG", to_output(nodes::CameraInput(usb("MJPEG"))), error_codes::kOptionOutOfRange,
          node(usb()),
          "it is a USB camera's JPEG frames, which this backend hands only decoded: set format to "
          "\"NV12\" or \"NV16\"");
  refused("USB: YUYV", to_output(nodes::CameraInput(usb("YUYV"))), error_codes::kOptionOutOfRange,
          node(usb()),
          "YUYV frames are not carried yet on this backend (on the GStreamer backend "
          "nodes::UsbCameraInput captures them)");
  {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::CameraInput(usb("MJPEG")));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    fails("USB: MJPEG into a SimaDecode", std::move(g), error_codes::kPipelineShape,
          {" is not carried by the Dataflow backend: set format to \"NV12\" or \"NV16\": the "
           "camera's JPEGs are decoded inside CameraInput on this backend" +
           kHint});
  }
  {
    UsbCameraInputOptions opt;
    opt.camera_name = kId;
    opt.width = 640;
    opt.height = 480;
    fails("UsbCameraInput", to_output(nodes::UsbCameraInput(opt)), error_codes::kPipelineShape,
          {"Graph::build: node UsbCameraInput",
           " is not carried by the Dataflow backend: it is the GStreamer backend's USB camera "
           "node; on this backend use nodes::CameraInput with CameraTransport::USB and the same "
           "camera ID" +
               kHint});
  }
  fails("a MIPI and a USB camera in one merge", merged({mipi("cam0"), usb()}),
        error_codes::kPipelineShape,
        {"Graph::build: the merge of 2 cameras is not carried by the Dataflow backend: " +
         node(mipi("cam0")) + " gives frames its ISP lays out and " + node(usb()) +
         " frames a decoder lays out, and a merge of a MIPI camera with a decoded camera is "
         "not carried yet on this backend" +
         kHint});
  {
    nodes::groups::RtspDecodedInputOptions rtsp;
    rtsp.url = "rtsp://127.0.0.1:9/cam";
    rtsp.source_fps = 30;
    Graph g;
    const Graph into = detector();
    Graph chain;
    chain.add(nodes::CameraInput(mipi("cam0")));
    g.connect(chain, into);
    g.connect(nodes::groups::RtspDecodedInput(rtsp), into);
    fails("a MIPI and an IP camera in one merge", std::move(g), error_codes::kPipelineShape,
          {"Graph::build: the merge of 2 cameras is not carried by the Dataflow backend: " +
               node(mipi("cam0")) + " gives frames its ISP lays out and node ",
           " frames a decoder lays out, and a merge of a MIPI camera with a decoded camera is not "
           "carried yet on this backend" +
               kHint});
  }
  {
    CameraInputOptions opt = mipi("cam1");
    opt.leaky_queue = false; // a Block link: the merge keeps each camera's newest frame
    refused("a merge: leaky_queue = false", merged({mipi("cam0"), opt}),
            error_codes::kPipelineShape, node(opt),
            "its queue keeps frames (insert_queue with leaky_queue = false) and its camera feeds a "
            "merge (GraphLinkPolicy::RealtimeLatestByStream), and the merge keeps each camera's "
            "newest frame: set leaky_queue = true");
  }
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_local_camera_plan_test", ([] {
                   carried_rows();
                   refused_rows();
                 }));
