// A local camera on the Dataflow backend: a CameraInput, a MIPI camera or a USB camera
// (CameraInputOptions::transport), is one more camera chain of the camera graph IP cameras use.
// Which shapes the planner carries, and every refusal, in the one not-carried form with its exact
// code, subject and fact. Public API only; no camera is needed: no camera of these IDs exists.
//
// Rows:
//   carried   a carried graph's build goes as far as the camera's open, the local cameras in the
//             graph's order. A MIPI camera without the camera library: "the camera library is not
//             installed (...)" (build.plugin_missing, the not-carried form); with it, the camera's
//             own outcome naming its node. A USB camera is looked for and not found: the probe's
//             "CameraInput: no USB camera with ID '<id>'". MIPI and USB to an Output, a capture
//             buffer count, allow_cpu_fallback, a lower-case nv12, YUYV, a VideoRate, a Queue node
//             behind the camera (it decides instead of the node's own queue), insert_queue = false,
//             a lower-case USB format, two cameras in two components and in one merge, a USB and an
//             IP camera in one merge (the local camera is opened before any IP camera is
//             connected), a YUYV and an NV12 camera merged into an Output, a MIPI camera merged
//             with a USB or an IP camera, a "MJPEG" camera's JPEGs to an Output beside its
//             SimaDecode (a tap: from the camera, from a Queue behind it, through graphs::Branch;
//             in front of a Model: unit_dataflow_camera_plan_test), a video sender behind a MIPI
//             camera, a USB camera of NV12 frames and one whose JPEGs are decoded (4:2:0)
//   refused   a video sender behind a camera of YUYV frames; a MIPI format other than NV12; a
//   camera and a public Input (the source named by its
//             kind); a SimaDecode behind a USB camera of format NV12 or YUYV; a pushed Input in a
//             merge with a YUYV camera (not the first); a "MJPEG" camera's tap whose decoder's
//             frames go into a merge, and its JPEGs to Outputs at two places with no decoder (as an
//             IP camera's); UsbCameraInput, GStreamer's node, by name; a local camera's own queue
//             with leaky_queue = false in front of a merge (a Block link: the queue mapping), while
//             leaky_queue = true and insert_queue = false are carried there (KeepLatest)
//   image nodes  the program's own Resize and ColorConvert: a Queue between two; an IP
//             camera that states no size (its connection tells what a Node does not take of it)
#include "graphs/Fragments.h"
#include "neat/nodes.h"
#include "nodes/common/Caps.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoRate.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/io/UsbCameraInput.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "support/graph_validate.h"
#include "test_utils.h"

#include <dlfcn.h>

#include <chrono>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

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
  (void)sima_test::validated(g, code, row);
  fails(row, std::move(g), code,
        {"Graph::build: " + subject + " is not carried by the Dataflow backend: " + fact + kHint});
}

// Whether this machine has the camera library a MIPI camera's open loads.
bool camera_library() {
  static const bool present = [] {
    void* library = ::dlopen("libsima_neat_camera.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library) {
      ::dlclose(library);
    }
    return library != nullptr;
  }();
  return present;
}

// Carried by the planner: the build goes on to open the MIPI camera named by `subject`, the first
// local camera of the graph. Without the camera library (a host, a board without it) the open
// fails there, through the runtime's real path: build.plugin_missing in the not-carried form, the
// runtime's text without its class name. With it the open finds a camera or not: the build either
// runs or fails naming that node with one of the camera's codes, never a planner refusal.
void carried(const std::string& row, Graph g, const std::string& subject) {
  (void)sima_test::validated(g, "", row); // the camera is the build's to find
  if (!camera_library()) {
    fails(row, std::move(g), error_codes::kPluginMissing,
          {"Graph::build: " + subject +
               " is not carried by the Dataflow backend: the camera library is not installed (",
           kHint});
    return;
  }
  std::string what;
  std::string got = "opened";
  try {
    (void)g.build(RunOptions{});
  } catch (const NeatError& e) {
    what = e.what();
    got = e.report().error_code;
  }
  if (got != "opened") {
    require(got == error_codes::kCameraNotFound || got == error_codes::kIoOpen ||
                got == error_codes::kMediaCaps,
            row + ": code " + got + ": " + what);
    // Cameras without a camera_name both take the first camera listed: the second is in use, and
    // the error names that node, not necessarily `subject`.
    require_contains(what, "Graph::build: node CameraInput '", row);
  }
  std::cout << "[OK] " << row << " (camera library present: " << got << ")\n";
}

// A merge the planner carries: the build goes on to open its cameras, and whatever an open says
// (no camera library, no such camera, a refused connection), it is no refusal of the merge.
void merges(const std::string& row, Graph g) {
  std::string what;
  try {
    (void)g.build(RunOptions{});
  } catch (const std::exception& e) {
    what = e.what();
  }
  require(what.find("the merge of 2 cameras") == std::string::npos &&
              what.find("buffer_name") == std::string::npos,
          row + ": " + what);
  std::cout << "[OK] " << row << "\n";
}

// Carried by the planner: the build goes on to open the USB camera `id`, which the probe does not
// find (no such camera is connected): its own text, as camera_info(opt) gives it.
void opens_usb(const std::string& row, Graph g, const std::string& id) {
  std::string what;
  try {
    (void)g.build(RunOptions{});
  } catch (const std::exception& e) {
    what = e.what();
  }
  require(!what.empty(), row + ": the build did not fail");
  require_contains(what, "CameraInput: no USB camera with ID '" + id + "'", row);
  std::cout << "[OK] " << row << "\n";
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
  if (id != kId) {
    opt.buffer_name = id; // two cameras of one buffer_name do not merge
  }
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

// The camera's frames sent as H.264; `decoder`, when given, is in front of the sender.
Graph sent(const CameraInputOptions& camera, const std::shared_ptr<Node>& decoder = {}) {
  Graph g;
  g.add(nodes::CameraInput(camera));
  if (decoder) {
    g.add(decoder);
  }
  g.add(nodes::groups::VideoSender(nodes::groups::VideoSenderOptions::FromRaw({})));
  return g;
}

std::string node(const CameraInputOptions& opt) {
  return "node CameraInput '" + opt.camera_name.value_or(opt.buffer_name) + "'";
}

void carried_rows() {
  carried("MIPI: NV12 to an Output", to_output(nodes::CameraInput(mipi())), node(mipi()));
  carried("MIPI: a capture buffer count",
          to_output(nodes::CameraInputWithCaptureBuffers(mipi(), 12)), node(mipi()));
  {
    CameraInputOptions opt = mipi();
    opt.allow_cpu_fallback = true; // accepted, no effect: the ISP writes the frames' slots
    carried("MIPI: allow_cpu_fallback", to_output(nodes::CameraInput(opt)), node(opt));
  }
  {
    CameraInputOptions opt = mipi();
    opt.framerate_num = 30000;
    opt.framerate_den = 1001;
    opt.width = 1280;
    opt.height = 720;
    carried("MIPI: another size and rate", to_output(nodes::CameraInput(opt)), node(opt));
  }
  {
    // The format in any case, as the GStreamer backend takes it (it upper-cases it).
    CameraInputOptions opt = mipi();
    opt.format = "nv12";
    carried("MIPI: a lower-case nv12", to_output(nodes::CameraInput(opt)), node(opt));
  }
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    // A Queue node right behind the camera decides what happens to its frames.
    QueueOptions q;
    q.overflow_policy = policy;
    q.max_buffers = 3;
    Graph g;
    g.add(nodes::CameraInput(mipi()));
    g.add(nodes::Queue(q));
    g.add(nodes::Output());
    carried("MIPI: a Queue node behind it, policy " + std::to_string(static_cast<int>(policy)),
            std::move(g), node(mipi()));
  }
  {
    // A frame rate behind the camera, and a size with it.
    const auto limited = [](const CameraInputOptions& opt, const char* format) {
      Graph g;
      g.add(nodes::CameraInput(opt));
      g.add(nodes::VideoRate());
      g.add(nodes::CapsRaw(format, 1920, 1080, 15));
      g.add(nodes::Output());
      return g;
    };
    carried("MIPI: a VideoRate behind it", limited(mipi(), "NV12"), node(mipi()));
    opens_usb("USB: a VideoRate behind a camera of NV12 frames", limited(usb("NV12"), "NV12"), kId);
    opens_usb("USB: a VideoRate behind a YUYV camera", limited(usb("YUYV"), "YUY2"), kId);
  }
  {
    CameraInputOptions opt = mipi();
    opt.insert_queue = false;
    carried("MIPI: insert_queue = false", to_output(nodes::CameraInput(opt)), node(opt));
  }
  {
    // 30 capture buffers + the frames link (2) + the Output's one in hand and one retained: 34
    // slots. The camera's driver decides how many it takes (a Modalix MIPI camera takes them):
    // without the camera library the build stops at the open; with a camera it opens (a driver
    // that gives fewer is the Pool fault, unit_dataflow_camera_open_test's row).
    const std::string row = "MIPI: a pool of 34 (capture_buffer_count 30)";
    Graph g = to_output(nodes::CameraInputWithCaptureBuffers(mipi(), 30));
    if (!camera_library()) {
      carried(row, std::move(g), node(mipi()));
    } else {
      std::string what;
      std::string got = "opened";
      try {
        (void)g.build(RunOptions{});
      } catch (const NeatError& e) {
        what = e.what();
        got = e.report().error_code;
      }
      require(got == "opened" || got == error_codes::kCameraNotFound,
              row + ": code " + got + ": " + what);
      std::cout << "[OK] " << row << " (camera library present: " << got << ")\n";
    }
  }
  {
    // A failed build releases the MIPI camera it opened: the first camera opens, the USB camera
    // after it is not found, and the same camera opens again in this process. Without the camera
    // library the first open fails, before the USB camera is looked for.
    const std::string row = "MIPI: released when a later camera fails";
    Graph g;
    g.connect(nodes::CameraInput(mipi("cam0")), nodes::Output("a"));
    g.connect(nodes::CameraInput(usb("NV12", "usb-a")), nodes::Output("b"));
    if (!camera_library()) {
      carried(row, std::move(g), node(mipi("cam0")));
    } else {
      std::string what;
      try {
        (void)g.build(RunOptions{});
      } catch (const std::exception& e) {
        what = e.what();
      }
      if (what.find("CameraInput: no USB camera with ID 'usb-a'") != std::string::npos) {
        std::string again;
        try {
          (void)to_output(nodes::CameraInput(mipi("cam0"))).build(RunOptions{});
        } catch (const std::exception& e) {
          again = e.what();
        }
        require(again.empty(), row + ": the camera opens again: " + again);
      }
      std::cout << "[OK] " << row << " (camera library present: " << what << ")\n";
    }
  }
  carried("MIPI: into a video sender", sent(mipi()), node(mipi()));
  opens_usb("USB: NV12 into a video sender", sent(usb()), kId);
  opens_usb("USB: NV12 to an Output", to_output(nodes::CameraInput(usb())), kId);
  opens_usb("USB: NV16 to an Output", to_output(nodes::CameraInput(usb("NV16"))), kId);
  opens_usb("USB: nv12 in lower case", to_output(nodes::CameraInput(usb("nv12"))), kId);
  opens_usb("USB: YUYV to an Output", to_output(nodes::CameraInput(usb("YUYV"))), kId);
  opens_usb("USB: yuyv in lower case", to_output(nodes::CameraInput(usb("yuyv"))), kId);
  {
    CameraInputOptions opt = usb();
    opt.leaky_queue = false; // a Block link of depth 4 to its own Output
    opt.queue_depth = 4;
    opens_usb("USB: leaky_queue = false to an Output", to_output(nodes::CameraInput(opt)), kId);
  }
  {
    // Two cameras, each with its own Output: two components; the first camera is opened first.
    Graph g;
    g.connect(nodes::CameraInput(mipi("cam0")), nodes::Output("a"));
    g.connect(nodes::CameraInput(mipi("cam1")), nodes::Output("b"));
    carried("two MIPI cameras in two components", std::move(g), node(mipi("cam0")));
  }
  {
    // The local cameras are opened in the graph's order: the USB camera is looked for first.
    Graph g;
    g.connect(nodes::CameraInput(usb("NV12", "usb-a")), nodes::Output("a"));
    g.connect(nodes::CameraInput(mipi("cam1")), nodes::Output("b"));
    opens_usb("a USB and a MIPI camera in two components", std::move(g), "usb-a");
  }
  carried("two MIPI cameras in one merge", merged({mipi("cam0"), mipi("cam1")}),
          node(mipi("cam0")));
  opens_usb("two USB cameras in one merge", merged({usb("NV12", "usb-a"), usb("NV12", "usb-b")}),
            "usb-a");
  {
    CameraInputOptions opt = mipi("cam1");
    opt.insert_queue = false; // KeepLatest at the Output's depth: carried into a merge
    carried("a merge: insert_queue = false and the default queue", merged({mipi("cam0"), opt}),
            node(mipi("cam0")));
  }
  {
    // A USB camera and an IP camera in one merge: the local camera is opened first (here: it is
    // not found), before the IP camera is connected (its URL listens nowhere).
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
    opens_usb("a USB and an IP camera in one merge", std::move(g), kId);
  }
  // A "MJPEG" camera: its JPEGs to an Output, or decoded by a SimaDecode behind it (its frames go
  // on as an IP camera's decoded ones, here into a Model).
  opens_usb("USB: MJPEG to an Output", to_output(nodes::CameraInput(usb("MJPEG"))), kId);
  {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::CameraInput(usb("MJPEG")));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    opens_usb("USB: MJPEG into a SimaDecode", std::move(g), kId);
    opens_usb("USB: MJPEG into a SimaDecode and a video sender",
              sent(usb("MJPEG"), nodes::SimaDecode(decode)), kId);
  }
  {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    decode.out_format = "NV16";
    Graph g;
    Graph chain;
    chain.add(nodes::CameraInput(usb("MJPEG")));
    chain.add(nodes::SimaDecode(decode));
    g.connect(chain, detector());
    opens_usb("USB: MJPEG into a SimaDecode (NV16) and a Model", std::move(g), kId);
  }
  {
    // dec_width, dec_height and dec_fps equal to the camera's are accepted: dec_fps = 30 states a
    // camera of 30000/1001 frames per second (a whole number, compared with the rate rounded).
    CameraInputOptions opt = usb("MJPEG");
    opt.framerate_num = 30000;
    opt.framerate_den = 1001;
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    decode.dec_width = 640;
    decode.dec_height = 480;
    decode.dec_fps = 30;
    Graph g;
    g.add(nodes::CameraInput(opt));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    opens_usb("USB: MJPEG into a SimaDecode stating the camera's size and rate", std::move(g), kId);
  }
  // A tap: the camera's JPEGs to an Output beside its SimaDecode, as an IP camera's units beside
  // its decoder. From the camera, from a Queue behind it, and through graphs::Branch.
  const auto tapped = [](bool queue) {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    std::shared_ptr<Node> from = nodes::CameraInput(usb("MJPEG"));
    if (queue) {
      std::shared_ptr<Node> behind = nodes::Queue();
      g.connect(from, behind);
      from = behind;
    }
    auto decoder = nodes::SimaDecode(decode);
    g.connect(from, decoder);
    g.connect(decoder, nodes::Output("frames"));
    g.connect(from, nodes::Output("jpegs"));
    return g;
  };
  opens_usb("USB: MJPEG to an Output beside a SimaDecode (a tap)", tapped(false), kId);
  opens_usb("USB: MJPEG to an Output beside a SimaDecode, from a Queue", tapped(true), kId);
  {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph branch = graphs::Branch("jpegs", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("jpegs_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode(decode));
    decoded_frames.add(nodes::Output("frames"));
    Graph source;
    source.add(nodes::CameraInput(usb("MJPEG")));
    Graph g;
    g.connect(source, branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    opens_usb("USB: MJPEG through graphs::Branch to an Output and a SimaDecode", std::move(g), kId);
  }
  {
    // Any other node between the camera and its decoder (a Queue is allowed).
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::CameraInput(usb("MJPEG")));
    g.add(nodes::JpegParse());
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    refused("USB: MJPEG, JpegParse in front of a SimaDecode", std::move(g),
            error_codes::kOptionOutOfRange, "node JpegParse",
            "it is fed a USB camera's JPEG frames, which go on this backend to Outputs or to a "
            "SimaDecode of type MJPEG (a Queue between them allowed)");
  }
}

// Two cameras of one buffer_name whose frames meet: refused as on GStreamer, before any camera is
// looked for, whatever else tells the two apart. Where they do not meet, or meet in a match, whose
// branches have names of their own, one name is fine.
void same_buffer_name() {
  const std::string text = "duplicate source buffer_name 'camera': the frames of CameraInput '";
  const auto refuses = [&text](const std::string& row, Graph g) {
    (void)sima_test::validated(g, error_codes::kPipelineShape, row);
    fails(row, std::move(g), error_codes::kPipelineShape,
          {text, "give each camera a", "buffer_name"});
  };
  refuses("two cameras of the default buffer_name in one merge", merged({mipi(), mipi()}));
  {
    CameraInputOptions left = usb("NV12", "usb-a");
    CameraInputOptions right = usb("NV12", "usb-b");
    left.buffer_name = right.buffer_name = "camera";
    refuses("two cameras of one buffer_name and two IDs in one merge", merged({left, right}));
  }
  refuses("two of three cameras, on two buses", merged({mipi(), mipi("cam1"), usb()}));
  {
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    const Graph into = detector();
    Graph g;
    for (const char* stream : {"left", "right"}) { // a name of the link's, not the camera's
      link.stream_id = stream;
      Graph chain;
      chain.add(nodes::CameraInput(mipi()));
      g.connect(chain, into, link);
    }
    refuses("two cameras of one buffer_name and two stream ids", std::move(g));
  }
  const auto accepts = [](const std::string& row, const Graph& g) {
    (void)sima_test::validated(g, "", row);
    std::cout << "[OK] " << row << "\n";
  };
  {
    Graph g;
    g.connect(nodes::CameraInput(mipi()), nodes::Output("a"));
    g.connect(nodes::CameraInput(mipi()), nodes::Output("b"));
    accepts("two cameras of one buffer_name, an Output each", g);
  }
  {
    OutputOptions options;
    options.match_within = std::chrono::milliseconds(20);
    const auto scene = nodes::Output("scene", options);
    Graph g;
    for (const char* name : {"left", "right"}) {
      const auto branch = nodes::Output(name);
      g.connect(nodes::CameraInput(mipi()), branch).connect(branch, scene);
    }
    accepts("two cameras of one buffer_name in a match", g);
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
  refused("USB: YUYV into a video sender", sent(usb("YUYV")), error_codes::kPipelineShape,
          "VideoSender to 127.0.0.1:9000",
          "the encoder takes NV12 frames (4:2:0), and node CameraInput '" + std::string(kId) +
              "' gives YUYV: use a camera or a camera format that gives NV12");
  {
    // A "MJPEG" camera into the Input of a graph that passes it to an Output: the Input is a
    // public boundary inside the graph, elided, so the camera's JPEGs go to that Output (carried;
    // a camera's JPEGs into a Model's stage are refused in unit_dataflow_camera_plan_test).
    Graph g;
    Graph chain;
    chain.add(nodes::CameraInput(usb("MJPEG")));
    g.connect(chain, detector());
    opens_usb("USB: MJPEG through a graph's Input to its Output", std::move(g), kId);
  }
  {
    // A tap whose decoder's frames go into a merge: refused as an IP camera's, before any camera
    // is looked for.
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    Graph branch = graphs::Branch("jpegs", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("jpegs_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode(decode));
    Graph other;
    other.add(nodes::CameraInput(usb("NV12", "usb-b")));
    Graph source;
    source.add(nodes::CameraInput(usb("MJPEG")));
    const Graph into = detector();
    Graph g;
    g.connect(other, into, link);
    g.connect(source, branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    g.connect(decoded_frames, into, link);
    refused("USB: MJPEG to an Output beside a SimaDecode whose frames go into a merge",
            std::move(g), error_codes::kPipelineShape, node(usb("MJPEG")),
            "it hands its access units to Outputs beside a decoder whose frames go into a merge "
            "of several cameras, and a tap beside the decoder is carried only for a camera of its "
            "own on this backend");
  }
  {
    // The JPEGs to Outputs at two places of a chain with no decoder: refused as an IP camera's.
    Graph g;
    auto camera = nodes::CameraInput(usb("MJPEG"));
    auto queue = nodes::Queue();
    g.connect(camera, nodes::Output("first"));
    g.connect(camera, queue);
    g.connect(queue, nodes::Output("second"));
    refused("USB: MJPEG to an Output and to another behind a Queue", std::move(g),
            error_codes::kPipelineShape, node(usb("MJPEG")),
            "it hands its access units to Outputs at two places of one chain with no decoder, and "
            "an encoded camera's Outputs on this backend are fed from one node");
  }
  {
    // A SimaDecode behind a USB camera that states another size or rate than the camera's.
    const auto decoded = [](const SimaDecodeOptions& decode) {
      CameraInputOptions opt = usb("MJPEG");
      opt.framerate_num = 30000;
      opt.framerate_den = 1001;
      Graph g;
      g.add(nodes::CameraInput(opt));
      g.add(nodes::SimaDecode(decode));
      g.add(nodes::Output());
      return g;
    };
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    decode.dec_width = 1280;
    decode.dec_height = 720;
    refused("USB: MJPEG into a SimaDecode of another size", decoded(decode),
            error_codes::kMediaCaps, "node SimaDecode",
            "option SimaDecodeOptions::dec_width, dec_height = 1280x720 is not the camera's frame "
            "size: its frames are 640x480 (CameraInput width, height)");
    decode.dec_width = 0;
    decode.dec_height = 0;
    decode.dec_fps = 29;
    refused("USB: MJPEG into a SimaDecode of another rate", decoded(decode),
            error_codes::kMediaCaps, "node SimaDecode",
            "option SimaDecodeOptions::dec_fps = 29 is not the camera's rate: it captures "
            "30000/1001 frames per second (CameraInput framerate_num, framerate_den)");
  }
  {
    // A "YUYV" camera's frames are uncompressed: no decoder takes them.
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::CameraInput(usb("YUYV")));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    fails("USB: YUYV into a SimaDecode", std::move(g), error_codes::kPipelineShape,
          {" is not carried by the Dataflow backend: the camera's frames are uncompressed (format "
           "\"YUYV\"): remove this decoder, or set format to \"MJPEG\" to decode the camera's "
           "JPEGs with it" +
           kHint});
  }
  // A YUYV camera merges with cameras of another format, each frame described by its own
  // camera's layout: the build goes on to open the cameras.
  merges("USB: a YUYV and an NV12 camera in one merge into an Output",
         merged({usb("NV12", "usb-a"), usb("YUYV", "usb-b")}));
  {
    // A pushed Input beside a YUYV camera that is not the merge's first: refused before any camera
    // is opened (no camera of these IDs exists), naming that camera.
    InputOptions in;
    in.payload_type = PayloadType::Image;
    in.format = FormatTag::NV12;
    in.width = 640;
    in.height = 480;
    Graph g;
    const Graph into = detector();
    for (const CameraInputOptions& opt : {usb("NV12", "usb-a"), usb("YUYV", "usb-b")}) {
      Graph chain;
      chain.add(nodes::CameraInput(opt));
      g.connect(chain, into);
    }
    Graph app("app_source");
    app.add(nodes::Input("app", in));
    g.connect(app, into);
    refused("USB: an NV12 and a YUYV camera and a pushed Input in one merge", std::move(g),
            error_codes::kPipelineShape, "Input [app]",
            "it joins a merge in which node CameraInput 'usb-b' gives YUYV frames (format "
            "\"YUYV\"), and a pushed Input of a merge on this backend takes NV12 frames");
  }
  {
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::CameraInput(usb("NV12")));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    fails("USB: NV12 into a SimaDecode", std::move(g), error_codes::kPipelineShape,
          {" is not carried by the Dataflow backend: the camera's JPEGs are decoded inside "
           "CameraInput on this backend with format \"NV12\" or \"NV16\": remove this decoder, "
           "or set format to \"MJPEG\" to decode them with it" +
           kHint});
  }
  {
    // GStreamer's node finds its camera when it is made: the build's refusal needs a connected
    // camera, and without one the node's own factory refuses.
    const std::vector<std::string> ids = usb_camera_ids();
    UsbCameraInputOptions opt;
    opt.camera_name = ids.empty() ? std::string(kId) : ids.front();
    opt.width = 640;
    opt.height = 480;
    if (ids.empty()) {
      std::string what;
      try {
        (void)nodes::UsbCameraInput(opt);
      } catch (const std::exception& e) {
        what = e.what();
      }
      require_contains(what, std::string("no USB camera with ID '") + kId + "'",
                       "UsbCameraInput without a camera");
      std::cout << "[OK] UsbCameraInput (no USB camera connected: its factory refuses)\n";
    } else {
      fails("UsbCameraInput", to_output(nodes::UsbCameraInput(opt)), error_codes::kPipelineShape,
            {"Graph::build: node UsbCameraInput",
             " is not carried by the Dataflow backend: it is the GStreamer backend's USB camera "
             "node; on this backend use nodes::CameraInput with CameraTransport::USB and the same "
             "camera ID" +
                 kHint});
    }
  }
  {
    // The source is named by its kind: a CameraInput, not RTSPInput.
    Graph g;
    g.add(nodes::CameraInput(mipi()));
    g.add(nodes::Input());
    g.add(nodes::Output());
    refused("a MIPI camera and a public Input", std::move(g), error_codes::kPipelineShape,
            "this graph", "it has a camera source (CameraInput) and a public Input");
  }
  // A MIPI camera merges with decoded cameras, each frame by its own camera's layout: the build
  // goes on to open the cameras.
  merges("a MIPI and a USB camera in one merge", merged({mipi("cam0"), usb()}));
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
    merges("a MIPI and an IP camera in one merge", std::move(g));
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
  same_buffer_name();
  // A size no camera gives (0 or odd), on either bus: refused from the options before any camera is
  // opened, with or without the camera library, in the same words.
  const auto odd_size = [](const std::string& row, const CameraInputOptions& opt) {
    const std::string size = std::to_string(opt.width) + "x" + std::to_string(opt.height);
    fails(row, to_output(nodes::CameraInput(opt)), error_codes::kMediaCaps,
          {"Graph::build: " + node(opt) + ": a frame size of " + size +
               ": a camera gives an even width and height, not 0",
           "Ask for an even width and height"});
  };
  {
    CameraInputOptions opt = mipi();
    opt.width = 1001;
    opt.height = 701;
    odd_size("MIPI: an odd size (1001x701)", opt);
    opt.width = 0;
    opt.height = 720;
    odd_size("MIPI: a width of 0", opt);
  }
  {
    CameraInputOptions opt = usb();
    opt.width = 641;
    odd_size("USB: an odd width (641x480)", opt);
  }
}

using Nodes = std::vector<std::shared_ptr<Node>>;
Graph chain(Graph source, const Nodes& nodes, const OutputOptions& out = {}) {
  for (const std::shared_ptr<Node>& node : nodes) {
    source.add(node);
  }
  source.add(nodes::Output("out", out));
  return source;
}

void image_node_rows() {
  const auto small = [] { return nodes::Resize({.width = 64, .height = 48}); };
  const auto rgb = [] { return nodes::ColorConvert({.output_format = ImageFormat::RGB}); };
  const auto usb_camera = [](const char* format) {
    Graph g;
    g.add(nodes::CameraInput(usb(format)));
    return g;
  };
  QueueOptions keep;
  keep.max_buffers = 2;
  Graph two = chain(usb_camera("NV12"), {small(), nodes::Queue(keep), rgb()});
  (void)sima_test::validated(two, "", "image Nodes: a Queue between two");
  opens_usb("image Nodes: a Queue between two", std::move(two), kId);
  opens_usb("image Nodes: YUYV frames", chain(usb_camera("YUYV"), {rgb(), small()}), kId);
  nodes::groups::RtspDecodedInputOptions rtsp;
  rtsp.url = "rtsp://127.0.0.1:9/cam";
  const auto gray = nodes::ColorConvert({.output_format = ImageFormat::GRAY8});
  FeatureHistogramOptions whole;
  whole.width = 1280;
  whole.height = 720;
  for (const Nodes& nodes :
       {Nodes{nodes::Resize({64, 48, ResizeInterpolation::BoxAverage})},
        Nodes{nodes::Resize({224, 224, ResizeInterpolation::Bilinear, ResizeFit::Contain})},
        Nodes{nodes::Resize({.width = 640, .height = 480, .max_input_width = 320})},
        Nodes{rgb(), gray, nodes::FeatureHistogram(whole)}}) {
    (void)sima_test::validated(chain(nodes::groups::RtspDecodedInput(rtsp), nodes), "",
                               "image Nodes: a camera of unknown size");
  }
  const std::string queue =
      "it drops frames, or stands behind a Model's stage or the last Node, and "
      "the Queue that decides what happens to a camera's decoded frames "
      "stands right behind the decoder";
  refused("image Nodes: a Queue behind the last",
          chain(usb_camera("NV12"), {small(), nodes::Queue(keep)}), error_codes::kPipelineShape,
          "node Queue", queue);
  keep.overflow_policy = OverflowPolicy::KeepLatest;
  refused("image Nodes: a Queue that drops between two",
          chain(usb_camera("NV12"), {small(), nodes::Queue(keep), rgb()}),
          error_codes::kPipelineShape, "node Queue", queue);
  OutputOptions dsp;
  dsp.placement = OutputPlacement::DSP;
  refused("image Nodes: placement DSP", chain(usb_camera("NV12"), {small()}, dsp),
          error_codes::kOptionOutOfRange, "option OutputOptions::placement = DSP of Output [out]",
          "this backend places there the results of a Node of the program's own only, not behind a "
          "camera, with RunOptions::output_memory Auto or ZeroCopy: copy the pulled tensor with "
          "Tensor::dsp()");
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_local_camera_plan_test", ([] {
                   carried_rows();
                   refused_rows();
                   image_node_rows();
                 }));
