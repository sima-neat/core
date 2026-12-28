#include "nodes/common/Output.h"
#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/JpegDecode.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoScale.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/ImageDecode.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/HttpSource.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/H264Packetize.h"
#include "nodes/sima/PCIeSrc.h"
#include "gst/GstHelpers.h"
#include "gst/internal/GstParseLaunch.h"

#include "test_utils.h"

#include <gst/gst.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static simaai::neat::CameraInputOptions manual_camera_controls() {
  simaai::neat::CameraInputOptions opt;
  opt.auto_exposure = false;
  opt.exposure_time_us = 5000;
  opt.analogue_gain = 2.0F;
  opt.digital_gain = 1.25F;
  opt.auto_white_balance = false;
  opt.color_gains = std::pair<float, float>{256.0F, 320.5F};
  return opt;
}

static void require_camera_option_error(simaai::neat::CameraInputOptions opt,
                                        const std::string& fragment) {
  require_neat_error([&] { (void)simaai::neat::nodes::CameraInput(opt); },
                     "misconfig.option_out_of_range", fragment);
  require_neat_error([&] { (void)simaai::neat::nodes::CameraInputWithCaptureBuffers(opt, 0); },
                     "misconfig.option_out_of_range", fragment);
  require_neat_error([&] { (void)simaai::neat::nodes::CameraInputWithCaptureBuffers(opt, 32); },
                     "misconfig.option_out_of_range", fragment);
}

static void check_camera_controls() {
  constexpr const char* kControlProperties[] = {"ae-enable",     "awb-enable",   "exposure-time",
                                                "analogue-gain", "digital-gain", "colour-gains"};
  const std::string plain = simaai::neat::nodes::CameraInput()->backend_fragment(0);
  for (const char* property : kControlProperties) {
    require(plain.find(property) == std::string::npos,
            std::string("CameraInput must leave unset camera controls to libcamera: ") + property);
  }

  // Every requested control reaches libcamerasrc, in a fixed order, before the capsfilter.
  const auto manual = manual_camera_controls();
  const std::string expected = "libcamerasrc name=n4_camera_src ae-enable=false awb-enable=false "
                               "exposure-time=5000 analogue-gain=2 digital-gain=1.25 "
                               "colour-gains=\"<(float)256,(float)320.5>\" ! capsfilter";
  require_contains(simaai::neat::nodes::CameraInput(manual)->backend_fragment(4), expected,
                   "CameraInput manual controls fragment");
  require_contains(
      simaai::neat::nodes::CameraInputWithCaptureBuffers(manual, 0)->backend_fragment(4), expected,
      "CameraInputWithCaptureBuffers manual controls fragment");

  // Automatic modes alone, true and false, and one family without the other.
  simaai::neat::CameraInputOptions auto_only;
  auto_only.auto_exposure = true;
  auto_only.auto_white_balance = true;
  const std::string auto_fragment =
      simaai::neat::nodes::CameraInput(auto_only)->backend_fragment(0);
  require_contains(auto_fragment, "n0_camera_src ae-enable=true awb-enable=true ! capsfilter",
                   "CameraInput explicit automatic modes");
  simaai::neat::CameraInputOptions disable_only;
  disable_only.auto_exposure = false;
  disable_only.auto_white_balance = false;
  require_contains(simaai::neat::nodes::CameraInput(disable_only)->backend_fragment(0),
                   "n0_camera_src ae-enable=false awb-enable=false ! capsfilter",
                   "CameraInput automatic modes switched off without manual values");
  simaai::neat::CameraInputOptions wb_only;
  wb_only.auto_white_balance = false;
  wb_only.color_gains = std::pair<float, float>{256.0F, 384.0F};
  const std::string wb_fragment = simaai::neat::nodes::CameraInput(wb_only)->backend_fragment(0);
  require_contains(wb_fragment,
                   "n0_camera_src awb-enable=false colour-gains=\"<(float)256,(float)384>\" ! ",
                   "CameraInput white balance alone");
  require(wb_fragment.find("ae-enable") == std::string::npos &&
              wb_fragment.find("exposure-time") == std::string::npos,
          "CameraInput must not set exposure controls the application left unset");
  simaai::neat::CameraInputOptions exposure_only;
  exposure_only.auto_exposure = false;
  exposure_only.exposure_time_us = 33000;
  require_contains(simaai::neat::nodes::CameraInput(exposure_only)->backend_fragment(0),
                   "n0_camera_src ae-enable=false exposure-time=33000 ! capsfilter",
                   "CameraInput exposure without gains");

  // Lowest accepted values: 1 us, gains of 1 and colour gains of 0 pass through unchanged.
  simaai::neat::CameraInputOptions lowest = manual;
  lowest.exposure_time_us = 1;
  lowest.analogue_gain = 1.0F;
  lowest.digital_gain = 1.0F;
  lowest.color_gains = std::pair<float, float>{0.0F, 0.0F};
  require_contains(simaai::neat::nodes::CameraInput(lowest)->backend_fragment(0),
                   "exposure-time=1 analogue-gain=1 digital-gain=1 "
                   "colour-gains=\"<(float)0,(float)0>\" ! capsfilter",
                   "CameraInput lowest accepted control values");
  if (simaai::neat::element_property_exists("libcamerasrc", "buffer-count")) {
    require_contains(
        simaai::neat::nodes::CameraInputWithCaptureBuffers(manual, 32)->backend_fragment(4),
        "buffer-count=32 ae-enable=false", "CameraInputWithCaptureBuffers controls with buffers");
  }

  // A value without its automatic mode switched off, and values out of range, are refused.
  auto opt = manual;
  opt.auto_exposure.reset();
  require_camera_option_error(
      opt, "CameraInput: exposure_time_us=5000 requires auto_exposure=false (got unset)");
  opt.auto_exposure = true;
  require_camera_option_error(
      opt, "CameraInput: exposure_time_us=5000 requires auto_exposure=false (got true)");
  opt.exposure_time_us.reset();
  require_camera_option_error(
      opt, "CameraInput: analogue_gain=2 requires auto_exposure=false (got true)");
  opt.analogue_gain.reset();
  require_camera_option_error(
      opt, "CameraInput: digital_gain=1.25 requires auto_exposure=false (got true)");
  opt = manual;
  opt.auto_white_balance.reset();
  require_camera_option_error(
      opt, "CameraInput: color_gains=(256, 320.5) requires auto_white_balance=false (got unset)");
  opt = manual;
  opt.auto_white_balance = true;
  require_camera_option_error(
      opt, "CameraInput: color_gains=(256, 320.5) requires auto_white_balance=false (got true)");
  opt = manual;
  opt.exposure_time_us = 0;
  require_camera_option_error(opt, "CameraInput: exposure_time_us=0 is out of range");
  opt.exposure_time_us = -1;
  require_camera_option_error(opt, "CameraInput: exposure_time_us=-1 is out of range");
  opt = manual;
  opt.analogue_gain = 0.5F;
  require_camera_option_error(opt, "CameraInput: analogue_gain=0.5 is out of range");
  opt.analogue_gain = std::nextafter(1.0F, 0.0F);
  require_camera_option_error(opt, "CameraInput: analogue_gain=0.99999994 is out of range");
  opt = manual;
  opt.digital_gain = std::nextafter(1.0F, 0.0F);
  require_camera_option_error(opt, "CameraInput: digital_gain=0.99999994 is out of range");
  opt = manual;
  opt.digital_gain = std::numeric_limits<float>::quiet_NaN();
  require_camera_option_error(opt, "CameraInput: digital_gain=nan is out of range");
  opt = manual;
  opt.color_gains = std::pair<float, float>{256.0F, -1.0F};
  require_camera_option_error(opt, "CameraInput: color_gains=(256, -1) is out of range");
  opt.color_gains = std::pair<float, float>{std::numeric_limits<float>::infinity(), 1.0F};
  require_camera_option_error(opt, "CameraInput: color_gains=(inf, 1) is out of range");

  // The rendered fragment parses, and libcamerasrc holds each typed value before start.
  require(simaai::neat::element_exists("libcamerasrc"), "libcamerasrc factory not registered");
  auto parsed = simaai::neat::gst::parse_launch(
      simaai::neat::nodes::CameraInput(manual)->backend_fragment(4) + " ! fakesink");
  require(!parsed.had_error() && parsed.get() != nullptr,
          "CameraInput controls fragment did not parse: " + std::string(parsed.error_message()));
  GstElement* src = gst_bin_get_by_name(GST_BIN(parsed.get()), "n4_camera_src");
  require(src != nullptr, "libcamerasrc missing from the parsed camera fragment");
  gboolean ae = TRUE;
  gboolean awb = TRUE;
  gint exposure = 0;
  gfloat analogue = 0.0F;
  gfloat digital = 0.0F;
  g_object_get(src, "ae-enable", &ae, "awb-enable", &awb, "exposure-time", &exposure,
               "analogue-gain", &analogue, "digital-gain", &digital, nullptr);
  GValue gains = G_VALUE_INIT;
  g_value_init(&gains, GST_TYPE_ARRAY);
  g_object_get_property(G_OBJECT(src), "colour-gains", &gains);
  const bool gains_ok = gst_value_array_get_size(&gains) == 2 &&
                        G_VALUE_HOLDS_FLOAT(gst_value_array_get_value(&gains, 0)) &&
                        G_VALUE_HOLDS_FLOAT(gst_value_array_get_value(&gains, 1)) &&
                        g_value_get_float(gst_value_array_get_value(&gains, 0)) == 256.0F &&
                        g_value_get_float(gst_value_array_get_value(&gains, 1)) == 320.5F;
  g_value_unset(&gains);
  gst_object_unref(src);
  require(!ae && !awb, "libcamerasrc did not receive the automatic modes");
  require(exposure == 5000, "libcamerasrc did not receive exposure-time");
  require(analogue == 2.0F && digital == 1.25F, "libcamerasrc did not receive the gains");
  require(gains_ok, "libcamerasrc did not receive colour-gains as two floats, red then blue");
}

static const char* decoder_element_name() {
  return "neatdecoder";
}

int main() {
  try {
    auto caps = simaai::neat::nodes::CapsNV12SysMem(128, 64, 30);
    require_contains(caps->backend_fragment(3), "capsfilter name=n3_caps",
                     "Caps fragment missing name");

    auto fs = simaai::neat::nodes::FileInput("path.jpg");
    require_contains(fs->backend_fragment(1), "filesrc name=n1_filesrc", "FileInput name mismatch");

    auto jd = simaai::neat::nodes::JpegDecode();
    require_contains(jd->backend_fragment(2), "jpegdec name=n2_jpegdec",
                     "JpegDecode name mismatch");

    auto q = simaai::neat::nodes::Queue();
    require_contains(q->backend_fragment(5), "queue name=n5_queue", "Queue name mismatch");
    require(q->backend_fragment(5) == "queue name=n5_queue",
            "Default Queue fragment must remain unchanged");

    simaai::neat::QueueOptions latest_queue_options;
    latest_queue_options.max_buffers = 1;
    latest_queue_options.overflow_policy = simaai::neat::OverflowPolicy::KeepLatest;
    auto latest_queue = simaai::neat::nodes::Queue(latest_queue_options);
    require_contains(latest_queue->backend_fragment(5), "max-size-buffers=1",
                     "Configured Queue buffer limit missing");
    require_contains(latest_queue->backend_fragment(5), "max-size-bytes=0 max-size-time=0",
                     "Configured Queue must disable byte and time limits");
    require_contains(latest_queue->backend_fragment(5), "leaky=downstream",
                     "KeepLatest Queue leak direction mismatch");
    require(dynamic_cast<simaai::neat::Queue*>(latest_queue.get()) != nullptr,
            "Configured Queue must retain the concrete Queue type");

    simaai::neat::QueueOptions incoming_queue_options;
    incoming_queue_options.overflow_policy = simaai::neat::OverflowPolicy::DropIncoming;
    auto incoming_queue = simaai::neat::nodes::Queue(incoming_queue_options);
    require_contains(incoming_queue->backend_fragment(5), "leaky=upstream",
                     "DropIncoming Queue leak direction mismatch");

    bool invalid_queue_depth_threw = false;
    try {
      simaai::neat::QueueOptions invalid_queue_options;
      invalid_queue_options.max_buffers = 0;
      (void)simaai::neat::nodes::Queue(invalid_queue_options);
    } catch (const std::invalid_argument&) {
      invalid_queue_depth_threw = true;
    }
    require(invalid_queue_depth_threw, "Queue must reject a non-positive buffer limit");

    auto vc = simaai::neat::nodes::VideoConvert();
    require_contains(vc->backend_fragment(6), "videoconvert name=n6_videoconvert",
                     "VideoConvert name mismatch");

    auto vs = simaai::neat::nodes::VideoScale();
    require_contains(vs->backend_fragment(7), "videoscale name=n7_videoscale",
                     "VideoScale name mismatch");

    auto video_rate_factory = &simaai::neat::nodes::VideoRate;
    auto vr = video_rate_factory();
    require_contains(vr->backend_fragment(8), "videorate name=n8_videorate",
                     "VideoRate name mismatch");
    require_contains(vr->backend_fragment(8), "drop-only=true",
                     "VideoRate must drop only by default");

    auto demux = simaai::neat::nodes::VideoTrackSelect(0);
    require_contains(demux->backend_fragment(4), "qtdemux name=n4_demux", "QtDemux name mismatch");

    auto rtsp = simaai::neat::nodes::RTSPInput("rtsp://example", 200, true);
    require_contains(rtsp->backend_fragment(1), "rtspsrc name=n1_rtspsrc",
                     "RTSPInput name mismatch");

    // Live sources declare it; the graph cannot pace them.
    require(rtsp->is_live_source(), "RTSPInput must be a live source");
    require(simaai::neat::nodes::CameraInput()->is_live_source(),
            "CameraInput must be a live source");
    require(simaai::neat::nodes::CameraInputWithCaptureBuffers({}, 0)->is_live_source(),
            "CameraInput with capture buffers (Python camera_input) must be a live source");
    require(simaai::neat::nodes::PCIeSrc()->is_live_source(), "PCIeSrc must be a live source");
    simaai::neat::HttpSourceOptions http_opt;
    http_opt.location = "http://example.test/stream.mjpg";
    require(!simaai::neat::nodes::HttpSource(http_opt)->is_live_source(),
            "HttpSource must not be live unless is_live is set");
    http_opt.is_live = true;
    require(simaai::neat::nodes::HttpSource(http_opt)->is_live_source(),
            "HttpSource with is_live must be a live source");
    require(!fs->is_live_source(), "FileInput must not be a live source");

    simaai::neat::CameraInputOptions cam_opt;
    require(!cam_opt.allow_cpu_fallback, "CameraInput must default to strict device zero-copy");

    bool invalid_capture_count_threw = false;
    try {
      (void)simaai::neat::nodes::CameraInputWithCaptureBuffers(cam_opt, 129);
    } catch (const std::invalid_argument&) {
      invalid_capture_count_threw = true;
    }
    require(invalid_capture_count_threw,
            "CameraInput must reject values above the Neat provider limit");

    simaai::neat::CameraInputOptions fallback_cam_opt = cam_opt;
    fallback_cam_opt.allow_cpu_fallback = true;
    auto camera_factory = &simaai::neat::nodes::CameraInput;
    auto cam = camera_factory(fallback_cam_opt);
    require_contains(cam->backend_fragment(0), "libcamerasrc name=n0_camera_src",
                     "CameraInput source missing");
    require_contains(cam->backend_fragment(0), "neatcamerabridge name=n0_camera_bridge",
                     "CameraInput fallback bridge missing");
    require(cam->backend_fragment(0).find(" buffer-size=") == std::string::npos,
            "CameraInput bridge should derive buffer size from actual camera buffers");
    require_contains(cam->backend_fragment(0), "capsfilter name=n0_camera_caps",
                     "CameraInput capsfilter missing");
    require(cam->backend_fragment(0).find("neatcamerabridge name=n0_camera_bridge") <
                cam->backend_fragment(0).find("queue name=n0_camera_queue"),
            "CameraInput bridge must negotiate allocation before the queue");
    require_contains(cam->backend_fragment(0), "copy-allowed=true",
                     "CameraInput fallback bridge should allow copies");
    require(cam->backend_fragment(0).find("num-buffers=") == std::string::npos,
            "CameraInput queue depth must not cap the fallback copy pool");
    // Neat never lends memory to the camera: no capture-pool negotiation knobs.
    require(cam->backend_fragment(0).find("external-buffer-mode") == std::string::npos,
            "CameraInput must not ask libcamerasrc to import Neat buffers");
    require(cam->backend_fragment(0).find("capture-min-buffers=") == std::string::npos,
            "CameraInput must not propose a capture pool");

    if (simaai::neat::element_property_exists("libcamerasrc", "buffer-count")) {
      auto deep_cam = simaai::neat::nodes::CameraInputWithCaptureBuffers(fallback_cam_opt, 32);
      require_contains(deep_cam->backend_fragment(2), "buffer-count=32",
                       "CameraInput capture queue depth was not applied to libcamerasrc");
      require(deep_cam->backend_fragment(2).find("num-buffers=") == std::string::npos,
              "CameraInput capture depth must not cap the fallback copy pool");
    }

    fallback_cam_opt.queue_depth = 256;
    auto deep_queue_cam = simaai::neat::nodes::CameraInput(fallback_cam_opt);
    require_contains(deep_queue_cam->backend_fragment(3), "max-size-buffers=256",
                     "CameraInput must preserve queue depths above the bridge preallocation limit");
    require(deep_queue_cam->backend_fragment(3).find("num-buffers=") == std::string::npos,
            "CameraInput queue depth must remain independent of bridge preallocation");

    auto strict_cam = simaai::neat::nodes::CameraInput(cam_opt);
    require(strict_cam->backend_fragment(1).find("external-buffer-mode") == std::string::npos,
            "CameraInput strict mode must not depend on libcamerasrc importing Neat buffers");
    require_contains(strict_cam->backend_fragment(1), "neatcamerabridge name=n1_camera_bridge",
                     "CameraInput strict bridge missing");
    require_contains(strict_cam->backend_fragment(1), "copy-allowed=false",
                     "CameraInput strict bridge must reject copies");
    if (!simaai::neat::element_exists("neatcamerabridge")) {
      throw std::runtime_error("private neatcamerabridge factory not registered");
    }
    check_camera_controls();

    auto depay = simaai::neat::nodes::H264Depacketize(97);
    require_contains(depay->backend_fragment(2), "rtph264depay name=n2_depay",
                     "Depay fragment mismatch");
    require_contains(depay->backend_fragment(2), "payload=97", "Depay payload mismatch");
    require(depay->backend_fragment(2).find("width=(int)[") == std::string::npos,
            "Depay without explicit caps should not emit open-ended width ranges");
    auto depay_partial = simaai::neat::nodes::H264Depacketize(
        97, /*h264_parse_config_interval=*/1, /*h264_fps=*/30,
        /*h264_width=*/1280, /*h264_height=*/-1, /*enforce_h264_caps=*/true);
    bool depay_partial_threw = false;
    try {
      (void)depay_partial->backend_fragment(2);
    } catch (const std::exception& e) {
      depay_partial_threw =
          std::string(e.what()).find("require width, height, and fps") != std::string::npos;
    }
    require(depay_partial_threw, "Partial H264 caps should throw an actionable error");

    auto h265_depay = simaai::neat::nodes::H265Depacketize(98, 30);
    const std::string h265_fragment = h265_depay->backend_fragment(4);
    require_contains(h265_fragment, "encoding-name=H265", "H265 RTP caps missing");
    require_contains(h265_fragment, "payload=98", "H265 payload mismatch");
    require_contains(h265_fragment, "rtph265depay name=n4_depay", "H265 depay missing");
    require_contains(h265_fragment, "h265parse name=n4_h265parse", "H265 parser missing");
    require_contains(h265_fragment, "config-interval=-1",
                     "H265 parser should repeat parameter sets on random access pictures");
    require_contains(h265_fragment, "stream-format=(string)byte-stream",
                     "H265 byte-stream caps missing");
    require_contains(h265_fragment, "alignment=(string)au", "H265 AU caps missing");
    require_contains(h265_fragment, "framerate=(fraction)30/1",
                     "H265 configured source FPS missing");
    require(h265_depay->element_names(4).size() == 4U,
            "H265Depacketize element_names size mismatch");
    const auto* h265_spec_provider =
        dynamic_cast<simaai::neat::OutputSpecProvider*>(h265_depay.get());
    require(h265_spec_provider != nullptr, "H265Depacketize should provide output spec");
    const auto h265_spec = h265_spec_provider->output_spec({});
    require(h265_spec.media_type == "video/x-h265", "H265 media type mismatch");
    require(h265_spec.format == "H265", "H265 format mismatch");
    require(h265_spec.fps_num == 30 && h265_spec.fps_den == 1, "H265 FPS mismatch");

    auto dec = simaai::neat::nodes::H264Decode(2, "NV12");
    const std::string dec_expect = std::string(decoder_element_name()) + " name=n1_decoder";
    require_contains(dec->backend_fragment(1), dec_expect, "Decode fragment mismatch");

    auto enc = simaai::neat::nodes::H264EncodeSima(64, 64, 30, 400, "baseline", "4.0");
    require_contains(enc->backend_fragment(0), "neatencoder name=n0_encoder",
                     "Encode fragment mismatch");

    simaai::neat::H264ParseOptions opt;
    opt.enforce_caps = true;
    opt.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
    auto parse = simaai::neat::nodes::H264Parse(opt);
    require_contains(parse->backend_fragment(3), "h264parse name=n3_h264parse",
                     "Parse fragment mismatch");
    require_contains(parse->backend_fragment(3), "capsfilter name=n3_h264_caps",
                     "Parse capsfilter missing");

    auto pay = simaai::neat::nodes::H264Packetize(96, 1);
    require_contains(pay->backend_fragment(9), "rtph264pay name=pay0", "Pay fragment mismatch");
    // 1228-byte IPv4 packets cross a 1280-byte MTU path; GStreamer's 1400-byte default does not.
    require_contains(pay->backend_fragment(9), " mtu=1200 ", "Pay must fit a 1280-byte path MTU");

    auto sink = simaai::neat::nodes::Output();
    require_contains(sink->backend_fragment(0), "appsink name=mysink", "Output fragment mismatch");

    auto idec = simaai::neat::nodes::ImageDecode();
    require_contains(idec->backend_fragment(2), "decodebin name=n2_decodebin",
                     "ImageDecode fragment mismatch");

    bool has_sw = simaai::neat::element_exists("x264enc") ||
                  simaai::neat::element_exists("openh264enc") ||
                  simaai::neat::element_exists("avenc_h264");
    if (has_sw) {
      auto sw = simaai::neat::nodes::H264EncodeSW(400);
      const std::string fragment = sw->backend_fragment(1);
      require_contains(fragment, "name=n1_swenc", "H264EncodeSW name mismatch");
      if (!simaai::neat::element_exists("x264enc") && simaai::neat::element_exists("openh264enc")) {
        require_contains(fragment, "videoconvert name=n1_swenc_convert",
                         "H264EncodeSW OpenH264 converter name mismatch");
        require_contains(fragment, "capsfilter name=n1_swenc_i420 caps=\"video/x-raw,format=I420\"",
                         "H264EncodeSW OpenH264 input mismatch");
        const auto names = sw->element_names(1);
        require(names == std::vector<std::string>{"n1_swenc_convert", "n1_swenc_i420", "n1_swenc"},
                "H264EncodeSW OpenH264 element names mismatch");
      }
    }

    std::cout << "[OK] unit_nodes_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
