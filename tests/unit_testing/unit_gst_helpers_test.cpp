#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"

#include "test_utils.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <iostream>
#include <memory>
#include <stdexcept>

int main() {
  try {
    simaai::neat::gst_init_once();
    simaai::neat::gst_init_once();

    require(simaai::neat::element_exists("identity"), "identity element missing");
    simaai::neat::require_element("identity", "unit_gst_helpers_test");
    require(simaai::neat::element_property_exists("videotestsrc", "num-buffers"),
            "lazy-loaded videotestsrc property was not discovered");
    require(simaai::neat::element_property_exists("videotestsrc", "num-buffers"),
            "element property discovery changed across repeated calls");
    require(!simaai::neat::element_property_exists("videotestsrc", "not-a-real-property"),
            "element property discovery accepted an unknown property");

    require(!simaai::neat::element_exists("not-a-real-element"),
            "element_exists accepted an unknown factory");
    require(!simaai::neat::element_property_exists("not-a-real-element", "num-buffers"),
            "element property discovery accepted an unknown factory");
    require(simaai::neat::factory_plugin_path("not-a-real-element").empty(),
            "factory_plugin_path returned a path for an unknown factory");
    std::string refusal;
    try {
      simaai::neat::require_element("not-a-real-element", "unit_gst_helpers_test");
    } catch (const std::runtime_error& e) {
      refusal = e.what();
    }
    require(refusal == "unit_gst_helpers_test: required GStreamer element not found: "
                       "not-a-real-element",
            "require_element refusal mismatch: " + refusal);

    const char* desc =
        "videotestsrc num-buffers=1 ! video/x-raw,format=NV12,width=16,height=16,framerate=30/1 ! "
        "appsink name=mysink emit-signals=false sync=false max-buffers=1 drop=true";
    GError* err = nullptr;
    GstElement* pipeline = gst_parse_launch(desc, &err);
    require(pipeline != nullptr, "gst_parse_launch failed");
    if (err)
      g_error_free(err);

    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "mysink");
    require(sink != nullptr, "appsink not found");

    gst_element_set_state(pipeline, GST_STATE_PLAYING);

    GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 2 * GST_SECOND);
    require(sample != nullptr, "failed to pull sample");

    simaai::neat::pipeline_internal::SampleHolder holder(sample);
    std::string map_err;
    require(simaai::neat::pipeline_internal::map_video_frame_read(holder, map_err),
            "map_video_frame_read failed: " + map_err);

    GstCaps* caps = gst_sample_get_caps(sample);
    auto caps_str = simaai::neat::pipeline_internal::gst_caps_to_string_safe(caps);
    require(!caps_str.empty(), "caps string empty");

    gst_sample_unref(sample);
    gst_object_unref(sink);
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);

    std::cout << "[OK] unit_gst_helpers_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
