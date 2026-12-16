#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "gst/internal/ElementCapability.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"

#include "test_utils.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

std::string int_problem(GObjectClass* klass, const char* property, gint value) {
  GValue v = G_VALUE_INIT;
  g_value_init(&v, G_TYPE_INT);
  g_value_set_int(&v, value);
  std::string problem = simaai::neat::internal::property_assignment_problem(klass, property, v);
  g_value_unset(&v);
  return problem;
}

void check_property_assignment() {
  using simaai::neat::internal::ElementClassRef;
  require(ElementClassRef("not-a-real-factory").get() == nullptr,
          "an unknown factory must give no element class");
  require(ElementClassRef(nullptr).get() == nullptr, "a null factory must give no element class");

  const ElementClassRef source("videotestsrc");
  require(source.get() != nullptr, "videotestsrc element class missing");
  require(int_problem(source.get(), "num-buffers", 5).empty(),
          "a writable int property refused an int inside its range");
  require_contains(int_problem(source.get(), "num-buffers", -5), "outside the property's range",
                   "an int below the property's minimum was accepted");
  require_contains(int_problem(source.get(), "not-a-real-property", 1), "no such property",
                   "an unknown property was accepted");

  GValue f = G_VALUE_INIT;
  g_value_init(&f, G_TYPE_FLOAT);
  g_value_set_float(&f, 5.0F);
  const std::string wrong_type =
      simaai::neat::internal::property_assignment_problem(source.get(), "num-buffers", f);
  g_value_unset(&f);
  require_contains(wrong_type, "takes gint, not gfloat", "a float was accepted by an int property");

  const ElementClassRef queue("queue");
  require(queue.get() != nullptr, "queue element class missing");
  GValue level = G_VALUE_INIT;
  g_value_init(&level, G_TYPE_UINT);
  g_value_set_uint(&level, 1U);
  const std::string read_only = simaai::neat::internal::property_assignment_problem(
      queue.get(), "current-level-buffers", level);
  g_value_unset(&level);
  require_contains(read_only, "read-only", "a read-only property was accepted");
}

} // namespace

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
    check_property_assignment();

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
