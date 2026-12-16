#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/Run.h"
#include "pipeline/Tensor.h"
#include "pipeline/TensorAdapters.h"
#include "pipeline/internal/InputDropReport.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "gst/GstInit.h"
#include "nodes/io/Input.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <opencv2/core.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;

Sample rgb_frame(int width, int height, std::int64_t frame_id) {
  auto tensor = Tensor::from_vector(std::vector<uint8_t>(std::size_t(width * height * 3)),
                                    {height, width, 3}, TensorMemory::CPU);
  tensor.layout = TensorLayout::HWC;
  tensor.semantic.image = ImageSpec{ImageType::RGB, ""};
  Sample sample = sample_from_tensors(TensorList{tensor});
  sample.frame_id = frame_id;
  sample.stream_id = "camera0";
  sample.port_name = "frames";
  return sample;
}

// Recording a drop never throws, even when no room was reserved or the payload cannot be
// described; the fields it cannot fill stay unknown.
void records_are_best_effort() {
  pipeline_internal::InputDropRecords records;
  Sample undescribable;
  undescribable.kind = SampleKind::Tensor;
  undescribable.frame_id = 41;
  records.add(undescribable, "overflow_drop_incoming", "default");
  require(records.empty(), "a record without reserved room must be skipped, not thrown");

  records.reserve_one();
  records.add(undescribable, "overflow_drop_incoming", "default");
  std::vector<InputDropInfo> reported;
  int calls = 0;
  records.report([&](const InputDropInfo& info) {
    ++calls;
    reported.push_back(info);
    throw std::runtime_error("on_input_drop test exception");
  });
  require(calls == 1 && records.empty(), "report must call the callback once and clear");
  const auto& info = reported.front();
  require(info.kind == SampleKind::Tensor && info.frame_id == 41 &&
              info.reason == "overflow_drop_incoming" && info.stream_id == "default" &&
              info.port_name == "default",
          "a record keeps the dropped Sample's kind and identity");
  require(info.media_type.empty() && info.format.empty() && info.width == -1 && info.height == -1 &&
              info.depth == -1,
          "a payload that cannot be described must leave the media fields unknown");
}

// An input waiting for a format change is reported with its own identity when a later input
// cancels or replaces it. Closing the stream releases a waiting input without a report.
void pending_format_change_drops() {
  const SampleSpec spec = derive_sample_spec_or_throw(rgb_frame(2, 2, 0));
  GstElement* pipeline = gst_pipeline_new("input-drop-callback");
  GstElement* source = GST_ELEMENT(
      g_object_new(GST_TYPE_APP_SRC, "format", GST_FORMAT_TIME, "is-live", TRUE, nullptr));
  GstElement* sink = GST_ELEMENT(
      g_object_new(GST_TYPE_APP_SINK, "sync", FALSE, "enable-last-sample", FALSE, nullptr));
  gst_bin_add_many(GST_BIN(pipeline), source, sink, nullptr);
  require(gst_element_link(source, sink), "link format-change fixture");
  gst_object_ref(source);
  gst_object_ref(sink);
  GstCaps* caps = caps_from_spec(spec);
  gst_app_src_set_caps(GST_APP_SRC(source), caps);
  gst_caps_unref(caps);

  InputOptions input;
  // A cv::Mat is read as RGB, the frames' format, so a new image size is a geometry change.
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  InputStreamOptions options;
  options.copy_input = true;
  options.require_device_visible_input = false;
  options.teardown_policy = pipeline_internal::InputStreamTeardownPolicy::MustReachNull;
  options.dynamic_capability = InputStreamOptions::DynamicCapability::FullyDynamic;
  options.stability_frames = 2;
  std::vector<InputDropInfo> drops;
  options.on_input_drop = [&](const InputDropInfo& info) {
    drops.push_back(info);
    if (info.frame_id == 3)
      throw std::runtime_error("on_input_drop test exception");
  };
  auto stream = InputStream::create(pipeline, source, sink, spec, input, options, {}, nullptr);
  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "start format-change fixture");

  require(stream.try_push_message(rgb_frame(2, 2, 0)), "first frame must be pushed");
  require(stream.try_push_message(rgb_frame(4, 4, 1)), "a new size must wait for stability");
  require(drops.empty() && stream.stats().dropped_frames == 1,
          "a waiting input is counted but not reported as dropped");
  require(stream.try_push_message(rgb_frame(2, 2, 2)), "the current size must be pushed");
  require(drops.size() == 1 && drops[0].reason == "pending_regime_cancelled" &&
              drops[0].frame_id == 1 && drops[0].width == 4 && drops[0].height == 4 &&
              drops[0].kind == SampleKind::TensorSet && drops[0].stream_id == "camera0" &&
              drops[0].port_name == "frames",
          "returning to the current size must report the cancelled input");

  require(stream.try_push_message(rgb_frame(4, 4, 3)), "a new size must wait for stability");
  require(stream.try_push_message(rgb_frame(6, 6, 4)),
          "a throwing callback must not change the admission result");
  require(drops.size() == 2 && drops[1].reason == "pending_regime_overwrite" &&
              drops[1].frame_id == 3 && drops[1].width == 4,
          "a newer waiting input must report the one it replaces");
  require(stream.try_push_message(rgb_frame(6, 6, 5)), "a stable new size must be applied");
  require(drops.size() == 3 && drops[2].reason == "pending_regime_overwrite" &&
              drops[2].frame_id == 4 && drops[2].width == 6 && stream.stats().renegotiations == 1,
          "applying a new size reports the waiting input the newest one replaces");

  // A raw image waiting for a format change is reported as a Tensor without an identity.
  require(stream.try_push(cv::Mat(10, 10, CV_8UC3, cv::Scalar(0, 0, 0))),
          "a new image size must wait for stability");
  require(stream.try_push_message(rgb_frame(6, 6, 6)), "the current size must be pushed");
  require(drops.size() == 4 && drops[3].reason == "pending_regime_cancelled" &&
              drops[3].kind == SampleKind::Tensor && drops[3].frame_id == -1 &&
              drops[3].width == 10 && drops[3].height == 10,
          "a cancelled raw image must be reported with its own geometry");

  require(stream.try_push_message(rgb_frame(8, 8, 7)), "a new size must wait for stability");
  require(stream.stats().dropped_frames == 5, "every waiting input is counted");
  stream.close();
  require(drops.size() == 4, "closing the stream releases a waiting input without a report");
}

} // namespace

RUN_TEST("unit_input_drop_callback_test", [] {
  gst_init_once();
  records_are_best_effort();
  pending_format_change_drops();
});
