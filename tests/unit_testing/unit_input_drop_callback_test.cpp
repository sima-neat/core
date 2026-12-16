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
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;

struct Frame {
  Sample sample;
  GstMemory* memory = nullptr; // Payload memory of a GstSample-backed frame.
};

// A square RGB frame with its own identity. A held frame keeps its payload in a GstSample, as a
// frame pulled from another pipeline does; InputStream then forwards that buffer without a copy.
Frame rgb_frame(int size, std::int64_t frame_id, bool held) {
  Frame frame;
  const auto bytes = std::size_t(size * size * 3);
  if (held) {
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, bytes, nullptr);
    gst_buffer_memset(buffer, 0, 0, bytes);
    GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "width",
                                        G_TYPE_INT, size, "height", G_TYPE_INT, size, nullptr);
    GstSample* gst_sample = gst_sample_new(buffer, caps, nullptr, nullptr);
    frame.memory = gst_buffer_peek_memory(buffer, 0);
    gst_caps_unref(caps);
    gst_buffer_unref(buffer);
    frame.sample = sample_from_tensors(TensorList{from_gst_sample(gst_sample)});
    gst_sample_unref(gst_sample);
  } else {
    auto tensor =
        Tensor::from_vector(std::vector<uint8_t>(bytes), {size, size, 3}, TensorMemory::CPU);
    tensor.layout = TensorLayout::HWC;
    tensor.semantic.image = ImageSpec{ImageType::RGB, ""};
    frame.sample = sample_from_tensors(TensorList{tensor});
  }
  frame.sample.frame_id = frame_id;
  frame.sample.stream_id = "camera0";
  frame.sample.port_name = "frames";
  return frame;
}

// Describing a drop never throws; the fields it cannot fill stay unknown. The first record of a
// call needs no reserved room; a later one without reserved room is skipped, not thrown.
void records_are_best_effort() {
  Sample undescribable;
  undescribable.kind = SampleKind::Tensor;
  undescribable.frame_id = 41;
  const InputDropInfo info =
      pipeline_internal::describe_dropped_input(undescribable, "overflow_drop_incoming", "default");
  require(info.kind == SampleKind::Tensor && info.frame_id == 41 &&
              info.reason == "overflow_drop_incoming" && info.stream_id == "default" &&
              info.port_name == "default",
          "a record keeps the dropped Sample's kind and identity");
  require(info.media_type.empty() && info.format.empty() && info.width == -1 && info.height == -1 &&
              info.depth == -1,
          "a payload that cannot be described must leave the media fields unknown");

  pipeline_internal::InputDropRecords records;
  records.add(InputDropInfo(info));
  records.add(InputDropInfo(info));
  records.reserve_one();
  InputDropInfo third = info;
  third.frame_id = 43;
  records.add(std::move(third));
  std::vector<std::int64_t> reported;
  records.report([&](const InputDropInfo& dropped) {
    reported.push_back(dropped.frame_id);
    throw std::runtime_error("on_input_drop test exception");
  });
  require(reported == std::vector<std::int64_t>{41, 43} && records.empty(),
          "report must call the callback once per kept record, in order, and clear");
}

// An input waiting for a format change is reported with its own identity when a later input
// cancels or replaces it, on both the copy and the held-buffer queueing path. A flush applies
// the newest input and reports only the one it replaces. Closing the stream releases a waiting
// input without a report.
void pending_format_change_drops(bool held) {
  const SampleSpec spec = derive_sample_spec_or_throw(rgb_frame(4, 0, held).sample);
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
  options.copy_input = !held;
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

  require(stream.try_push_message(rgb_frame(4, 0, held).sample), "first frame must be pushed");
  require(stream.try_push_message(rgb_frame(8, 1, held).sample),
          "a new size must wait for stability");
  require(drops.empty() && stream.stats().dropped_frames == 1,
          "a waiting input is counted but not reported as dropped");
  require(stream.try_push_message(rgb_frame(4, 2, held).sample), "the current size must be pushed");
  require(drops.size() == 1 && drops[0].reason == "pending_regime_cancelled" &&
              drops[0].frame_id == 1 && drops[0].width == 8 && drops[0].height == 8 &&
              drops[0].kind == SampleKind::TensorSet && drops[0].stream_id == "camera0" &&
              drops[0].port_name == "frames",
          "returning to the current size must report the cancelled input");

  require(stream.try_push_message(rgb_frame(8, 3, held).sample),
          "a new size must wait for stability");
  require(stream.try_push_message(rgb_frame(12, 4, held).sample),
          "a throwing callback must not change the admission result");
  require(drops.size() == 2 && drops[1].reason == "pending_regime_overwrite" &&
              drops[1].frame_id == 3 && drops[1].width == 8,
          "a newer waiting input must report the one it replaces");
  // With stability_frames 2, the second input of the new size applies it. That flush pushes
  // this newest input; the input it replaces is the one reported, and the flushed input is
  // neither counted nor reported.
  const Frame applied = rgb_frame(12, 5, held);
  require(stream.try_push_message(applied.sample), "a stable new size must be applied");
  require(drops.size() == 3 && drops[2].reason == "pending_regime_overwrite" &&
              drops[2].frame_id == 4 && drops[2].width == 12 &&
              stream.stats().renegotiations == 1 && stream.stats().dropped_frames == 3,
          "applying a new size reports only the waiting input the newest one replaces");

  // A raw image waiting for a format change is reported as a Tensor without an identity.
  require(stream.try_push(cv::Mat(20, 20, CV_8UC3, cv::Scalar(0, 0, 0))),
          "a new image size must wait for stability");
  require(stream.try_push_message(rgb_frame(12, 6, held).sample),
          "the current size must be pushed");
  require(drops.size() == 4 && drops[3].reason == "pending_regime_cancelled" &&
              drops[3].kind == SampleKind::Tensor && drops[3].frame_id == -1 &&
              drops[3].width == 20 && drops[3].height == 20,
          "a cancelled raw image must be reported with its own geometry");

  require(stream.try_push_message(rgb_frame(16, 7, held).sample),
          "a new size must wait for stability");
  // Every counted input is dropped: four were reported and the last one is still waiting.
  require(stream.stats().dropped_frames == 5, "every waiting input is counted");

  // The pushed frames reach the sink in order: 0, 2, the applied frame 5, then 6. A held frame
  // is forwarded without a copy.
  GstMemory* applied_memory = nullptr;
  for (int i = 0; i < 3; ++i) {
    GstSample* out = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), GST_SECOND);
    require(out != nullptr, "a pushed frame must reach the sink");
    if (i == 2)
      applied_memory = gst_buffer_peek_memory(gst_sample_get_buffer(out), 0);
    gst_sample_unref(out);
  }
  require((applied_memory == applied.memory) == held,
          "a held frame must be queued and applied without a copy");

  stream.close();
  require(drops.size() == 4, "closing the stream releases a waiting input without a report");
}

} // namespace

RUN_TEST("unit_input_drop_callback_test", [] {
  gst_init_once();
  records_are_best_effort();
  pending_format_change_drops(false);
  pending_format_change_drops(true);
});
