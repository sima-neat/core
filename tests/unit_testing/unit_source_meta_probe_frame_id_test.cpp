#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "gst/GstLatestByStreamMux.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "test_main.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gstsimaaitensorbuffer_meta.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace {

using BufferPtr = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;

constexpr int kFrames = 4;
constexpr GstClockTime kFrameDuration = 33 * GST_MSECOND;
constexpr gint64 kDecoderFirstId = 0;
constexpr gint64 kSourceFirstId = 2000;
constexpr gint64 kStageId = 7;

struct FrameIds {
  gint64 stage = -1;
  gint64 source = -1;
  std::int64_t sample = -1;
};

BufferPtr make_frame(int index) {
  BufferPtr buffer(gst_buffer_new_allocate(nullptr, 4, nullptr), gst_buffer_unref);
  require(bool(buffer), "frame allocation failed");
  GST_BUFFER_PTS(buffer.get()) = index * kFrameDuration;
  return buffer;
}

GstStructure* add_sima_meta(GstBuffer* buffer) {
  GstCustomMeta* meta = gst_buffer_add_custom_meta(buffer, "GstSimaMeta");
  require(meta != nullptr, "GstSimaMeta is not registered");
  return gst_custom_meta_get_structure(meta);
}

void run_probe(BufferPtr& buffer, const char* stage) {
  buffer.reset(
      simaai::neat::session_test::run_source_sima_meta_probe_for_test(buffer.release(), stage));
  require(bool(buffer), std::string("probe dropped the buffer at ") + stage);
  require(GST_MINI_OBJECT_REFCOUNT_VALUE(buffer.get()) == 1,
          std::string("probe left extra buffer references at ") + stage);
}

FrameIds read_ids(GstBuffer* buffer) {
  FrameIds ids;
  GstCustomMeta* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  require(meta != nullptr, "probe left no GstSimaMeta");
  const GstStructure* s = gst_custom_meta_get_structure(meta);
  (void)gst_structure_get_int64(s, "frame-id", &ids.stage);
  gboolean valid = FALSE;
  if (gst_structure_get_boolean(s, "sample-frame-id-valid", &valid) == TRUE && valid == TRUE) {
    (void)gst_structure_get_int64(s, "sample-frame-id", &ids.source);
  }
  simaai::neat::Sample sample;
  sample.frame_id = ids.stage;
  simaai::neat::restore_sample_timing_from_gst_buffer(buffer, &sample);
  ids.sample = sample.frame_id;
  return ids;
}

// The stream mux of a fused realtime ingress: every decoded frame passes it before the first
// probed stage.
BufferPtr run_stream_mux(GstElement* pipeline, BufferPtr frame) {
  GstElement* src = gst_bin_get_by_name(GST_BIN(pipeline), "src");
  GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
  require(src && sink, "stream mux pipeline has no appsrc or appsink");
  require(gst_app_src_push_buffer(GST_APP_SRC(src), frame.release()) == GST_FLOW_OK,
          "stream mux input push failed");
  GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 5 * GST_SECOND);
  require(sample != nullptr, "stream mux produced no frame");
  BufferPtr out(gst_buffer_ref(gst_sample_get_buffer(sample)), gst_buffer_unref);
  gst_sample_unref(sample);
  gst_object_unref(sink);
  gst_object_unref(src);
  return out;
}

} // namespace

RUN_TEST("unit_source_meta_probe_frame_id_test", ([] {
           gst_init(nullptr, nullptr);
           require(simaai::gst::tensor_buffer_register_meta(),
                   "TensorBuffer metadata registration failed");

           // Frames without a usable ID, bare or with an invalid source frame ID, take one new
           // ID at the first probed stage and keep it at the second.
           std::int64_t previous = -1;
           for (int i = 0; i < kFrames; ++i) {
             BufferPtr frame = make_frame(i);
             const bool stage_stamped = i % 2 == 1;
             if (stage_stamped) {
               gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64, kStageId,
                                 "sample-frame-id-valid", G_TYPE_BOOLEAN, FALSE, "sample-frame-id",
                                 G_TYPE_INT64, gint64(0), nullptr);
             }
             run_probe(frame, "preproc");
             const FrameIds first = read_ids(frame.get());
             require(first.source >= 0 && first.sample == first.source &&
                         first.stage == (stage_stamped ? kStageId : first.source),
                     "first probed stage did not assign one frame id");
             require(previous < 0 || first.source == previous + 1,
                     "a source frame consumed more than one frame id");
             previous = first.source;
             run_probe(frame, "mla");
             const FrameIds second = read_ids(frame.get());
             require(second.stage == first.stage && second.source == first.source &&
                         second.sample == first.sample,
                     "second probed stage assigned another frame id");
           }

           // A decoder stamps frame-id and no source frame ID; two probed stages follow it.
           for (int i = 0; i < kFrames; ++i) {
             BufferPtr frame = make_frame(i);
             gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64,
                               kDecoderFirstId + i, "timestamp", G_TYPE_UINT64,
                               GST_BUFFER_PTS(frame.get()), nullptr);
             for (const char* stage : {"preproc", "mla"}) {
               run_probe(frame, stage);
               const FrameIds ids = read_ids(frame.get());
               require(ids.stage == kDecoderFirstId + i && ids.source == kDecoderFirstId + i &&
                           ids.sample == kDecoderFirstId + i,
                       std::string("decoded frame id changed after ") + stage);
             }
             simaai::neat::Sample sample;
             simaai::neat::restore_sample_timing_from_gst_buffer(frame.get(), &sample);
             require(sample.pts_ns == static_cast<std::int64_t>(i * kFrameDuration),
                     "probe changed the frame timestamp");
           }

           // A valid source frame ID wins over a different stage frame-id, as at the output.
           for (int i = 0; i < kFrames; ++i) {
             BufferPtr frame = make_frame(i);
             gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64, kStageId,
                               "sample-frame-id-valid", G_TYPE_BOOLEAN, TRUE, "sample-frame-id",
                               G_TYPE_INT64, kSourceFirstId + i, nullptr);
             run_probe(frame, "preproc");
             const FrameIds ids = read_ids(frame.get());
             require(ids.stage == kStageId && ids.source == kSourceFirstId + i &&
                         ids.sample == kSourceFirstId + i,
                     "source frame id was replaced");
           }

           // Fused realtime ingress: the decoder timing probe writes timing without a frame ID,
           // which marks the source frame ID invalid, and the stream mux then sets it from the
           // decoder's frame-id.
           require(simaai::neat::register_latest_by_stream_mux(), "stream mux registration failed");
           GstElement* mux_pipeline = gst_parse_launch(
               "appsrc name=src format=time caps=video/x-raw,format=GRAY8,width=2,height=2 ! "
               "mux.sink_0 neatlatestbystreammux name=mux ! "
               "appsink name=sink sync=false enable-last-sample=false",
               nullptr);
           require(mux_pipeline != nullptr &&
                       gst_element_set_state(mux_pipeline, GST_STATE_PLAYING) !=
                           GST_STATE_CHANGE_FAILURE,
                   "stream mux pipeline did not start");
           for (int i = 0; i < kFrames; ++i) {
             BufferPtr frame = make_frame(i);
             gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64,
                               kDecoderFirstId + i, nullptr);
             simaai::neat::SampleTimingOverrides timing;
             timing.pts_ns = GST_BUFFER_PTS(frame.get());
             require(simaai::neat::write_sample_timing_to_gst_buffer(frame.get(), timing) &&
                         read_ids(frame.get()).sample == -1,
                     "decoder timing did not mark the source frame id invalid");
             frame = run_stream_mux(mux_pipeline, std::move(frame));
             for (const char* stage : {"preproc", "mla"}) {
               run_probe(frame, stage);
               const FrameIds ids = read_ids(frame.get());
               require(ids.stage == kDecoderFirstId + i && ids.source == kDecoderFirstId + i &&
                           ids.sample == kDecoderFirstId + i,
                       std::string("fused decoded frame id changed after ") + stage);
             }
           }
           gst_element_set_state(mux_pipeline, GST_STATE_NULL);
           gst_object_unref(mux_pipeline);
         }));
