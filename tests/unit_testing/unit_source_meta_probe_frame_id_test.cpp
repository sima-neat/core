#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "gst/GstInit.h"
#include "gst/GstLatestByStreamMux.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/TensorUtil.h"
#include "test_main.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gstsimaaitensorbuffer_meta.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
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
  simaai::neat::graph_build_internal::SourceSimaMetaProbeCtx ctx;
  ctx.element_name = stage;
  ctx.buffer_name = stage;
  GstPadProbeInfo info{};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = buffer.release();
  const auto result =
      simaai::neat::graph_build_internal::source_sima_meta_probe_cb(nullptr, &info, &ctx);
  buffer.reset(GST_PAD_PROBE_INFO_BUFFER(&info));
  require(result == GST_PAD_PROBE_OK, "source metadata probe rejected a buffer");
  require(bool(buffer), std::string("probe dropped the buffer at ") + stage);
  require(GST_MINI_OBJECT_REFCOUNT_VALUE(buffer.get()) == 1,
          std::string("probe left extra buffer references at ") + stage);
}

void measure_source_meta_probe() {
  constexpr int kFields = 40;
  constexpr int kWarmup = 128;
  constexpr int kIterations = 2048;
  BufferPtr frame = make_frame(0);
  GstStructure* structure = add_sima_meta(frame.get());
  gst_structure_set(structure, "frame-id", G_TYPE_INT64, gint64(42), nullptr);
  run_probe(frame, "perf-source");
  auto* meta = gst_buffer_get_custom_meta(frame.get(), "GstSimaMeta");
  structure = gst_custom_meta_get_structure(meta);
  const int extra_fields = kFields - gst_structure_n_fields(structure);
  require(extra_fields > 0, "source metadata exceeds the timing fixture");
  for (int i = 0; i < extra_fields; ++i) {
    const std::string name = "perf-field-" + std::to_string(i);
    gst_structure_set(structure, name.c_str(), G_TYPE_INT, i, nullptr);
  }
  for (int i = 0; i < kWarmup; ++i)
    run_probe(frame, "perf-source");

  simaai::neat::graph_build_internal::SourceSimaMetaProbeCtx ctx;
  ctx.element_name = "perf-source";
  ctx.buffer_name = "perf-source";
  GstPadProbeInfo info{};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  const auto start = std::chrono::steady_clock::now();
  bool valid = true;
  for (int i = 0; i < kIterations; ++i) {
    info.data = frame.release();
    const auto result =
        simaai::neat::graph_build_internal::source_sima_meta_probe_cb(nullptr, &info, &ctx);
    frame.reset(GST_PAD_PROBE_INFO_BUFFER(&info));
    valid = valid && result == GST_PAD_PROBE_OK && frame &&
            GST_MINI_OBJECT_REFCOUNT_VALUE(frame.get()) == 1;
  }
  const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start);
  const auto ns_per_probe = elapsed.count() / kIterations;
  require(valid, "source metadata probe rejected, dropped, or retained a buffer during timing");
  meta = gst_buffer_get_custom_meta(frame.get(), "GstSimaMeta");
  structure = meta ? gst_custom_meta_get_structure(meta) : nullptr;
  gint value = -1;
  require(structure && gst_structure_n_fields(structure) == kFields &&
              gst_structure_get_int(structure, "perf-field-0", &value) && value == 0,
          "source metadata probe changed an unrelated custom field");
  std::cout << "[PERF] source_sima_meta_probe fields=" << gst_structure_n_fields(structure)
            << " iterations=" << kIterations << " ns_per_probe=" << ns_per_probe << "\n";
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

void check_independent_source_credits() {
  namespace credits = simaai::neat::pipeline_internal;
  const auto first_frame = [](const credits::RealtimeFrameCreditLanePtr& lane) {
    BufferPtr frame = make_frame(0);
    gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64, gint64(0), nullptr);
    run_probe(frame, "camera");
    simaai::neat::Sample sample;
    sample.kind = simaai::neat::SampleKind::Tensor;
    sample.frame_id = read_ids(frame.get()).sample;
    sample.stream_id = "camera";
    GstSample* holder = gst_sample_new(frame.get(), nullptr, nullptr, nullptr);
    auto& tensor = sample.tensor.emplace();
    tensor.dtype = simaai::neat::TensorDType::UInt8;
    tensor.shape = {2, 2};
    tensor.storage = credits::make_gst_sample_storage(holder);
    gst_sample_unref(holder);
    const auto id = credits::next_realtime_frame_credit_namespace();
    require(lane->gate->try_acquire() && credits::register_realtime_frame_credit(
                                             id, sample.stream_id, sample.frame_id, lane),
            "source credit registration failed");
    credits::attach_realtime_frame_credit_to_sample(sample,
                                                    {id, sample.stream_id, sample.frame_id});
    return sample;
  };
  auto a = credits::make_realtime_frame_credit_lane(1);
  auto b = credits::make_realtime_frame_credit_lane(1);
  const auto first = first_frame(a);
  const auto second = first_frame(b);
  require(first.frame_id == 0 && second.frame_id == 0, "camera IDs must be source-local");
  credits::release_realtime_frame_credits_for_sample(second, "graph-sink-pull");
  require(a->gate->inflight() == 1 && b->gate->inflight() == 0,
          "pulling one source released another source's frame credit");
  require(credits::retain_realtime_frame_credits(credits::realtime_frame_credits_for_sample(first),
                                                 1, "graph-fan-out"),
          "could not retain the second branch's credit");
  credits::release_realtime_frame_credits_for_sample(first, "graph-sink-pull");
  require(a->gate->inflight() == 1, "first branch released the last branch's credit");
  credits::release_realtime_frame_credits_for_sample(first, "graph-sink-pull");
  require(a->gate->inflight() == 0, "first source retained its frame credit");
}

// The stream mux of a fused realtime ingress: every decoded frame passes it before the first
// probed stage.
BufferPtr run_stream_mux(GstElement* src, GstElement* sink, BufferPtr frame) {
  require(gst_app_src_push_buffer(GST_APP_SRC(src), frame.release()) == GST_FLOW_OK,
          "stream mux input push failed");
  GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 5 * GST_SECOND);
  require(sample != nullptr, "stream mux produced no frame");
  BufferPtr out(gst_buffer_ref(gst_sample_get_buffer(sample)), gst_buffer_unref);
  gst_sample_unref(sample);
  return out;
}

} // namespace

RUN_TEST(
    "unit_source_meta_probe_frame_id_test", ([] {
      simaai::neat::gst_init_once();
      require(simaai::gst::tensor_buffer_register_meta(),
              "TensorBuffer metadata registration failed");
      measure_source_meta_probe();
      check_independent_source_credits();

      // Frames without a usable ID, bare or with an invalid source frame ID, take one new
      // ID at the first probed stage and keep it at the second.
      std::int64_t previous = -1;
      struct Stamp {
        std::optional<gint64> stage;
        std::optional<bool> valid;
        std::optional<gint64> source;
      };
      const Stamp invalid[] = {
          {}, {kStageId, false, 0}, {-1, {}, {}}, {kStageId, true, -1}, {kStageId, true, {}}, {}};
      for (const auto& stamp : invalid) {
        BufferPtr frame = make_frame(0);
        if (stamp.stage) {
          auto* meta = add_sima_meta(frame.get());
          gst_structure_set(meta, "frame-id", G_TYPE_INT64, *stamp.stage, nullptr);
          if (stamp.valid)
            gst_structure_set(meta, "sample-frame-id-valid", G_TYPE_BOOLEAN, *stamp.valid, nullptr);
          if (stamp.source)
            gst_structure_set(meta, "sample-frame-id", G_TYPE_INT64, *stamp.source, nullptr);
        }
        run_probe(frame, "preproc");
        const FrameIds first = read_ids(frame.get());
        require(first.source >= 0 && first.sample == first.source &&
                    first.stage == stamp.stage.value_or(first.source),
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
        gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64, kDecoderFirstId + i,
                          "timestamp", G_TYPE_UINT64, GST_BUFFER_PTS(frame.get()), nullptr);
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
      GstElement* mux_pipeline = gst_pipeline_new("frame-id-stream-mux");
      GstElement* mux_src = gst_element_factory_make("appsrc", nullptr);
      GstElement* mux = gst_element_factory_make("neatlatestbystreammux", nullptr);
      GstElement* mux_sink = gst_element_factory_make("appsink", nullptr);
      require(mux_pipeline && mux_src && mux && mux_sink,
              "failed to create the stream mux pipeline");
      GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "GRAY8", "width",
                                          G_TYPE_INT, 2, "height", G_TYPE_INT, 2, nullptr);
      g_object_set(mux_src, "format", GST_FORMAT_TIME, "caps", caps, nullptr);
      gst_caps_unref(caps);
      g_object_set(mux_sink, "sync", FALSE, "enable-last-sample", FALSE, nullptr);
      gst_bin_add_many(GST_BIN(mux_pipeline), mux_src, mux, mux_sink, nullptr);
      GstPad* mux_pad = gst_element_request_pad_simple(mux, "sink_0");
      GstPad* src_pad = gst_element_get_static_pad(mux_src, "src");
      require(mux_pad && src_pad && gst_pad_link(src_pad, mux_pad) == GST_PAD_LINK_OK &&
                  gst_element_link(mux, mux_sink) == TRUE,
              "failed to link the stream mux pipeline");
      gst_object_unref(src_pad);
      gst_object_unref(mux_pad);
      require(gst_element_set_state(mux_pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
              "stream mux pipeline did not start");
      for (int i = 0; i < kFrames; ++i) {
        BufferPtr frame = make_frame(i);
        gst_structure_set(add_sima_meta(frame.get()), "frame-id", G_TYPE_INT64, kDecoderFirstId + i,
                          nullptr);
        simaai::neat::SampleTimingOverrides timing;
        timing.pts_ns = GST_BUFFER_PTS(frame.get());
        require(simaai::neat::write_sample_timing_to_gst_buffer(frame.get(), timing) &&
                    read_ids(frame.get()).sample == -1,
                "decoder timing did not mark the source frame id invalid");
        frame = run_stream_mux(mux_src, mux_sink, std::move(frame));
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
