#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "gst/GstInit.h"
#include "gst/GstLatestByStreamMux.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/runtime/EdgeRouter.h"
#include "pipeline/runtime/ExecutionGraphRuntime.h"
#include "pipeline/runtime/RunCore.h"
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
#include <thread>
#include <utility>
#include <vector>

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

  // Each graph starts its own model input sequence at zero. A model allocates new
  // output tensors, so no producer storage reaches the downstream sink.
  const auto through_model = [&](const credits::RealtimeFrameCreditLanePtr& lane,
                                 const std::string& stream = "camera") {
    using namespace simaai::neat;
    auto graph = runtime::RunCore::create_graph_compat();
    graph->graph_execution().pipelines.push_back(
        std::make_unique<runtime::PipelineSegmentRuntime>());
    auto input = first_frame(lane);
    input.stream_id = stream;
    graph->graph_sanitize_pipeline_input(0, input);
    const auto keys = credits::attached_realtime_frame_credits_from_sample(input);
    require(credits::alias_registered_realtime_frame_credits(keys, input, "model-input"),
            "could not register a model input alias");
    Sample output;
    output.kind = SampleKind::Tensor;
    output.tensor = Tensor::from_vector(std::vector<float>{1.0F}, {1}, TensorMemory::CPU);
    output.frame_id = input.frame_id;
    output.stream_id = input.stream_id;
    output.input_seq = input.input_seq;
    graph->graph_restore_stream_id_if_needed(0, output);
    return output;
  };
  const auto output_a = through_model(a);
  const auto output_b = through_model(b);
  require(!credits::release_registered_realtime_frame_credit({0, "camera", 0, 0},
                                                             "ambiguous-output", true),
          "a repeated stream, frame and input sequence must not identify a producer");
  const auto keys_b = credits::realtime_frame_credits_for_sample(output_b);
  require(credits::retain_realtime_frame_credits(keys_b, 1, "graph-fan-out"),
          "model output lost the producer credit");
  credits::release_realtime_frame_credits_for_sample(output_b, "graph-sink-pull");
  require(a->gate->inflight() == 1 && b->gate->inflight() == 1,
          "first model output branch released a credit too early");
  credits::release_realtime_frame_credits_without_output(keys_b, "graph-drop");
  require(a->gate->inflight() == 1 && b->gate->inflight() == 0,
          "out-of-order model completion released the wrong producer");
  const auto keys_a = credits::attached_realtime_frame_credits_from_sample(output_a);
  require(keys_a.size() == 1, "missing or duplicate producer credit on model output");
  credits::release_all_registered_realtime_frame_credits(keys_a.front().namespace_id, "graph-stop");
  require(a->gate->inflight() == 0 && b->gate->inflight() == 0,
          "model credits remained after graph stop");

  // An ambiguous public ID must not fall through to another stream's input sequence.
  auto other = credits::make_realtime_frame_credit_lane(1);
  const auto other_output = through_model(other, "other");
  const auto first_ns = credits::next_realtime_frame_credit_namespace();
  const auto second_ns = credits::next_realtime_frame_credit_namespace();
  require(a->gate->try_acquire() && b->gate->try_acquire() &&
              credits::register_realtime_frame_credit(first_ns, "camera", 0, a) &&
              credits::register_realtime_frame_credit(second_ns, "camera", 0, b),
          "could not register two admissions of camera frame zero");
  require(!credits::release_registered_realtime_frame_credit(
              {0, "camera", 0, other_output.input_seq}, "ambiguous-output", true) &&
              a->gate->inflight() == 1 && b->gate->inflight() == 1 && other->gate->inflight() == 1,
          "an ambiguous public ID released another stream's credit by input sequence");
  for (const auto ns : {first_ns, second_ns}) {
    credits::release_all_registered_realtime_frame_credits(ns, "graph-stop");
  }
  credits::release_realtime_frame_credits_for_sample(other_output, "graph-sink-pull");
  require(a->gate->inflight() == 0 && b->gate->inflight() == 0 && other->gate->inflight() == 0,
          "ambiguity check left a credit held");

  // A downstream realtime link can rename the stream before a second model.
  const auto renamed = through_model(a, "left");
  const auto attached = credits::attached_realtime_frame_credits_from_sample(renamed);
  require(credits::retain_realtime_frame_credits(attached, 1, "graph-fan-out"),
          "could not retain renamed model output");
  credits::release_realtime_frame_credits_for_sample(renamed, "graph-sink-pull");
  require(a->gate->inflight() == 1, "renamed stream released both fan-out branches");
  credits::release_realtime_frame_credits_for_sample(renamed, "graph-sink-pull");
  require(a->gate->inflight() == 0, "renamed stream did not release its last branch");

  const auto left = through_model(a, "left");
  const auto right = through_model(b, "right");
  credits::release_realtime_frame_credits_for_sample(left, "graph-sink-pull");
  require(a->gate->inflight() == 0 && b->gate->inflight() == 1,
          "a second release by input sequence consumed another chain's credit");
  credits::release_realtime_frame_credits_for_sample(right, "graph-sink-pull");

  // The application pulls EveryFrame on each dispatch but leaves Latest unread.
  using namespace simaai::neat;
  auto graph = runtime::RunCore::create_graph_compat();
  auto& execution = graph->graph_execution();
  const auto every = OutputOptions::EveryFrame(2);
  const auto latest = OutputOptions::Latest();
  execution.sinks[1] = std::make_shared<runtime::GraphSinkQueue>(2, &every);
  execution.sinks[2] = std::make_shared<runtime::GraphSinkQueue>(1, &latest);
  runtime::EdgeRouter router(execution);
  using Target = runtime::DownstreamTarget;
  const std::vector<Target> targets{{Target::Kind::GraphSink, 1}, {Target::Kind::GraphSink, 2}};
  for (int frame = 0; frame < 100; ++frame) {
    auto output = through_model(a);
    output.pts_ns = frame * kFrameDuration;
    require(router.dispatch_to_targets(targets, std::move(output), {}, {}),
            "model fan-out dispatch failed");
    require(a->gate->inflight() == 1, "Latest released the EveryFrame branch too");
    const auto pulled = graph->graph_pull(1, 0);
    require(pulled.has_value(), "EveryFrame output was lost");
    require(credits::attached_realtime_frame_credits_from_sample(*pulled).empty(),
            "a pulled output kept an admission another Run would reuse");
    require(a->gate->inflight() == 0, "unread Latest output held the only admission credit");
  }
  const auto last = graph->graph_pull(2, 0);
  require(last && last->pts_ns == 99 * kFrameDuration, "Latest lost the newest model result");

  // Replacing one Latest frame and pulling the next must not release either
  // EveryFrame reference, even when both sources publish frame zero.
  require(router.dispatch_to_targets(targets, through_model(a), {}, {}) &&
              router.dispatch_to_targets(targets, through_model(b), {}, {}),
          "could not queue both model outputs");
  require(graph->graph_pull(2, 0).has_value(), "missing Latest frame");
  require(a->gate->inflight() == 1 && b->gate->inflight() == 1,
          "Latest replacement or pull released an EveryFrame reference twice");
  require(graph->graph_pull(1, 0) && graph->graph_pull(1, 0) && a->gate->inflight() == 0 &&
              b->gate->inflight() == 0,
          "EveryFrame pulls did not release both credits");

  // A copy under sink pressure keeps each frame's own admission, even when both sources
  // publish frame zero.
  runtime::EdgeRouterCallbacks copying;
  copying.prepare_sink_sample = [](runtime::GraphSinkQueue::Delivery, Sample& sample, std::size_t,
                                   std::size_t) { sample.tensor = sample.tensor->clone(); };
  const std::vector<Target> every_frame{{Target::Kind::GraphSink, 1}};
  require(router.dispatch_to_targets(every_frame, through_model(a), {}, copying) &&
              router.dispatch_to_targets(every_frame, through_model(b), {}, copying),
          "could not queue copied model outputs");
  require(graph->graph_pull(1, 0) && graph->graph_pull(1, 0) && a->gate->inflight() == 0 &&
              b->gate->inflight() == 0,
          "a pressure copy lost the frame's admission");
}

// Keep the parent from draining the child until its one-slot output queue
// drops one of two frames whose stream and frame IDs coincide.
void check_child_output_drop(simaai::neat::OverflowPolicy policy) {
  using namespace simaai::neat;
  namespace credits = pipeline_internal;
  const auto image = [] {
    return sample_from_tensors({make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB)});
  };
  Graph graph;
  graph.add(nodes::Input("image"));
  graph.add(nodes::Output());
  RunOptions options;
  options.queue_depth = 1;
  options.overflow_policy = policy;
  const auto seed = image();
  const auto plan = runtime::compile_public_graph(graph, options, seed);
  require(plan.pipeline_segments.size() == 1, "expected one image processing segment");
  auto parent = runtime::RunCore::create_graph_compat();
  auto pipe = std::make_unique<runtime::PipelineSegmentRuntime>();
  pipe->seg = plan.pipeline_segments.front();
  pipe->seg.boundary.graph_internal_output = true;
  pipe->run_options = options;
  parent->graph_execution().pipelines.push_back(std::move(pipe));
  std::string error;
  const bool started = parent->ensure_graph_pipeline_built(0, seed, &error);
  require(started, "credit test segment failed to build: " + error);
  const auto child = parent->graph_execution().pipelines.front()->run_core;
  require(child != nullptr, "credit test segment has no child");
  const auto push = [&](int index) {
    auto lane = credits::make_realtime_frame_credit_lane(1);
    auto sample = image();
    sample.stream_id = "camera";
    sample.frame_id = 0;
    sample.pts_ns = index * kFrameDuration;
    const auto ns = credits::next_realtime_frame_credit_namespace();
    require(lane->gate->try_acquire() &&
                credits::register_realtime_frame_credit(ns, sample.stream_id, 0, lane),
            "child queue registration failed");
    credits::attach_realtime_frame_credit_to_sample(sample, {ns, sample.stream_id, 0});
    parent->graph_sanitize_pipeline_input(0, sample);
    require(child->push_pipeline_sample(sample), "child queue input refused");
    return lane;
  };
  const auto wait_for = [](auto predicate) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate() && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return predicate();
  };
  const auto first = push(0);
  require(wait_for([&] { return child->outputs_ready.load() == 1; }),
          "first frame never reached the child queue");
  require(first->gate->inflight() == 1, "child consumed a credit before the sink pulled");
  const auto second = push(1);
  const bool latest = policy == OverflowPolicy::KeepLatest;
  const auto& dropped = latest ? first : second;
  const auto& retained = latest ? second : first;
  require(wait_for(
              [&] { return child->outputs_dropped.load() == 1 && dropped->gate->inflight() == 0; }),
          "child drop did not return the discarded frame's credit");
  require(retained->gate->inflight() == 1, "child released a queued frame's credit");
  Sample output;
  require(child->pull(3000, output) == PullStatus::Ok, "missing retained child output");
  require(credits::attached_realtime_frame_credits_from_sample(output).size() == 1,
          "retained child output lost its producer");
  credits::release_realtime_frame_credits_for_sample(output, "graph-sink-pull");
  require(retained->gate->inflight() == 0, "credit did not return at the terminal sink");
  output = {};
  parent->close();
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
      check_child_output_drop(simaai::neat::OverflowPolicy::DropIncoming);
      check_child_output_drop(simaai::neat::OverflowPolicy::KeepLatest);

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
