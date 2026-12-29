#include "gst/GstInit.h"
#include "pipeline/graph/GraphDetail.h"
#include "test_main.h"

#include <gstsimaaitensorbuffer_meta.h>

#include <array>
#include <limits>
#include <set>

namespace {
using namespace simaai::neat;
using namespace simaai::gst;
using Buffer = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;

Buffer buffer() {
  return Buffer(gst_buffer_new_allocate(nullptr, 4, nullptr), gst_buffer_unref);
}

GstStructure* legacy_header(GstBuffer* buffer, gint64 frame, const char* stream) {
  auto* meta = gst_buffer_add_custom_meta(buffer, "GstSimaMeta");
  require(meta != nullptr, "legacy timing header");
  auto* structure = gst_custom_meta_get_structure(meta);
  gst_structure_set(structure, "frame-id", G_TYPE_INT64, frame, nullptr);
  if (stream)
    gst_structure_set(structure, "stream-id", G_TYPE_STRING, stream, nullptr);
  // These fields have never overridden the timing observer's frame/stream key.
  gst_structure_set(structure, "input-seq", G_TYPE_INT64, gint64(8), "orig-input-seq", G_TYPE_INT64,
                    gint64(9), "orig-stream-id", G_TYPE_STRING, "other-stream", "sample-frame-id",
                    G_TYPE_INT64, gint64(10), nullptr);
  return structure;
}

TensorBufferPublicationOwner publication() {
  TensorBufferPublishContract contract;
  contract.stage_key = "timing-parity";
  contract.physical_outputs.push_back({0, 4, "arena"});
  TensorBufferPublishLogicalOutput tensor;
  tensor.logical_index = tensor.physical_index = tensor.memory_index = 0;
  tensor.backend_output_index = tensor.route_slot = 0;
  tensor.logical_name = tensor.backend_name = "output";
  tensor.segment_name = "arena";
  tensor.size_bytes = 4;
  tensor.dtype = SIMA_TENSOR_SET_DTYPE_UINT8_V1;
  tensor.layout = SIMA_TENSOR_SET_LAYOUT_HW_V1;
  tensor.shape = {2, 2};
  tensor.stride_bytes = {2, 1};
  contract.logical_outputs.push_back(tensor);
  TensorBufferPreparedMetaTemplate prepared;
  std::string error;
  require(tensor_buffer_prepare_meta_template_from_contract(contract, &prepared, &error), error);
  auto owner = tensor_buffer_freeze_publication(prepared, &error);
  require(bool(owner), error);
  return owner;
}

GstPadProbeReturn wait_for_clock_tick(GstPad*, GstPadProbeInfo*, gpointer) {
  // Element timing ignores zero-length samples.
  const gint64 start = g_get_monotonic_time();
  while (g_get_monotonic_time() <= start) {
  }
  return GST_PAD_PROBE_OK;
}

GstPadProbeReturn replace_buffer(GstPad*, GstPadProbeInfo* info, gpointer replacement) {
  gst_buffer_unref(GST_PAD_PROBE_INFO_BUFFER(info));
  info->data = gst_buffer_ref(GST_BUFFER(replacement));
  return GST_PAD_PROBE_OK;
}

GstPadProbeReturn capture_output(GstPad*, GstPadProbeInfo* info, gpointer output) {
  *static_cast<GstBuffer**>(output) = GST_PAD_PROBE_INFO_BUFFER(info);
  return GST_PAD_PROBE_DROP;
}

// Linked elements that are timed by Core and pushed one buffer at a time by the test thread.
struct TimedPipeline {
  std::shared_ptr<pipeline_internal::DiagCtx> diag = std::make_shared<pipeline_internal::DiagCtx>();
  GstElement* pipeline = gst_pipeline_new(nullptr);
  std::vector<GstElement*> elements;
  GstBuffer* output = nullptr; // Only compared, never dereferenced.

  explicit TimedPipeline(const std::vector<std::string>& names,
                         const char* factory = "capsfilter") {
    for (const auto& name : names) {
      auto* element = gst_element_factory_make(factory, name.c_str());
      require(element != nullptr, std::string("missing element ") + factory);
      gst_bin_add(GST_BIN(pipeline), element);
      require(elements.empty() || gst_element_link(elements.back(), element), "link " + name);
      elements.push_back(element);
    }
  }
  TimedPipeline(const TimedPipeline&) = delete;
  TimedPipeline& operator=(const TimedPipeline&) = delete;
  ~TimedPipeline() {
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);
  }

  void attach() {
    attach_element_timing_probes(pipeline, diag, true);
  }

  GstPad* input() const {
    return GST_PAD(elements.front()->sinkpads->data);
  }

  // Call after attach(): pad probes run in the order they were added.
  void start() {
    for (auto* element : elements)
      gst_pad_add_probe(GST_PAD(element->sinkpads->data), GST_PAD_PROBE_TYPE_BUFFER,
                        wait_for_clock_tick, nullptr, nullptr);
    gst_pad_add_probe(GST_PAD(elements.back()->srcpads->data), GST_PAD_PROBE_TYPE_BUFFER,
                      capture_output, &output, nullptr);
    require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
            "start timed pipeline");
    GstCaps* caps = gst_caps_new_empty_simple("application/octet-stream");
    GstSegment segment;
    gst_segment_init(&segment, GST_FORMAT_TIME);
    const bool ready = gst_pad_send_event(input(), gst_event_new_stream_start("timing")) &&
                       gst_pad_send_event(input(), gst_event_new_caps(caps)) &&
                       gst_pad_send_event(input(), gst_event_new_segment(&segment));
    gst_caps_unref(caps);
    require(ready, "timed pipeline refused its stream events");
  }

  void push(const Buffer& buf) {
    output = nullptr;
    require(gst_pad_chain(input(), gst_buffer_ref(buf.get())) == GST_FLOW_OK, "push buffer");
    require(output != nullptr, "no output buffer");
  }

  void require_samples(const std::string& name, uint64_t samples) const {
    for (const auto& counters : diag->element_timings) {
      const auto row = counters->snapshot();
      if (row.element_name != name)
        continue;
      require(row.samples == samples && (samples == 0 || row.min_us > 0),
              name + ": wrong sample count " + std::to_string(row.samples));
      require(row.missed_out == 0, name + ": output without a matching input");
      require(counters->pending.empty() && counters->pending_fifo.empty(),
              name + ": matched input still pending");
      return;
    }
    require(false, "no timing row for " + name);
  }
};

GQuark timing_slot(int index) {
  return g_quark_try_string(("sima.elem.ts.slot." + std::to_string(index)).c_str());
}

gint64* arrival(const Buffer& buf, int slot) {
  const GQuark quark = timing_slot(slot);
  return quark ? static_cast<gint64*>(gst_mini_object_get_qdata(GST_MINI_OBJECT(buf.get()), quark))
               : nullptr;
}

void rebuilds_reuse_timing_keys() {
  for (int cycle = 0; cycle < 8; ++cycle) {
    const auto suffix = "_" + std::to_string(cycle);
    const std::array names{"first" + suffix, "second" + suffix};
    TimedPipeline timed({names[0], names[1]});
    timed.attach();
    // Every other pipeline is destroyed without starting, like a build that fails late.
    if (cycle % 2 == 0) {
      timed.start();
      timed.push(buffer());
    }
    require(timed.diag->element_timings.size() == 2, "one timing row per element");
    for (const auto& name : names) {
      timed.require_samples(name, cycle % 2 == 0 ? 1 : 0);
      require(g_quark_try_string(("sima.elem.ts." + name).c_str()) == 0,
              "element name interned as a permanent timing key: " + name);
    }
    require(timing_slot(0) != 0 && timing_slot(1) != 0 && timing_slot(0) != timing_slot(1),
            "two timed elements need two timing keys");
    require(timing_slot(2) == 0, "a rebuild added a timing key");
  }
}

void live_elements_have_distinct_timing_keys() {
  auto first = std::make_unique<TimedPipeline>(std::vector<std::string>{"a", "b"});
  first->attach();
  first->start();
  TimedPipeline survivor({"c", "d"});
  survivor.attach();
  survivor.start();

  auto shared = buffer();
  first->push(shared);
  require(first->output == shared.get(), "first pipeline replaced the buffer");
  survivor.push(shared);
  require(survivor.output == shared.get(), "second pipeline replaced the buffer");
  std::set<gint64> arrivals;
  for (int slot = 0; slot < 4; ++slot) {
    require(arrival(shared, slot) != nullptr, "missing arrival time in slot");
    arrivals.insert(*arrival(shared, slot));
  }
  require(arrivals.size() == 4, "live elements overwrote each other's arrival time");
  require(timing_slot(4) == 0, "more timing keys than live elements");
  first->require_samples("a", 1);
  first->require_samples("b", 1);
  survivor.require_samples("c", 1);
  survivor.require_samples("d", 1);

  first.reset();
  {
    TimedPipeline replacement({"e", "f"});
    replacement.attach();
    replacement.start();
    auto replacement_buffer = buffer();
    replacement.push(replacement_buffer);
    require(arrival(replacement_buffer, 0) && arrival(replacement_buffer, 1) &&
                !arrival(replacement_buffer, 2) && !arrival(replacement_buffer, 3),
            "a new pipeline must take the released keys");
    auto survivor_buffer = buffer();
    survivor.push(survivor_buffer);
    require(!arrival(survivor_buffer, 0) && !arrival(survivor_buffer, 1) &&
                arrival(survivor_buffer, 2) && arrival(survivor_buffer, 3),
            "a live pipeline must keep its keys");
    require(timing_slot(4) == 0, "released keys were not reused");
  }
}

void timing_matches_and_retained_buffers() {
  for (const bool keyed : {true, false}) {
    auto input = buffer();
    auto replacement = buffer();
    if (keyed) {
      legacy_header(input.get(), 5, "camera");
      legacy_header(replacement.get(), 5, "camera");
    }
    TimedPipeline timed({"replaces"});
    // Added before attach() so that Core's output probe sees the replacement.
    gst_pad_add_probe(GST_PAD(timed.elements.front()->srcpads->data), GST_PAD_PROBE_TYPE_BUFFER,
                      replace_buffer, replacement.get(), nullptr);
    timed.attach();
    timed.start();
    timed.push(input);
    require(timed.output == replacement.get(), "output buffer was not replaced");
    require(arrival(input, 0) && !arrival(input, 1) && !arrival(replacement, 0),
            "a single element must use the lowest free key");
    timed.require_samples("replaces", 1);
  }
  {
    TimedPipeline timed({"attached_twice"});
    timed.attach();
    timed.attach();
    timed.start();
    auto buf = buffer();
    timed.push(buf);
    require(timed.diag->element_timings.size() == 1 && arrival(buf, 0) && !arrival(buf, 1),
            "attaching twice added a timing row or key");
    timed.require_samples("attached_twice", 1);
  }
  {
    TimedPipeline timed({"dynamic"}, "tee");
    timed.attach();
    GstPad* pad = gst_element_request_pad_simple(timed.elements.front(), "src_%u");
    require(pad != nullptr, "request tee pad");
    gst_object_unref(pad);
    timed.start();
    auto buf = buffer();
    timed.push(buf);
    require(timed.diag->element_timings.size() == 1 && arrival(buf, 0) && !arrival(buf, 1),
            "a pad added later must use its element's key");
    timed.require_samples("dynamic", 1);
  }

  auto retained = buffer();
  {
    TimedPipeline timed({"old_owner"});
    timed.attach();
    timed.start();
    timed.push(retained);
  }
  require(arrival(retained, 0) != nullptr, "retained buffer lost its arrival time");
  *arrival(retained, 0) = 1; // Held since the clock started.
  TimedPipeline timed({"new_owner"});
  timed.attach();
  timed.start();
  const gint64 before = g_get_monotonic_time();
  timed.push(retained);
  const gint64 after = g_get_monotonic_time();
  require(timed.output == retained.get(), "retained buffer was replaced");
  require(!arrival(retained, 1) && *arrival(retained, 0) >= before &&
              *arrival(retained, 0) <= after,
          "the new owner must overwrite the old arrival time");
  timed.require_samples("new_owner", 1);
  require(timed.diag->element_timings.front()->snapshot().max_us <= uint64_t(after - before),
          "the sample includes the time the buffer was held");
}
} // namespace

RUN_TEST("unit_element_timing_metadata_test", ([] {
           gst_init_once();
           tensor_buffer_register_meta();
           if (!gst_meta_get_info("GstSimaMeta")) {
             static const gchar* tags[] = {nullptr};
             gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr);
           }
           const auto owner = publication();
           for (const auto frame : {gint64(0), gint64(300), std::numeric_limits<gint64>::max()}) {
             for (const char* stream : {"camera", ""}) {
               auto legacy = buffer();
               legacy_header(legacy.get(), frame, stream);
               pipeline_internal::ElementTimingKey expected;
               require(extract_element_timing_key(legacy.get(), expected), "legacy key missing");
               require(expected.frame_id == frame &&
                           expected.stream_hash == uint32_t(std::hash<std::string>{}(stream)),
                       "legacy key precedence changed");

               auto compact = buffer();
               std::string error;
               require(tensor_buffer_attach_publication(compact.get(), owner, &error), error);
               legacy_header(compact.get(), frame, stream);
               pipeline_internal::ElementTimingKey actual;
               require(extract_element_timing_key(compact.get(), actual) &&
                           pipeline_internal::ElementTimingKeyEq{}(expected, actual),
                       "V1 timing header must use legacy fallback");

               TensorBufferFrameMetadata current;
               current.frame_id = frame;
               current.stream_id = stream;
               current.input_sequence = 8;
               current.original_sequence = 9;
               require(tensor_buffer_attach_frame_metadata(compact.get(), current, &error, true),
                       error);
               require(extract_element_timing_key(compact.get(), actual) &&
                           pipeline_internal::ElementTimingKeyEq{}(expected, actual),
                       "V2 timing key differs from legacy/V1");
               require(!gst_buffer_get_custom_meta(compact.get(), "GstSimaMeta") &&
                           tensor_buffer_frame_metadata(compact.get(), &error)->frame_id == frame,
                       "timing observer changed compact representation");

               legacy_header(compact.get(), frame + (frame != G_MAXINT64), "conflicting");
               actual = {71, 72};
               require(!extract_element_timing_key(compact.get(), actual) &&
                           actual.frame_id == 71 && actual.stream_hash == 72,
                       "mixed authorities must not produce a guessed timing key");
             }
           }
           auto missing = buffer();
           pipeline_internal::ElementTimingKey key;
           require(!extract_element_timing_key(nullptr, key) &&
                       !extract_element_timing_key(missing.get(), key),
                   "missing header produced a key");
           std::string error;
           require(tensor_buffer_attach_publication(missing.get(), owner, &error), error);
           require(!extract_element_timing_key(missing.get(), key), "headerless V1 produced a key");
           auto* structure = legacy_header(missing.get(), -1, nullptr);
           require(extract_element_timing_key(missing.get(), key) && key.frame_id == -1 &&
                       key.stream_hash == 0,
                   "legacy absent stream or negative-id behavior changed");
           gst_structure_set(structure, "frame-id", G_TYPE_UINT64, guint64(1), nullptr);
           require(!extract_element_timing_key(missing.get(), key), "wrong frame-id type accepted");

           // In this order: GLib keeps every key for the life of the process.
           rebuilds_reuse_timing_keys();
           live_elements_have_distinct_timing_keys();
           timing_matches_and_retained_buffers();
         }));
