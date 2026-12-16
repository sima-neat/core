// An element that restamps the frames passing through it from an edit list and announces one
// TIME segment per edit, as a demuxer playing an edited file does. It also records when each frame
// was pushed on, so a test can compare the time a frame was produced with the time it was sent.
// The edit list is process-wide: set_edits() before building each pipeline.
#pragma once

#include "gst/GstInit.h"
#include "test_utils.h"

#include <gst/gst.h>

#include <chrono>
#include <mutex>
#include <utility>
#include <vector>

namespace shifted_timeline_fixture {

inline constexpr const char* kElement = "coretesttimelineshift";

// Frames of one edit are stamped from `first_pts` at 30 fps inside a segment that starts at
// `start` and has accumulated `base` of running time.
struct Edit {
  GstClockTime start;
  GstClockTime base;
  GstClockTime first_pts;
  int frames;
};

struct Produced {
  GstClockTime pts;
  std::chrono::steady_clock::time_point at;
};

inline GstClockTime frame_pts(const Edit& edit, int frame) {
  return edit.first_pts + static_cast<GstClockTime>(frame) * GST_SECOND / 30;
}

inline GstSegment edit_segment(GstClockTime start, GstClockTime base) {
  GstSegment segment;
  gst_segment_init(&segment, GST_FORMAT_TIME);
  segment.start = start;
  segment.time = start;
  segment.base = base;
  segment.position = start;
  return segment;
}

struct State {
  std::mutex mutex;
  std::vector<Edit> edits;
  std::vector<Produced> produced;
  int segments = 0;
  int frame = 0;
};

inline State& state() {
  static State instance;
  return instance;
}

inline std::vector<Produced> produced() {
  State& s = state();
  const std::lock_guard<std::mutex> lock(s.mutex);
  return s.produced;
}

inline GstPadProbeReturn restamp(GstPad* pad, GstPadProbeInfo* info, gpointer) {
  State& s = state();
  std::unique_lock<std::mutex> lock(s.mutex);
  if (!(GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER)) {
    // Upstream's own segment is replaced; the ones this probe pushes pass.
    GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
    if (event && GST_EVENT_TYPE(event) == GST_EVENT_SEGMENT && s.segments++ == 0 &&
        !s.edits.empty()) {
      const GstSegment segment = edit_segment(s.edits.front().start, s.edits.front().base);
      gst_event_unref(event);
      GST_PAD_PROBE_INFO_DATA(info) = gst_event_new_segment(&segment);
    }
    return GST_PAD_PROBE_OK;
  }
  int in_edit = s.frame++;
  std::size_t edit = 0;
  while (edit < s.edits.size() && in_edit >= s.edits[edit].frames) {
    in_edit -= s.edits[edit++].frames;
  }
  if (edit == s.edits.size()) {
    return GST_PAD_PROBE_OK;
  }
  const GstClockTime pts = frame_pts(s.edits[edit], in_edit);
  const GstSegment next = edit_segment(s.edits[edit].start, s.edits[edit].base);
  s.produced.push_back({pts, std::chrono::steady_clock::now()});
  lock.unlock();
  if (in_edit == 0 && edit > 0) {
    gst_pad_push_event(pad, gst_event_new_segment(&next));
  }
  GstBuffer* buffer = gst_buffer_make_writable(GST_PAD_PROBE_INFO_BUFFER(info));
  GST_BUFFER_PTS(buffer) = pts;
  if (GST_BUFFER_DTS_IS_VALID(buffer)) {
    GST_BUFFER_DTS(buffer) = pts;
  }
  GST_PAD_PROBE_INFO_DATA(info) = buffer;
  return GST_PAD_PROBE_OK;
}

inline void class_init(gpointer klass, gpointer) {
  gst_element_class_set_static_metadata(GST_ELEMENT_CLASS(klass), "Timeline shift", "Filter/Test",
                                        "Restamps frames from an edit list", "tests");
}

inline void instance_init(GTypeInstance* instance, gpointer) {
  GstElement* bin = GST_ELEMENT(instance);
  GstElement* identity = gst_element_factory_make("identity", nullptr);
  if (!identity) {
    return;
  }
  gst_bin_add(GST_BIN(bin), identity);
  GstPad* sink = gst_element_get_static_pad(identity, "sink");
  GstPad* src = gst_element_get_static_pad(identity, "src");
  gst_element_add_pad(bin, gst_ghost_pad_new("sink", sink));
  gst_element_add_pad(bin, gst_ghost_pad_new("src", src));
  gst_pad_add_probe(
      src,
      static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
      restamp, nullptr, nullptr);
  gst_object_unref(sink);
  gst_object_unref(src);
}

// Registers the element on first use and starts a new run with `edits`.
inline void set_edits(std::vector<Edit> edits) {
  simaai::neat::gst_init_once();
  static const bool registered = gst_element_register(
      nullptr, kElement, GST_RANK_NONE,
      g_type_register_static_simple(GST_TYPE_BIN, "CoreTestTimelineShift", sizeof(GstBinClass),
                                    class_init, sizeof(GstBin), instance_init,
                                    static_cast<GTypeFlags>(0)));
  require(registered, "failed to register the timeline shift element");
  State& s = state();
  const std::lock_guard<std::mutex> lock(s.mutex);
  s.edits = std::move(edits);
  s.produced.clear();
  s.segments = 0;
  s.frame = 0;
}

} // namespace shifted_timeline_fixture
