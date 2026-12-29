#pragma once

#include "nodes/io/internal/JpegRtpUdpSinkFactory.h"

#include <gst/gst.h>

namespace simaai::neat::pipeline_internal {

// RTP is stamped from running time. Returns how far the running time of `segment` is ahead of the
// buffer PTS; at zero RTP already follows the PTS (with timestamp-offset=0), whatever the start.
// Only TIME segments at normal playback speed are measured.
inline gint64 running_time_ahead_of_pts(const GstSegment& segment) {
  if (segment.format != GST_FORMAT_TIME || segment.rate != 1.0) {
    return 0;
  }
  return static_cast<gint64>(segment.base) - static_cast<gint64>(segment.start + segment.offset);
}

// The segment in which running time is the buffer PTS. A sink clips to its segment, so start and
// stop stay and only the base moves. A payloader gets a zero-based segment, so frames before the
// start also carry their PTS; its source pad restores the upstream segment.
inline GstSegment pts_timeline_segment(const GstSegment& segment, bool is_sink) {
  GstSegment out = segment;
  if (running_time_ahead_of_pts(segment) == 0) {
    return out;
  }
  if (is_sink) {
    out.base = segment.start + segment.offset;
    return out;
  }
  out.start = 0;
  out.time = 0;
  out.base = 0;
  out.offset = 0;
  return out;
}

inline GQuark upstream_segment_quark() {
  static const GQuark quark = g_quark_from_static_string("neat-rtp-upstream-segment");
  return quark;
}

// Sink-pad probe of `element`: replaces a segment that is not on the PTS timeline. A payloader
// remembers the event it replaced for its source pad. A sink that packetizes itself has no source
// pad, so its `ts-offset` takes the difference and it renders at the upstream running time.
inline GstPadProbeReturn move_segment_to_pts_timeline(GstPad*, GstPadProbeInfo* info,
                                                      gpointer element) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (!event || GST_EVENT_TYPE(event) != GST_EVENT_SEGMENT) {
    return GST_PAD_PROBE_OK;
  }
  const bool is_sink = GST_OBJECT_FLAG_IS_SET(element, GST_ELEMENT_FLAG_SINK);
  const GstSegment* in = nullptr;
  gst_event_parse_segment(event, &in);
  const gint64 ahead = running_time_ahead_of_pts(*in);
  GstEvent* upstream = nullptr;
  if (ahead != 0) {
    const GstSegment out = pts_timeline_segment(*in, is_sink);
    GstEvent* replacement = gst_event_new_segment(&out);
    gst_event_set_seqnum(replacement, gst_event_get_seqnum(event));
    GST_PAD_PROBE_INFO_DATA(info) = replacement;
    upstream = event;
  }
  if (!is_sink) {
    // Null when the segment is already aligned, which clears the one saved before.
    g_object_set_qdata_full(G_OBJECT(element), upstream_segment_quark(), upstream,
                            [](gpointer saved) { gst_event_unref(GST_EVENT(saved)); });
    return GST_PAD_PROBE_OK;
  }
  if (upstream) {
    gst_event_unref(upstream);
  }
  // Only an offset this probe set is reset, so an aligned stream leaves the property alone.
  static const GQuark shifted = g_quark_from_static_string("neat-rtp-sink-clock-shifted");
  if (ahead != 0 || g_object_get_qdata(G_OBJECT(element), shifted)) {
    g_object_set_qdata(G_OBJECT(element), shifted, GINT_TO_POINTER(ahead != 0));
    g_object_set(G_OBJECT(element), "ts-offset", ahead, nullptr);
  }
  return GST_PAD_PROBE_OK;
}

// Elements after the payloader keep the upstream segment, so a sink there clips and paces as
// before.
inline GstPadProbeReturn restore_upstream_segment(GstPad*, GstPadProbeInfo* info,
                                                  gpointer payloader) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (!event || GST_EVENT_TYPE(event) != GST_EVENT_SEGMENT) {
    return GST_PAD_PROBE_OK;
  }
  auto* saved = static_cast<GstEvent*>(g_object_dup_qdata(
      G_OBJECT(payloader), upstream_segment_quark(),
      [](gpointer event_ptr, gpointer) -> gpointer {
        return event_ptr ? gst_event_ref(GST_EVENT(event_ptr)) : nullptr;
      },
      nullptr));
  if (saved) {
    gst_event_unref(event);
    GST_PAD_PROBE_INFO_DATA(info) = saved;
  }
  return GST_PAD_PROBE_OK;
}

inline void attach_rtp_payloader_pts_timeline_probes(GstElement* pipeline) {
  static constexpr const char* kFactories[] = {"rtph264pay", "rtph265pay", "rtpjpegpay",
                                               internal::kJpegRtpUdpSinkFactory};
  GstIterator* iterator = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue item = G_VALUE_INIT;
  while (gst_iterator_next(iterator, &item) == GST_ITERATOR_OK) {
    auto* element = GST_ELEMENT(g_value_get_object(&item));
    GstElementFactory* factory = gst_element_get_factory(element);
    const char* name = factory ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)) : nullptr;
    bool match = false;
    for (const char* candidate : kFactories) {
      match = match || g_strcmp0(name, candidate) == 0;
    }
    if (match) {
      if (GstPad* sink = gst_element_get_static_pad(element, "sink")) {
        gst_pad_add_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, move_segment_to_pts_timeline,
                          element, nullptr);
        gst_object_unref(sink);
      }
      if (GstPad* src = gst_element_get_static_pad(element, "src")) {
        gst_pad_add_probe(src, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, restore_upstream_segment,
                          element, nullptr);
        gst_object_unref(src);
      }
    }
    g_value_reset(&item);
  }
  g_value_unset(&item);
  gst_iterator_free(iterator);
}

} // namespace simaai::neat::pipeline_internal
