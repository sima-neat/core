#pragma once

#include "nodes/io/internal/JpegRtpUdpSinkFactory.h"

#include <gst/gst.h>

namespace simaai::neat::pipeline_internal {

// rtpbasepayload stamps from running time. A TIME segment whose running time is not the buffer
// PTS is moved to start at zero, so RTP follows the PTS (with timestamp-offset=0).
inline GstSegment pts_timeline_segment(const GstSegment& segment) {
  GstSegment out = segment;
  if (segment.format != GST_FORMAT_TIME ||
      (segment.start == 0 && segment.base == 0 && segment.offset == 0)) {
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

// Replaces a TIME segment event that is not on the PTS timeline; returns the event it replaced.
inline GstEvent* replace_with_pts_timeline_segment(GstPadProbeInfo* info) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (!event || GST_EVENT_TYPE(event) != GST_EVENT_SEGMENT) {
    return nullptr;
  }
  const GstSegment* in = nullptr;
  gst_event_parse_segment(event, &in);
  const GstSegment out = pts_timeline_segment(*in);
  if (gst_segment_is_equal(in, &out)) {
    return nullptr;
  }
  GstEvent* replacement = gst_event_new_segment(&out);
  gst_event_set_seqnum(replacement, gst_event_get_seqnum(event));
  GST_PAD_PROBE_INFO_DATA(info) = replacement;
  return event;
}

inline bool is_segment_event(GstPadProbeInfo* info) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  return event && GST_EVENT_TYPE(event) == GST_EVENT_SEGMENT;
}

// `payloader` (may be null) remembers the event it replaced so the source pad can restore it.
inline GstPadProbeReturn rewrite_segment_to_pts_timeline(GstPad*, GstPadProbeInfo* info,
                                                         gpointer payloader) {
  if (!is_segment_event(info)) {
    return GST_PAD_PROBE_OK;
  }
  GstEvent* replaced = replace_with_pts_timeline_segment(info);
  if (payloader) {
    g_object_set_qdata_full(G_OBJECT(payloader), upstream_segment_quark(), replaced,
                            [](gpointer saved) { gst_event_unref(GST_EVENT(saved)); });
  } else if (replaced) {
    gst_event_unref(replaced);
  }
  return GST_PAD_PROBE_OK;
}

// A sink that packetizes itself has no source pad to restore the segment on. Its `ts-offset`
// takes the difference instead, so a synchronized sink renders at the upstream running time.
inline GstPadProbeReturn rewrite_sink_segment_to_pts_timeline(GstPad*, GstPadProbeInfo* info,
                                                              gpointer sink) {
  if (!is_segment_event(info)) {
    return GST_PAD_PROBE_OK;
  }
  // Only an offset this probe set is reset, so a zero-based stream leaves the property alone.
  static const GQuark shifted = g_quark_from_static_string("neat-rtp-sink-clock-shifted");
  if (!g_object_class_find_property(G_OBJECT_GET_CLASS(sink), "ts-offset")) {
    replace_with_pts_timeline_segment(info);
    return GST_PAD_PROBE_OK;
  }
  GstEvent* replaced = replace_with_pts_timeline_segment(info);
  if (!replaced && !g_object_get_qdata(G_OBJECT(sink), shifted)) {
    return GST_PAD_PROBE_OK;
  }
  gint64 ts_offset = 0;
  if (replaced) {
    const GstSegment* upstream = nullptr;
    gst_event_parse_segment(replaced, &upstream);
    const guint64 position = upstream->start + upstream->offset;
    ts_offset =
        static_cast<gint64>(gst_segment_to_running_time(upstream, GST_FORMAT_TIME, position)) -
        static_cast<gint64>(position);
    gst_event_unref(replaced);
  }
  g_object_set_qdata(G_OBJECT(sink), shifted, GINT_TO_POINTER(replaced != nullptr));
  g_object_set(G_OBJECT(sink), "ts-offset", ts_offset, nullptr);
  return GST_PAD_PROBE_OK;
}

// Elements after the payloader keep the upstream segment, so a synchronized sink paces as before.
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
      // The JPEG RTP sink has no source pad: it packetizes and sends in one element.
      GstPad* src = gst_element_get_static_pad(element, "src");
      if (GstPad* sink = gst_element_get_static_pad(element, "sink")) {
        gst_pad_add_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
                          src ? rewrite_segment_to_pts_timeline
                              : rewrite_sink_segment_to_pts_timeline,
                          element, nullptr);
        gst_object_unref(sink);
      }
      if (src) {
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
