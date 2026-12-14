#pragma once

#include "nodes/io/internal/JpegRtpUdpSink.h"

#include <gst/gst.h>

namespace simaai::neat::pipeline_internal {

// rtpbasepayload stamps from running time. Giving the payloader the zero TIME segment makes RTP
// follow the buffer PTS (with timestamp-offset=0) whatever segment upstream elements announce.
inline GstSegment pts_timeline_segment(const GstSegment& segment) {
  GstSegment out = segment;
  if (segment.format != GST_FORMAT_TIME) {
    return out;
  }
  out.start = 0;
  out.time = 0;
  out.base = 0;
  out.offset = 0;
  out.position = 0;
  out.stop = GST_CLOCK_TIME_NONE;
  return out;
}

inline GQuark upstream_segment_quark() {
  static const GQuark quark = g_quark_from_static_string("neat-rtp-upstream-segment");
  return quark;
}

// `payloader` (may be null) remembers the event it replaced so the source pad can restore it.
inline GstPadProbeReturn rewrite_segment_to_pts_timeline(GstPad*, GstPadProbeInfo* info,
                                                         gpointer payloader) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (!event || GST_EVENT_TYPE(event) != GST_EVENT_SEGMENT) {
    return GST_PAD_PROBE_OK;
  }
  const GstSegment* in = nullptr;
  gst_event_parse_segment(event, &in);
  const GstSegment out = pts_timeline_segment(*in);
  const bool rewrite = !gst_segment_is_equal(in, &out);
  if (payloader) {
    g_object_set_qdata_full(G_OBJECT(payloader), upstream_segment_quark(),
                            rewrite ? gst_event_ref(event) : nullptr,
                            [](gpointer saved) { gst_event_unref(GST_EVENT(saved)); });
  }
  if (!rewrite) {
    return GST_PAD_PROBE_OK;
  }
  GstEvent* replacement = gst_event_new_segment(&out);
  gst_event_set_seqnum(replacement, gst_event_get_seqnum(event));
  gst_event_unref(event);
  GST_PAD_PROBE_INFO_DATA(info) = replacement;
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
      if (GstPad* sink = gst_element_get_static_pad(element, "sink")) {
        gst_pad_add_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
                          rewrite_segment_to_pts_timeline, element, nullptr);
        gst_object_unref(sink);
      }
      // The JPEG RTP sink has no source pad: it packetizes and sends in one element.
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
