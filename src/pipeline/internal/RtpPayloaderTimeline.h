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

inline GstPadProbeReturn rewrite_segment_to_pts_timeline(GstPad*, GstPadProbeInfo* info, gpointer) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (!event || GST_EVENT_TYPE(event) != GST_EVENT_SEGMENT) {
    return GST_PAD_PROBE_OK;
  }
  const GstSegment* in = nullptr;
  gst_event_parse_segment(event, &in);
  if (!in) {
    return GST_PAD_PROBE_OK;
  }
  GstSegment out = pts_timeline_segment(*in);
  if (gst_segment_is_equal(in, &out)) {
    return GST_PAD_PROBE_OK;
  }
  GstEvent* replacement = gst_event_new_segment(&out);
  if (!replacement) {
    return GST_PAD_PROBE_OK;
  }
  gst_event_set_seqnum(replacement, gst_event_get_seqnum(event));
  gst_event_unref(event);
  GST_PAD_PROBE_INFO_DATA(info) = replacement;
  return GST_PAD_PROBE_OK;
}

inline void attach_rtp_payloader_pts_timeline_probes(GstElement* pipeline) {
  if (!pipeline || !GST_IS_BIN(pipeline)) {
    return;
  }
  static constexpr const char* kPayloaders[] = {"rtph264pay", "rtph265pay", "rtpjpegpay",
                                                internal::kJpegRtpUdpSinkFactory};
  GstIterator* iterator = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue item = G_VALUE_INIT;
  while (gst_iterator_next(iterator, &item) == GST_ITERATOR_OK) {
    auto* element = GST_ELEMENT(g_value_get_object(&item));
    GstElementFactory* factory = gst_element_get_factory(element);
    const char* name = factory ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)) : nullptr;
    bool match = false;
    for (const char* payloader : kPayloaders) {
      if (g_strcmp0(name, payloader) == 0) {
        match = true;
        break;
      }
    }
    if (match) {
      GstPad* pad = gst_element_get_static_pad(element, "sink");
      if (pad) {
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, rewrite_segment_to_pts_timeline,
                          nullptr, nullptr);
        gst_object_unref(pad);
      }
    }
    g_value_reset(&item);
  }
  g_value_unset(&item);
  gst_iterator_free(iterator);
}

} // namespace simaai::neat::pipeline_internal
