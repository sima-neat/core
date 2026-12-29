#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

// RTP timestamps sent by a VideoSender must follow Sample.pts_ns. The fixture is an MP4 with
// B-frames, whose edit-list start offset must not shift them.
#include "asset_utils.h"
#include "gst/GstInit.h"
#include "jpeg_rtp_udp_sink_fixture.h"
#include "shifted_timeline_fixture.h"
#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/sima/H264Parse.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorAdapters.h"
#include "pipeline/internal/InputStream.h"
#include "pipeline/internal/RtpPayloaderTimeline.h"
#include "pipeline/runtime/RunCore.h"
#include "test_main.h"
#include "support/legacy_input_memory_policy.h"
#include "test_utils.h"
#include "udp_test_utils.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kFrames = 12;
constexpr int kJpegFrames = 5;

std::string fixture_path() {
  return sima_test::test_shared_asset_path("tests/assets/video/h264_bframes_edit_list.mp4")
      .string();
}

Graph demuxed_h264_source(const char* name) {
  Graph graph(name);
  graph.add(nodes::FileInput(fixture_path()));
  graph.add(nodes::VideoTrackSelect());
  graph.add(nodes::H264Parse());
  return graph;
}

std::vector<std::int64_t> source_pts_ns() {
  Graph graph = demuxed_h264_source("rtp_ts_source_pts");
  graph.add(nodes::Output(OutputOptions::EveryFrame(kFrames)));
  Run run = graph.build();
  std::vector<std::int64_t> pts;
  for (int i = 0; i < kFrames; ++i) {
    Sample sample;
    require(run.pull(5000, sample) == PullStatus::Ok, "no source frame " + std::to_string(i));
    pts.push_back(sample.pts_ns);
  }
  run.stop();
  return pts;
}

// RTP timestamp of the last packet of every access unit, in arrival order, until `count` are read.
std::vector<std::uint32_t>
marker_rtp_timestamps(sima_test::UdpReceiver& receiver, std::size_t count,
                      std::vector<std::chrono::steady_clock::time_point>* arrivals = nullptr) {
  std::vector<std::uint32_t> timestamps;
  std::string packet;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (timestamps.size() < count && std::chrono::steady_clock::now() < deadline) {
    if (!receiver.recv_one(&packet, 200) || packet.size() < 12)
      continue;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(packet.data());
    if ((bytes[1] & 0x80) == 0)
      continue;
    if (arrivals)
      arrivals->push_back(std::chrono::steady_clock::now());
    timestamps.push_back((std::uint32_t{bytes[4]} << 24) | (std::uint32_t{bytes[5]} << 16) |
                         (std::uint32_t{bytes[6]} << 8) | std::uint32_t{bytes[7]});
  }
  return timestamps;
}

std::vector<std::uint32_t> sent_rtp_timestamps() {
  sima_test::UdpReceiver receiver(0);
  auto options = nodes::groups::VideoSenderOptions::Passthrough(nodes::groups::RtspCodec::H264);
  options.host = "127.0.0.1";
  options.video_port_base = receiver.port();

  Graph graph = demuxed_h264_source("rtp_ts_sender");
  graph.add(nodes::groups::VideoSender(options));
  Run run = graph.build();

  auto timestamps = marker_rtp_timestamps(receiver, static_cast<std::size_t>(kFrames));
  run.stop();
  return timestamps;
}

// Every frame's RTP timestamp is its PTS at 90 kHz, give or take one tick.
void require_rtp_follows_pts(const std::vector<std::uint32_t>& rtp,
                             const std::vector<std::int64_t>& pts, const std::string& label) {
  require(rtp.size() == pts.size(), label + ": expected one marker packet per frame, got " +
                                        std::to_string(rtp.size()) + " for " +
                                        std::to_string(pts.size()) + " frames");
  std::string mismatches;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    const auto expected =
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(pts[i]) * 90000ULL / 1000000000ULL);
    const auto diff = static_cast<std::int32_t>(rtp[i] - expected);
    if (diff < -1 || diff > 1) {
      mismatches += "\n  frame " + std::to_string(i) + ": pts_ns " + std::to_string(pts[i]) +
                    " rtp " + std::to_string(rtp[i]) + " expected " + std::to_string(expected) +
                    " (" + std::to_string(diff) + " ticks)";
    }
  }
  require(mismatches.empty(), label + ": rtp timestamps differ from the PTS:" + mismatches);
}

void passthrough_rtp_follows_sample_pts() {
  const auto pts = source_pts_ns();
  require(pts.front() > 0, "fixture must start at a non-zero presentation timestamp");
  require_rtp_follows_pts(sent_rtp_timestamps(), pts, "passthrough");
}

GstSegment offset_time_segment() {
  GstSegment segment;
  gst_segment_init(&segment, GST_FORMAT_TIME);
  segment.applied_rate = 0.5;
  segment.flags = GST_SEGMENT_FLAG_RESET;
  segment.start = 1000;
  segment.stop = 9000;
  segment.time = 2000;
  segment.base = 3000;
  segment.offset = 4000;
  segment.position = 5000;
  segment.duration = 7000;
  return segment;
}

// Runs the sink-pad probe of `element` on `event` the way a pad would and returns the event left
// in the probe info.
GstEvent* run_probe(GstEvent* event, GstElement* element) {
  GstPadProbeInfo info{};
  info.type = GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM;
  info.data = event;
  require(simaai::neat::pipeline_internal::move_segment_to_pts_timeline(nullptr, &info, element) ==
              GST_PAD_PROBE_OK,
          "probe must let the event through");
  return GST_PAD_PROBE_INFO_EVENT(&info);
}

// Segments whose running time already is the PTS, or that are not measured at all.
std::vector<GstSegment> segments_left_alone() {
  GstSegment zero;
  gst_segment_init(&zero, GST_FORMAT_TIME);
  GstSegment clipped = zero;
  clipped.stop = 9000;
  clipped.position = 5000;
  clipped.time = 2000;
  // A live stream: a non-zero start with the same running time behind it.
  const GstSegment aligned = shifted_timeline_fixture::edit_segment(GST_SECOND, GST_SECOND);
  GstSegment fast = offset_time_segment();
  fast.rate = 2.0;
  GstSegment bytes;
  gst_segment_init(&bytes, GST_FORMAT_BYTES);
  bytes.start = 10;
  bytes.stop = 20;
  return {zero, clipped, aligned, fast, bytes};
}

void segment_helper_moves_only_shifted_segments() {
  simaai::neat::gst_init_once();
  using simaai::neat::pipeline_internal::pts_timeline_segment;

  const GstSegment shifted = offset_time_segment();
  require(simaai::neat::pipeline_internal::running_time_ahead_of_pts(shifted) == -2000,
          "base 3000 behind start 1000 + offset 4000 is 2000 behind the PTS");
  const GstSegment zeroed = pts_timeline_segment(shifted, /*is_sink=*/false);
  require(zeroed.start == 0 && zeroed.time == 0 && zeroed.base == 0 && zeroed.offset == 0,
          "a payloader's TIME segment must start from zero");
  require(zeroed.position == 5000 && zeroed.stop == 9000, "position and stop must be kept");
  require(zeroed.format == GST_FORMAT_TIME && zeroed.rate == 1.0 && zeroed.applied_rate == 0.5 &&
              zeroed.flags == GST_SEGMENT_FLAG_RESET && zeroed.duration == 7000,
          "format, rates, flags and duration must be kept");

  GstSegment rebased_expected = shifted;
  rebased_expected.base = 5000;
  const GstSegment rebased = pts_timeline_segment(shifted, /*is_sink=*/true);
  require(gst_segment_is_equal(&rebased, &rebased_expected),
          "a sink's segment must keep its clip range and move only the base");

  for (const GstSegment& segment : segments_left_alone()) {
    for (const bool is_sink : {false, true}) {
      const GstSegment out = pts_timeline_segment(segment, is_sink);
      require(gst_segment_is_equal(&out, &segment),
              "a segment already on the PTS timeline must be left alone");
    }
  }
}

void segment_probe_replaces_only_shifted_time_segments() {
  simaai::neat::gst_init_once();
  // identity stands in for a payloader: any element that is not a sink.
  for (const char* factory : {"identity", "fakesink"}) {
    const std::string name = factory;
    GstElement* element = gst_element_factory_make(factory, nullptr);
    require(element != nullptr, name + " is not available");
    const bool is_sink = name == "fakesink";

    for (const GstSegment& untouched : segments_left_alone()) {
      GstEvent* event = gst_event_new_segment(&untouched);
      require(run_probe(event, element) == event,
              name + ": segment that needs no rewrite must keep its event");
      gst_event_unref(event);
    }
    GstEvent* eos = gst_event_new_eos();
    require(run_probe(eos, element) == eos,
            name + ": non-segment event must pass through untouched");
    gst_event_unref(eos);

    const GstSegment shifted = offset_time_segment();
    GstEvent* original = gst_event_new_segment(&shifted);
    const guint32 seqnum = gst_event_get_seqnum(original);
    gst_event_ref(original); // keep it alive to observe that its other reference is dropped
    GstEvent* replaced = run_probe(original, element);
    require(replaced != original, name + ": shifted TIME segment must be replaced");
    require(gst_event_get_seqnum(replaced) == seqnum, name + ": replacement must keep the seqnum");
    const GstSegment* out = nullptr;
    gst_event_parse_segment(replaced, &out);
    const GstSegment expected =
        simaai::neat::pipeline_internal::pts_timeline_segment(shifted, is_sink);
    require(out && gst_segment_is_equal(out, &expected),
            name + ": replacement must carry the segment on the PTS timeline");
    gst_event_unref(replaced);
    // A payloader holds the upstream event for its source pad until it goes away.
    gst_object_unref(element);
    require(GST_MINI_OBJECT_REFCOUNT_VALUE(original) == 1,
            name + ": the original event must be released");
    gst_event_unref(original);
  }
}

// Sends a shifted segment to `sink` and requires the pad to hold one on the PTS timeline
// afterwards: zero-based on a payloader, with the start kept on an element that is a sink.
void require_shifted_segment_moved(GstElement* element, GstPad* sink, const std::string& label) {
  const GstSegment shifted = shifted_timeline_fixture::edit_segment(GST_SECOND, 0);
  gst_pad_send_event(sink, gst_event_new_segment(&shifted));
  GstEvent* sticky = gst_pad_get_sticky_event(sink, GST_EVENT_SEGMENT, 0);
  require(sticky != nullptr, label + ": no segment reached the payloader");
  const GstSegment* seen = nullptr;
  gst_event_parse_segment(sticky, &seen);
  const GstClockTime start =
      GST_OBJECT_FLAG_IS_SET(element, GST_ELEMENT_FLAG_SINK) ? GST_SECOND : 0;
  require(seen && seen->start == start && seen->time == start && seen->base == start,
          label + ": the element saw a segment that is off the PTS timeline");
  gst_event_unref(sticky);
}

// The sink variant moves the difference into ts-offset and resets only what it moved.
void sink_ts_offset_follows_the_segment() {
  simaai::neat::gst_init_once();
  using shifted_timeline_fixture::edit_segment;
  GstElement* sink = gst_element_factory_make("fakesink", nullptr);
  require(sink != nullptr, "fakesink is not available");
  auto offset_after = [&](GstClockTime start, GstClockTime base) {
    const GstSegment segment = edit_segment(start, base);
    gst_event_unref(run_probe(gst_event_new_segment(&segment), sink));
    gint64 offset = 0;
    g_object_get(sink, "ts-offset", &offset, nullptr);
    return offset;
  };
  const gint64 preset = 12345;
  g_object_set(sink, "ts-offset", preset, nullptr);
  require(offset_after(0, 0) == preset, "a zero-based stream must keep the offset that was set");
  require(offset_after(GST_SECOND, GST_SECOND) == preset,
          "an aligned stream must keep the offset that was set");
  require(offset_after(2070 * GST_MSECOND, 0) == -2070 * static_cast<gint64>(GST_MSECOND),
          "a segment starting at 2.07 s needs an offset of -2.07 s");
  require(offset_after(70 * GST_MSECOND, GST_SECOND) == 930 * static_cast<gint64>(GST_MSECOND),
          "the next edit (start 0.07 s, base 1 s) needs an offset of +0.93 s");
  require(offset_after(GST_SECOND, GST_SECOND) == 0,
          "an aligned segment after a shifted one must reset the offset");
  gst_object_unref(sink);
}

// The payloader is found by factory, whatever its element name or nesting.
void attached_probe_moves_segment_on_any_payloader() {
  simaai::neat::gst_init_once();
  // A stand-in keeps the sink's factory name available whichever Scheduler is installed.
  const jpeg_rtp_udp_sink_fixture::RestoreRegistry restore_registry;
  jpeg_rtp_udp_sink_fixture::set_factory_present(true);
  for (const char* factory :
       {"rtph264pay", "rtph265pay", "rtpjpegpay", simaai::neat::internal::kJpegRtpUdpSinkFactory}) {
    GstElement* pipeline = gst_pipeline_new(nullptr);
    GstElement* bin = gst_bin_new("outer");
    GstElement* pay = gst_element_factory_make(factory, "renamed_element");
    require(pay != nullptr, std::string(factory) + ": element is not available");
    gst_bin_add(GST_BIN(bin), pay);
    gst_bin_add(GST_BIN(pipeline), bin);
    simaai::neat::pipeline_internal::attach_rtp_payloader_pts_timeline_probes(pipeline);

    GstPad* sink = gst_element_get_static_pad(pay, "sink");
    gst_element_set_state(pipeline, GST_STATE_PAUSED);
    gst_pad_send_event(sink, gst_event_new_stream_start("t"));
    require_shifted_segment_moved(pay, sink, factory);
    if (std::string(factory) == simaai::neat::internal::kJpegRtpUdpSinkFactory) {
      gint64 offset = 0;
      g_object_get(pay, "ts-offset", &offset, nullptr);
      require(offset == -static_cast<gint64>(GST_SECOND),
              "the sink must take the shift into its ts-offset");
    }
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
  }
}

// Returns the segment event held by `element`'s pad (null when none arrived); caller unrefs.
GstEvent* sticky_segment(GstElement* element, const char* pad_name) {
  GstPad* pad = gst_element_get_static_pad(element, pad_name);
  GstEvent* event = gst_pad_get_sticky_event(pad, GST_EVENT_SEGMENT, 0);
  gst_object_unref(pad);
  return event;
}

// Feeds `segment` and one buffer through `payloader ! identity ! fakesink` with the probes
// attached; returns the segments the payloader and the next element hold. Caller unrefs.
struct ChainSegments {
  GstEvent* sent = nullptr;
  GstEvent* payloader = nullptr;
  GstEvent* downstream = nullptr;
};

ChainSegments segments_after_payloader(const char* factory, const char* caps, const char* payload,
                                       std::size_t payload_size, const GstSegment& segment) {
  GstElement* pipeline = gst_pipeline_new(nullptr);
  GstElement* pay = gst_element_factory_make(factory, nullptr);
  GstElement* next = gst_element_factory_make("identity", nullptr);
  GstElement* sink = gst_element_factory_make("fakesink", nullptr);
  require(pay && next && sink, std::string(factory) + ": chain elements are not available");
  gst_bin_add_many(GST_BIN(pipeline), pay, next, sink, nullptr);
  require(gst_element_link_many(pay, next, sink, nullptr), "failed to link the payloader chain");
  simaai::neat::pipeline_internal::attach_rtp_payloader_pts_timeline_probes(pipeline);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  GstPad* head = gst_element_get_static_pad(pay, "sink");
  ChainSegments out;
  out.sent = gst_event_new_segment(&segment);
  gst_pad_send_event(head, gst_event_new_stream_start("t"));
  GstCaps* parsed = gst_caps_from_string(caps);
  gst_pad_send_event(head, gst_event_new_caps(parsed));
  gst_caps_unref(parsed);
  gst_pad_send_event(head, gst_event_ref(out.sent));
  // The payloader forwards its segment together with the first buffer.
  const std::string nal = std::string("\0\0\0\1", 4) + std::string(payload, payload_size);
  GstBuffer* buffer = gst_buffer_new_memdup(nal.data(), nal.size());
  GST_BUFFER_PTS(buffer) = 0;
  gst_pad_chain(head, buffer);
  gst_object_unref(head);
  out.payloader = sticky_segment(pay, "sink");
  out.downstream = sticky_segment(next, "sink");
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  return out;
}

const GstSegment* segment_of(GstEvent* event) {
  const GstSegment* segment = nullptr;
  gst_event_parse_segment(event, &segment);
  return segment;
}

// Elements behind a payloader keep the upstream segment, so a synchronized sink paces as before.
void elements_after_payloader_see_the_upstream_segment() {
  simaai::neat::gst_init_once();
  const struct {
    const char* factory;
    const char* caps;
    const char* nal; // one non-IDR slice NAL unit after the start code
    std::size_t nal_size;
  } payloaders[] = {
      {"rtph264pay", "video/x-h264,stream-format=byte-stream,alignment=au", "\x41\x9a\x00\x00", 4},
      {"rtph265pay", "video/x-h265,stream-format=byte-stream,alignment=au", "\x02\x01\x00\x00", 4},
  };
  GstSegment zero;
  gst_segment_init(&zero, GST_FORMAT_TIME);
  for (const auto& payloader : payloaders) {
    const std::string name = payloader.factory;
    const GstSegment shifted = offset_time_segment();
    ChainSegments shifted_chain = segments_after_payloader(
        payloader.factory, payloader.caps, payloader.nal, payloader.nal_size, shifted);
    require(shifted_chain.payloader != nullptr, name + ": no segment reached the payloader");
    require(shifted_chain.downstream != nullptr, name + ": no segment reached the next element");
    require(segment_of(shifted_chain.payloader)->start == 0 &&
                segment_of(shifted_chain.payloader)->time == 0,
            name + ": payloader saw a shifted segment");
    require(gst_segment_is_equal(segment_of(shifted_chain.downstream), &shifted),
            name + ": the element behind the payloader did not get the upstream segment");
    require(gst_event_get_seqnum(shifted_chain.downstream) ==
                gst_event_get_seqnum(shifted_chain.sent),
            name + ": restored segment must keep the upstream seqnum");
    gst_event_unref(shifted_chain.sent);
    gst_event_unref(shifted_chain.payloader);
    gst_event_unref(shifted_chain.downstream);

    ChainSegments zero_chain = segments_after_payloader(payloader.factory, payloader.caps,
                                                        payloader.nal, payloader.nal_size, zero);
    require(zero_chain.downstream != nullptr, name + ": zero segment did not reach the sink");
    require(gst_segment_is_equal(segment_of(zero_chain.downstream), &zero),
            name + ": an already-zero segment must stay as is");
    gst_event_unref(zero_chain.sent);
    if (zero_chain.payloader)
      gst_event_unref(zero_chain.payloader);
    gst_event_unref(zero_chain.downstream);
  }
}

using shifted_timeline_fixture::Edit;

std::vector<std::int64_t> edit_pts(const std::vector<Edit>& edits) {
  std::vector<std::int64_t> pts;
  for (const Edit& edit : edits) {
    for (int frame = 0; frame < edit.frames; ++frame)
      pts.push_back(static_cast<std::int64_t>(shifted_timeline_fixture::frame_pts(edit, frame)));
  }
  return pts;
}

// `frames` encoded frames whose timeline the shift element sets from the edit list.
std::string shifted_source(int frames, const std::string& encoder) {
  return "videotestsrc num-buffers=" + std::to_string(frames) +
         " ! video/x-raw,format=I420,width=160,height=96,framerate=30/1 ! " + encoder + " ! " +
         shifted_timeline_fixture::kElement;
}

// What came out of one shifted JPEG pipeline.
struct JpegRun {
  std::vector<std::uint32_t> rtp;
  std::vector<std::chrono::steady_clock::time_point> at;
  std::vector<shifted_timeline_fixture::Produced> produced;
  std::vector<std::pair<GstClockTime, GstClockTime>> segments_after; // (start, base) of "after"
  gint64 ts_offset = 0;                                              // of the element "snk"
};

GstPadProbeReturn note_segment(GstPad*, GstPadProbeInfo* info, gpointer run) {
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (event && GST_EVENT_TYPE(event) == GST_EVENT_SEGMENT) {
    static_cast<JpegRun*>(run)->segments_after.emplace_back(segment_of(event)->start,
                                                            segment_of(event)->base);
  }
  return GST_PAD_PROBE_OK;
}

// Sends the frames of `edits` through the shift element and `tail_format` (one %d: the port),
// and reads until `expected` frames arrived.
JpegRun run_jpeg_through(const std::vector<Edit>& edits, const std::string& tail_format,
                         std::size_t expected) {
  shifted_timeline_fixture::set_edits(edits);
  const std::size_t frames = edit_pts(edits).size();
  sima_test::UdpReceiver receiver(0);
  char tail[512];
  std::snprintf(tail, sizeof(tail), tail_format.c_str(), receiver.port());
  const std::string description =
      shifted_source(static_cast<int>(frames), "jpegenc") + " ! " + tail;
  GstElement* pipeline = gst_parse_launch(description.c_str(), nullptr);
  require(pipeline != nullptr, "failed to parse: " + description);
  simaai::neat::pipeline_internal::attach_rtp_payloader_pts_timeline_probes(pipeline);
  JpegRun run;
  if (GstElement* after = gst_bin_get_by_name(GST_BIN(pipeline), "after")) {
    GstPad* pad = gst_element_get_static_pad(after, "sink");
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, note_segment, &run, nullptr);
    gst_object_unref(pad);
    gst_object_unref(after);
  }
  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  run.rtp = marker_rtp_timestamps(receiver, expected, &run.at);
  if (GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "snk")) {
    g_object_get(sink, "ts-offset", &run.ts_offset, nullptr);
    gst_object_unref(sink);
  }
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  run.produced = shifted_timeline_fixture::produced();
  return run;
}

// A sender that paced on the raw PTS would hold each frame for the five second segment offset.
// The bound leaves room for a slow start; measured delays are at most a few hundred milliseconds.
void require_sent_promptly(const std::vector<shifted_timeline_fixture::Produced>& produced,
                           const std::vector<std::chrono::steady_clock::time_point>& at,
                           const std::string& label) {
  require(at.size() == produced.size() && !at.empty(), label + ": frames and packets differ");
  for (std::size_t i = 0; i < at.size(); ++i) {
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(at[i] - produced[i].at).count();
    require(ms < 2000, label + ": frame " + std::to_string(i) + " left " + std::to_string(ms) +
                           " ms after it was produced");
  }
}

// RTP follows the PTS of every frame of `edits` through rtpjpegpay (upstream segments restored
// behind it) and through the combined sink when registered. The combined sink clips to its
// segment and sends only the frames from `sink_first_frame` on. Returns the stock payloader's
// RTP.
std::vector<std::uint32_t> require_jpeg_rtp_follows_pts(const std::vector<Edit>& edits, bool sync,
                                                        const std::string& label,
                                                        std::size_t sink_first_frame = 0) {
  simaai::neat::gst_init_once();
  // Decided before any stand-in is registered: the real sink exists only with a Scheduler that
  // ships it.
  const bool real_sink =
      simaai::neat::element_exists(simaai::neat::internal::kJpegRtpUdpSinkFactory);
  std::cout << "[info] " << label << ": neatjpegudpsink " << (real_sink ? "ran" : "not registered")
            << "\n";
  const std::string send =
      std::string(" host=127.0.0.1 port=%d async=false sync=") + (sync ? "true" : "false");
  const auto pts = edit_pts(edits);

  const JpegRun stock = run_jpeg_through(
      edits, "rtpjpegpay timestamp-offset=0 ! identity name=after ! udpsink" + send, pts.size());
  require_rtp_follows_pts(stock.rtp, pts, label + " rtpjpegpay");
  require(stock.segments_after.size() == edits.size(),
          label + ": the element behind the payloader saw " +
              std::to_string(stock.segments_after.size()) + " segments");
  for (std::size_t i = 0; i < edits.size(); ++i) {
    require(stock.segments_after[i] == std::make_pair(edits[i].start, edits[i].base),
            label + ": segment " + std::to_string(i) + " behind the payloader is not upstream's");
  }
  if (sync)
    require_sent_promptly(stock.produced, stock.at, label + " rtpjpegpay");

  if (real_sink) {
    const std::vector<std::int64_t> sink_pts(
        pts.begin() + static_cast<std::ptrdiff_t>(sink_first_frame), pts.end());
    const JpegRun combined =
        run_jpeg_through(edits,
                         std::string(simaai::neat::internal::kJpegRtpUdpSinkFactory) +
                             " name=snk timestamp-offset=0" + send,
                         sink_pts.size());
    require_rtp_follows_pts(combined.rtp, sink_pts, label + " neatjpegudpsink");
    require(combined.ts_offset ==
                static_cast<gint64>(edits.back().base) - static_cast<gint64>(edits.back().start),
            label + ": neatjpegudpsink ts-offset is " + std::to_string(combined.ts_offset));
    if (sync)
      require_sent_promptly(combined.produced, combined.at, label + " neatjpegudpsink");
  }
  return stock.rtp;
}

void jpeg_rtp_follows_shifted_pts() {
  require_jpeg_rtp_follows_pts({{GST_SECOND, 0, GST_SECOND, kJpegFrames}}, false, "shifted");
}

// Two edits as qtdemux announces them: the media time restarts and the base carries on. RTP
// follows the raw PTS, so it steps back where the second edit begins.
void jpeg_rtp_follows_pts_across_edits() {
  const auto rtp =
      require_jpeg_rtp_follows_pts({{2070 * GST_MSECOND, 0, 2070 * GST_MSECOND, 3},
                                    {70 * GST_MSECOND, GST_SECOND, 70 * GST_MSECOND, 3}},
                                   false, "two edits");
  require(static_cast<std::int32_t>(rtp[3] - rtp[2]) < 0, "rtp must step back at the second edit");
}

// A live stream's segment: a non-zero start that is already on the PTS timeline.
void jpeg_rtp_follows_aligned_pts() {
  require_jpeg_rtp_follows_pts({{GST_SECOND, GST_SECOND, GST_SECOND, kJpegFrames}}, false,
                               "aligned");
}

// A zero-based segment after a shifted one must reach the next element as it is.
void jpeg_rtp_follows_pts_after_zero_based_segment() {
  require_jpeg_rtp_follows_pts({{2 * GST_SECOND, 0, 2 * GST_SECOND, 3}, {0, 0, 0, 3}}, false,
                               "zero-based after shifted");
}

// A trimmed file's pre-roll: six frames from 900 ms in a segment that starts at 1 s, so three
// lie before the start. Which of them are sent is what it was without the probes:
// - rtpjpegpay does not clip, and its packets carry no duration, so the udpsink behind it (which
//   gets the upstream segment back) does not clip them either: all six go out, each with its PTS.
// - the combined sink clips the frames that end before its segment starts: the last three go
//   out, the first of them at 1 s, 90000 ticks.
void jpeg_rtp_follows_pts_before_segment_start() {
  const auto rtp = require_jpeg_rtp_follows_pts({{GST_SECOND, 0, 900 * GST_MSECOND, 6}}, false,
                                                "pre-roll", /*sink_first_frame=*/3);
  require(rtp.size() == 6 && rtp[0] == 81000 && rtp[3] == 90000,
          "pre-roll: rtpjpegpay must send all six frames from 81000 ticks on");
}

// With a one second offset between PTS and running time, a synchronized sender sends at once.
void synchronized_jpeg_sender_sends_without_waiting() {
  require_jpeg_rtp_follows_pts({{5 * GST_SECOND, 0, 5 * GST_SECOND, kJpegFrames}}, true,
                               "synchronized");
}

// The payloader of a built graph, found by factory (null when the graph has none); caller unrefs.
GstElement* find_payloader(GstElement* pipeline) {
  GstElement* found = nullptr;
  GstIterator* iterator = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue item = G_VALUE_INIT;
  while (!found && gst_iterator_next(iterator, &item) == GST_ITERATOR_OK) {
    auto* element = GST_ELEMENT(g_value_get_object(&item));
    GstElementFactory* factory = gst_element_get_factory(element);
    const char* name = factory ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)) : nullptr;
    for (const char* candidate : {"rtph264pay", "rtph265pay", "rtpjpegpay",
                                  simaai::neat::internal::kJpegRtpUdpSinkFactory}) {
      if (g_strcmp0(name, candidate) == 0)
        found = GST_ELEMENT(gst_object_ref(element));
    }
    g_value_reset(&item);
  }
  g_value_unset(&item);
  gst_iterator_free(iterator);
  return found;
}

// A shifted segment sent to a built graph's payloader must arrive zero-based (probes attached).
// With `upstream_flows` the graph's own segment is awaited first so it cannot overwrite ours.
void require_built_payloader_zeroes_segment(const std::vector<GstElement*>& pipelines,
                                            bool upstream_flows, const std::string& label) {
  GstElement* payloader = nullptr;
  for (GstElement* pipeline : pipelines) {
    if (pipeline && (payloader = find_payloader(pipeline)))
      break;
  }
  require(payloader != nullptr, label + ": the built graph has no payloader");
  GstPad* sink = gst_element_get_static_pad(payloader, "sink");
  if (upstream_flows) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    GstEvent* flowing = nullptr;
    while (!(flowing = gst_pad_get_sticky_event(sink, GST_EVENT_SEGMENT, 0)) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    require(flowing != nullptr, label + ": no upstream segment reached the payloader");
    gst_event_unref(flowing);
  } else {
    gst_pad_send_event(sink, gst_event_new_stream_start("t"));
  }
  require_shifted_segment_moved(payloader, sink, label);
  gst_object_unref(sink);
  gst_object_unref(payloader);
}

// A pushed encoded H.264 stream (run_input_stream_internal).
void input_fed_sender_zeroes_segment() {
  simaai::neat::gst_init_once();
  sima_test::UdpReceiver receiver(0);
  InputOptions input;
  input.payload_type = PayloadType::Encoded;
  input.format = FormatTag::ENCODED;
  input.caps_override = "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au";
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  auto options = nodes::groups::VideoSenderOptions::Passthrough(nodes::groups::RtspCodec::H264);
  options.host = "127.0.0.1";
  options.video_port_base = receiver.port();
  Graph graph("rtp_ts_input_sender");
  graph.add(nodes::Input(input));
  graph.add(nodes::groups::VideoSender(options));
  // The seed carries the stream's shape; it is not sent.
  const char* caps = "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au";
  const char nal[] = {0, 0, 0, 1, 0x41, static_cast<char>(0x9a), 0, 0};
  GstCaps* seed_caps = gst_caps_from_string(caps);
  GstBuffer* buffer = gst_buffer_new_memdup(nal, sizeof(nal));
  GstSample* gst_sample = gst_sample_new(buffer, seed_caps, nullptr, nullptr);
  Sample seed;
  seed.kind = SampleKind::TensorSet;
  seed.payload_type = PayloadType::Encoded;
  seed.media_type = "video/x-h264";
  seed.caps_string = caps;
  seed.tensors = TensorList{from_gst_sample(gst_sample)};
  gst_sample_unref(gst_sample);
  gst_buffer_unref(buffer);
  gst_caps_unref(seed_caps);
  Run run = graph.build(seed);
  const auto core = run_internal::core(run);
  require_built_payloader_zeroes_segment({core->pipeline.stream.pipeline_handle()},
                                         /*upstream_flows=*/false, "input-fed sender");
  run.stop();
}

// Two live JPEG sources fanned into one VideoSender: the compiler fuses them behind a mux
// (session_build_fused_realtime_source_stream_internal).
void fused_fan_in_sender_zeroes_segment() {
  simaai::neat::gst_init_once();
  sima_test::UdpReceiver receiver(0);
  auto options = nodes::groups::VideoSenderOptions::Passthrough(nodes::groups::RtspCodec::MJPEG);
  options.host = "127.0.0.1";
  options.video_port_base = receiver.port();
  Graph app("rtp_ts_fused_sender");
  Graph sender = nodes::groups::VideoSender(options);
  for (int stream = 0; stream < 2; ++stream) {
    Graph source("fused_source" + std::to_string(stream));
    source.add(nodes::Custom("videotestsrc is-live=true ! "
                             "video/x-raw,format=I420,width=160,height=96,framerate=30/1 ! "
                             "jpegenc ! image/jpeg",
                             InputRole::Source));
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    link.stream_id = "stream" + std::to_string(stream);
    app.connect(source, sender, link);
  }
  Run run = app.build();
  const auto core = run_internal::core(run);
  std::vector<GstElement*> pipelines;
  bool fused = false;
  for (const auto& pipe : core->graph_execution().pipelines) {
    fused = fused || (pipe && pipe->seg.fused_realtime_ingress.has_value());
    if (pipe && pipe->run_core)
      pipelines.push_back(pipe->run_core->pipeline.stream.pipeline_handle());
  }
  require(fused, "the two live sources must fuse into one realtime ingress");
  require_built_payloader_zeroes_segment(pipelines, /*upstream_flows=*/true, "fused sender");
  run.stop();
}

// A Core-built sender fed by `source`, whose frames start one second into the timeline: RTP must
// equal the PTS the source produced, and a synchronized sender must not wait for the offset.
void require_core_sender_follows_pts(const std::string& source, nodes::groups::RtspCodec codec,
                                     bool sync, const std::string& label) {
  simaai::neat::gst_init_once();
  shifted_timeline_fixture::set_edits({{5 * GST_SECOND, 0, 5 * GST_SECOND, kJpegFrames}});
  sima_test::UdpReceiver receiver(0);
  auto options = nodes::groups::VideoSenderOptions::Passthrough(codec);
  options.host = "127.0.0.1";
  options.video_port_base = receiver.port();
  options.sync = sync;
  Graph graph("rtp_ts_shifted_sender");
  graph.add(nodes::Custom(source, InputRole::Source));
  graph.add(nodes::groups::VideoSender(options));
  Run run = graph.build();
  std::vector<std::chrono::steady_clock::time_point> at;
  const auto rtp = marker_rtp_timestamps(receiver, static_cast<std::size_t>(kJpegFrames), &at);
  run.stop();
  const auto produced = shifted_timeline_fixture::produced();
  std::vector<std::int64_t> pts;
  for (const auto& frame : produced)
    pts.push_back(static_cast<std::int64_t>(frame.pts));
  require_rtp_follows_pts(rtp, pts, label);
  if (sync)
    require_sent_promptly(produced, at, label);
}

void core_mjpeg_sender_rtp_follows_shifted_pts() {
  for (const bool sync : {false, true}) {
    require_core_sender_follows_pts(shifted_source(kJpegFrames, "jpegenc") + " ! image/jpeg",
                                    nodes::groups::RtspCodec::MJPEG, sync,
                                    sync ? "mjpeg sender, sync" : "mjpeg sender");
  }
}

// Needs a software H.265 encoder in the plugin set.
void core_h265_sender_rtp_follows_shifted_pts() {
  simaai::neat::gst_init_once();
  if (!simaai::neat::element_exists("x265enc")) {
    std::cout << "[info] h265 sender: x265enc not registered, case not run\n";
    return;
  }
  require_core_sender_follows_pts(
      shifted_source(kJpegFrames, "x265enc tune=zerolatency speed-preset=ultrafast ! h265parse") +
          " ! video/x-h265,stream-format=byte-stream,alignment=au",
      nodes::groups::RtspCodec::H265, false, "h265 sender");
}

} // namespace

RUN_TEST("unit_video_sender_rtp_timestamp_regression_test", ([] {
           passthrough_rtp_follows_sample_pts();
           segment_helper_moves_only_shifted_segments();
           segment_probe_replaces_only_shifted_time_segments();
           jpeg_rtp_follows_shifted_pts();
           jpeg_rtp_follows_pts_across_edits();
           jpeg_rtp_follows_aligned_pts();
           jpeg_rtp_follows_pts_after_zero_based_segment();
           jpeg_rtp_follows_pts_before_segment_start();
           synchronized_jpeg_sender_sends_without_waiting();
           core_mjpeg_sender_rtp_follows_shifted_pts();
           core_h265_sender_rtp_follows_shifted_pts();
           input_fed_sender_zeroes_segment();
           fused_fan_in_sender_zeroes_segment();
           sink_ts_offset_follows_the_segment();
           attached_probe_moves_segment_on_any_payloader();
           elements_after_payloader_see_the_upstream_segment();
         }));
