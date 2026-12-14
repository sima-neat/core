// RTP timestamps sent by a VideoSender must follow Sample.pts_ns. The fixture is an MP4 with
// B-frames, whose edit-list start offset must not shift them.
#include "asset_utils.h"
#include "gst/GstInit.h"
#include "jpeg_rtp_udp_sink_fixture.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/sima/H264Parse.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/RtpPayloaderTimeline.h"
#include "test_main.h"
#include "test_utils.h"
#include "udp_test_utils.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kFrames = 12;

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

// RTP timestamp of the last packet of every access unit, in arrival (decode) order.
std::vector<std::uint32_t> sent_rtp_timestamps() {
  sima_test::UdpReceiver receiver(0);
  auto options = nodes::groups::VideoSenderOptions::Passthrough(nodes::groups::RtspCodec::H264);
  options.host = "127.0.0.1";
  options.video_port_base = receiver.port();

  Graph graph = demuxed_h264_source("rtp_ts_sender");
  graph.add(nodes::groups::VideoSender(options));
  Run run = graph.build();

  std::vector<std::uint32_t> timestamps;
  std::string packet;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (timestamps.size() < static_cast<std::size_t>(kFrames) &&
         std::chrono::steady_clock::now() < deadline) {
    if (!receiver.recv_one(&packet, 200) || packet.size() < 12)
      continue;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(packet.data());
    if ((bytes[1] & 0x80) == 0)
      continue;
    timestamps.push_back((std::uint32_t{bytes[4]} << 24) | (std::uint32_t{bytes[5]} << 16) |
                         (std::uint32_t{bytes[6]} << 8) | std::uint32_t{bytes[7]});
  }
  run.stop();
  return timestamps;
}

void passthrough_rtp_follows_sample_pts() {
  const auto pts = source_pts_ns();
  require(pts.front() > 0, "fixture must start at a non-zero presentation timestamp");

  const auto rtp = sent_rtp_timestamps();
  require(rtp.size() == pts.size(), "expected one marker packet per frame, got " +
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
  require(mismatches.empty(), "rtp timestamps differ from Sample.pts_ns:" + mismatches);
}

GstSegment offset_time_segment() {
  GstSegment segment;
  gst_segment_init(&segment, GST_FORMAT_TIME);
  segment.rate = 2.0;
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

// Runs the probe on `event` the way a pad would and returns the event left in the probe info.
GstEvent* run_probe(GstEvent* event) {
  GstPadProbeInfo info{};
  info.type = GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM;
  info.data = event;
  require(simaai::neat::pipeline_internal::rewrite_segment_to_pts_timeline(
              nullptr, &info, nullptr) == GST_PAD_PROBE_OK,
          "probe must let the event through");
  return GST_PAD_PROBE_INFO_EVENT(&info);
}

void segment_helper_zeroes_the_timeline() {
  simaai::neat::gst_init_once();
  using simaai::neat::pipeline_internal::pts_timeline_segment;

  const GstSegment shifted = offset_time_segment();
  const GstSegment zeroed = pts_timeline_segment(shifted);
  require(zeroed.start == 0 && zeroed.time == 0 && zeroed.base == 0 && zeroed.offset == 0 &&
              zeroed.position == 0 && zeroed.stop == GST_CLOCK_TIME_NONE,
          "TIME segment must start from zero and be open ended");
  require(zeroed.format == GST_FORMAT_TIME && zeroed.rate == 2.0 && zeroed.applied_rate == 0.5 &&
              zeroed.flags == GST_SEGMENT_FLAG_RESET && zeroed.duration == 7000,
          "format, rates, flags and duration must be kept");

  GstSegment zero;
  gst_segment_init(&zero, GST_FORMAT_TIME);
  const GstSegment zero_out = pts_timeline_segment(zero);
  require(gst_segment_is_equal(&zero_out, &zero), "zero TIME segment must be unchanged");

  GstSegment bytes;
  gst_segment_init(&bytes, GST_FORMAT_BYTES);
  bytes.start = 10;
  bytes.stop = 20;
  const GstSegment bytes_out = pts_timeline_segment(bytes);
  require(gst_segment_is_equal(&bytes_out, &bytes), "non-TIME segment must be unchanged");
}

void segment_probe_replaces_only_shifted_time_segments() {
  simaai::neat::gst_init_once();

  GstSegment zero;
  gst_segment_init(&zero, GST_FORMAT_TIME);
  GstSegment bytes;
  gst_segment_init(&bytes, GST_FORMAT_BYTES);
  bytes.start = 10;
  for (const GstSegment& untouched : {zero, bytes}) {
    GstEvent* event = gst_event_new_segment(&untouched);
    require(run_probe(event) == event, "segment that needs no rewrite must keep its event");
    gst_event_unref(event);
  }

  GstEvent* eos = gst_event_new_eos();
  require(run_probe(eos) == eos, "non-segment event must pass through untouched");
  gst_event_unref(eos);

  const GstSegment shifted = offset_time_segment();
  GstEvent* original = gst_event_new_segment(&shifted);
  const guint32 seqnum = gst_event_get_seqnum(original);
  gst_event_ref(original); // keep it alive to observe that the probe drops its own reference
  GstEvent* replaced = run_probe(original);
  require(replaced != original, "shifted TIME segment must be replaced");
  require(GST_MINI_OBJECT_REFCOUNT_VALUE(original) == 1, "probe must release the original event");
  require(gst_event_get_seqnum(replaced) == seqnum, "replacement must keep the seqnum");
  const GstSegment* out = nullptr;
  gst_event_parse_segment(replaced, &out);
  require(out && out->start == 0 && out->time == 0 && out->base == 0 &&
              out->stop == GST_CLOCK_TIME_NONE,
          "replacement must carry the zeroed segment");
  gst_event_unref(original);
  gst_event_unref(replaced);
}

// The payloader is found by factory, whatever its element name or nesting.
void attached_probe_zeroes_segment_on_any_payloader() {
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
    const GstSegment shifted = offset_time_segment();
    gst_pad_send_event(sink, gst_event_new_stream_start("t"));
    gst_pad_send_event(sink, gst_event_new_segment(&shifted));
    GstEvent* sticky = gst_pad_get_sticky_event(sink, GST_EVENT_SEGMENT, 0);
    require(sticky != nullptr, std::string(factory) + ": no segment reached the payloader");
    const GstSegment* seen = nullptr;
    gst_event_parse_segment(sticky, &seen);
    require(seen && seen->start == 0 && seen->time == 0 && seen->base == 0,
            std::string(factory) + ": payloader saw a shifted segment");
    gst_event_unref(sticky);
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
  }
}

} // namespace

RUN_TEST("unit_video_sender_rtp_timestamp_regression_test", ([] {
           segment_helper_zeroes_the_timeline();
           segment_probe_replaces_only_shifted_time_segments();
           attached_probe_zeroes_segment_on_any_payloader();
           passthrough_rtp_follows_sample_pts();
         }));
