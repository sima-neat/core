#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

// RTP timestamps sent by a VideoSender must follow Sample.pts_ns. The fixture is an MP4 with
// B-frames, whose edit-list start offset must not shift them.
#include "asset_utils.h"
#include "gst/GstInit.h"
#include "jpeg_rtp_udp_sink_fixture.h"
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
#include <cstdio>
#include <initializer_list>
#include <string>
#include <thread>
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
std::vector<std::uint32_t> marker_rtp_timestamps(sima_test::UdpReceiver& receiver,
                                                 std::size_t count) {
  std::vector<std::uint32_t> timestamps;
  std::string packet;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (timestamps.size() < count && std::chrono::steady_clock::now() < deadline) {
    if (!receiver.recv_one(&packet, 200) || packet.size() < 12)
      continue;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(packet.data());
    if ((bytes[1] & 0x80) == 0)
      continue;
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

// Moves the stream one second ahead: buffer PTS/DTS and the segment start, as a source with a
// start offset would.
GstPadProbeReturn shift_timeline_one_second(GstPad*, GstPadProbeInfo* info, gpointer) {
  if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) {
    GstBuffer* buffer = gst_buffer_make_writable(GST_PAD_PROBE_INFO_BUFFER(info));
    GST_BUFFER_PTS(buffer) += GST_SECOND;
    if (GST_BUFFER_DTS_IS_VALID(buffer))
      GST_BUFFER_DTS(buffer) += GST_SECOND;
    GST_PAD_PROBE_INFO_DATA(info) = buffer;
    return GST_PAD_PROBE_OK;
  }
  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (event && GST_EVENT_TYPE(event) == GST_EVENT_SEGMENT) {
    const GstSegment* in = nullptr;
    gst_event_parse_segment(event, &in);
    GstSegment shifted = *in;
    shifted.start = GST_SECOND;
    shifted.time = 0;
    shifted.position = GST_SECOND;
    GstEvent* replacement = gst_event_new_segment(&shifted);
    gst_event_unref(event);
    GST_PAD_PROBE_INFO_DATA(info) = replacement;
  }
  return GST_PAD_PROBE_OK;
}

// JPEG frames whose timeline starts at one second, sent through `tail`; returns the marker RTP
// timestamps seen on the wire.
std::vector<std::uint32_t> shifted_jpeg_rtp_timestamps(const std::string& tail_format) {
  sima_test::UdpReceiver receiver(0);
  char tail[512];
  std::snprintf(tail, sizeof(tail), tail_format.c_str(), receiver.port());
  const std::string description =
      "videotestsrc num-buffers=" + std::to_string(kJpegFrames) +
      " ! video/x-raw,format=I420,width=160,height=96,framerate=30/1 ! jpegenc ! identity "
      "name=shifter ! " +
      tail;
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(description.c_str(), &error);
  require(pipeline != nullptr, "failed to parse: " + description);
  GstElement* shifter = gst_bin_get_by_name(GST_BIN(pipeline), "shifter");
  GstPad* src = gst_element_get_static_pad(shifter, "src");
  gst_pad_add_probe(
      src,
      static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM),
      shift_timeline_one_second, nullptr, nullptr);
  gst_object_unref(src);
  gst_object_unref(shifter);
  simaai::neat::pipeline_internal::attach_rtp_payloader_pts_timeline_probes(pipeline);

  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* message = gst_bus_timed_pop_filtered(
      bus, 20 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  const bool eos = message && GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS;
  if (message)
    gst_message_unref(message);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  require(eos, "pipeline did not reach EOS: " + description);
  return marker_rtp_timestamps(receiver, static_cast<std::size_t>(kJpegFrames));
}

void require_follows_shifted_pts(const std::vector<std::uint32_t>& rtp, const std::string& label) {
  require(rtp.size() == static_cast<std::size_t>(kJpegFrames),
          label + ": expected one marker packet per frame, got " + std::to_string(rtp.size()));
  for (std::size_t i = 0; i < rtp.size(); ++i) {
    const std::uint64_t pts_ns = GST_SECOND + i * GST_SECOND / 30;
    const auto expected = static_cast<std::uint32_t>(pts_ns * 90000ULL / 1000000000ULL);
    const auto diff = static_cast<std::int32_t>(rtp[i] - expected);
    require(diff >= -1 && diff <= 1, label + ": frame " + std::to_string(i) + " rtp " +
                                         std::to_string(rtp[i]) + " expected " +
                                         std::to_string(expected));
  }
}

void jpeg_rtp_follows_shifted_pts() {
  simaai::neat::gst_init_once();
  // Decided before any stand-in is registered: the real sink exists only with a Scheduler that
  // ships it.
  const bool real_sink =
      simaai::neat::element_exists(simaai::neat::internal::kJpegRtpUdpSinkFactory);
  require_follows_shifted_pts(
      shifted_jpeg_rtp_timestamps(
          "rtpjpegpay timestamp-offset=0 ! udpsink host=127.0.0.1 port=%d sync=false async=false"),
      "rtpjpegpay");
  if (real_sink) {
    require_follows_shifted_pts(
        shifted_jpeg_rtp_timestamps(std::string(simaai::neat::internal::kJpegRtpUdpSinkFactory) +
                                    " host=127.0.0.1 port=%d timestamp-offset=0 sync=false "
                                    "async=false"),
        "neatjpegudpsink");
  }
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
  const GstSegment shifted = offset_time_segment();
  gst_pad_send_event(sink, gst_event_new_segment(&shifted));
  GstEvent* sticky = gst_pad_get_sticky_event(sink, GST_EVENT_SEGMENT, 0);
  require(sticky != nullptr, label + ": no segment reached the payloader");
  const GstSegment* seen = segment_of(sticky);
  require(seen->start == 0 && seen->time == 0 && seen->base == 0,
          label + ": payloader saw a shifted segment");
  gst_event_unref(sticky);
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

} // namespace

RUN_TEST("unit_video_sender_rtp_timestamp_regression_test", ([] {
           segment_helper_zeroes_the_timeline();
           segment_probe_replaces_only_shifted_time_segments();
           jpeg_rtp_follows_shifted_pts();
           input_fed_sender_zeroes_segment();
           fused_fan_in_sender_zeroes_segment();
           attached_probe_zeroes_segment_on_any_payloader();
           elements_after_payloader_see_the_upstream_segment();
           passthrough_rtp_follows_sample_pts();
         }));
