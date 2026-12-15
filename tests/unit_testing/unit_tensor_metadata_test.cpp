// Tensor::metadata(): the Stamp and the media facts a Tensor carries, and what each way of making a
// Tensor from another keeps of them. No device and no Run: the envelopes are made here as a pull
// makes them (the Dataflow pull's helper writes the same members).
#include "pipeline/Tensor.h"
#include "pipeline/internal/SampleProjection.h"
#include "test_main.h"
#if defined(SIMANEAT_WITH_DATAFLOW)
#include "pipeline/runtime/DataflowTensorCodec.h"
#endif

#include <memory>
#include <optional>
#include <string>
#include <utility>

using namespace simaai::neat;

namespace {

Tensor cpu_tensor() {
  Tensor t;
  t.dtype = TensorDType::UInt8;
  t.layout = TensorLayout::HWC;
  t.shape = {2, 4, 1};
  t.strides_bytes = {4, 1, 1};
  t.storage = make_cpu_owned_storage(8);
  return t;
}

Stamp camera_stamp() {
  Stamp s;
  s.stream = 3;
  s.stream_name = "cam0";
  s.seq = 12;
  s.frame_id = 11;
  s.source_time = TimePoint{123456789, ClockId::Monotonic};
  return s;
}

TensorMetadata::Media camera_media() {
  TensorMetadata::Media m;
  m.pts_ns = 33333333;
  m.dts_ns = 33333333;
  m.duration_ns = 33333333;
  m.wall_ns = 1796900000000000000;
  m.codec = EncodedSpec::Codec::H264;
  m.keyframe = true;
  m.after_loss = true;
  m.concealed = false;
  m.lost = 2;
  m.coded_width = 1280;
  m.coded_height = 736;
  m.crop_left = 0;
  m.crop_top = 8;
  m.decode_ns = 4000000;
  m.exposure_ns = 8000000;
  m.instant = TensorMetadata::Media::Instant::FrameEnd;
  return m;
}

bool same_media(const TensorMetadata::Media& a, const TensorMetadata::Media& b) {
  return a.pts_ns == b.pts_ns && a.dts_ns == b.dts_ns && a.duration_ns == b.duration_ns &&
         a.wall_ns == b.wall_ns && a.codec == b.codec && a.keyframe == b.keyframe &&
         a.after_loss == b.after_loss && a.concealed == b.concealed && a.lost == b.lost &&
         a.coded_width == b.coded_width && a.coded_height == b.coded_height &&
         a.crop_left == b.crop_left && a.crop_top == b.crop_top && a.decode_ns == b.decode_ns &&
         a.exposure_ns == b.exposure_ns && a.instant == b.instant;
}

bool same_stamp(const Stamp& a, const Stamp& b) {
  return a.stream == b.stream && a.stream_name == b.stream_name && a.seq == b.seq &&
         a.frame_id == b.frame_id && a.source_time == b.source_time &&
         a.publish_time == b.publish_time && a.flags == b.flags;
}

// What a Dataflow pull of a camera frame makes: one envelope with the stamp and the media.
Tensor pulled_camera_frame() {
  auto envelope = std::make_shared<TensorEnvelope>();
  envelope->stamp = camera_stamp();
  envelope->media = camera_media();
  Tensor t = cpu_tensor();
  t.envelope = std::move(envelope);
  return t;
}

void require_camera(const Tensor& t, const char* what) {
  const TensorMetadata md = t.metadata();
  require(same_stamp(md.stamp, camera_stamp()), std::string(what) + ": stamp");
  require(same_stamp(md.stamp, t.stamp()), std::string(what) + ": stamp equals stamp()");
  require(md.media.has_value() && same_media(*md.media, camera_media()),
          std::string(what) + ": media");
}

} // namespace

// The Dataflow pull's helper (core_media): only in a build with the Dataflow runtime.
void dataflow_media_rows() {
#if defined(SIMANEAT_WITH_DATAFLOW)
  { // The Dataflow pull's helper: a row without its own duration takes the camera's frame
    // duration (the one its Sample form gives); a row's own duration is kept; no row, no
    // media.
    namespace df = ::simaai::dataflow;
    using simaai::neat::runtime::dataflow_codec::core_media;
    constexpr std::int64_t kFrame = 33'333'333;
    df::MediaRow row;
    row.pts = 66'666'666;
    row.codec = df::MediaRow::Codec::H264;
    row.flags = df::MediaRow::kKeyframe;
    std::optional<TensorMetadata::Media> m;
    core_media(&row, m, kFrame);
    require(m && m->duration_ns == kFrame && m->pts_ns == 66'666'666 && m->keyframe &&
                m->codec == EncodedSpec::Codec::H264,
            "row without a duration: the camera's frame duration");
    m.reset();
    core_media(&row, m);
    require(m && m->duration_ns == -1, "row without a duration, no rate: unknown");
    row.duration = 40'000'000;
    m.reset();
    core_media(&row, m, kFrame);
    require(m && m->duration_ns == 40'000'000, "row with a duration: its own");
    m.reset();
    core_media(nullptr, m, kFrame);
    require(!m.has_value(), "no row: no media");
  }
  { // A camera frame's time: the exposure in ns (0 us in the row: unknown, -1), the instant
    // source_time marks, and the wall clock of that instant as the row gives it.
    namespace df = ::simaai::dataflow;
    using simaai::neat::runtime::dataflow_codec::core_media;
    using Instant = TensorMetadata::Media::Instant;
    df::MediaRow row;
    require(row.exposure_us == 0 && row.instant == df::MediaRow::Instant::Unknown,
            "the runtime's row: no exposure, no instant");
    std::optional<TensorMetadata::Media> m;
    core_media(&row, m);
    require(m && m->exposure_ns == -1 && m->instant == Instant::Unknown && m->wall_ns == 0,
            "row without exposure or instant: unknown");
    const std::pair<df::MediaRow::Instant, Instant> instants[] = {
        {df::MediaRow::Instant::Unknown, Instant::Unknown},
        {df::MediaRow::Instant::ExposureStart, Instant::ExposureStart},
        {df::MediaRow::Instant::FrameEnd, Instant::FrameEnd},
        {df::MediaRow::Instant::Arrival, Instant::Arrival}};
    for (const auto& [in, out] : instants) {
      row.instant = in;
      row.exposure_us = 16'667;
      row.wall = 1'796'900'000'123'456'789;
      m.reset();
      core_media(&row, m);
      require(m && m->instant == out && m->exposure_ns == 16'667'000 &&
                  m->wall_ns == 1'796'900'000'123'456'789,
              "instant " + std::to_string(static_cast<int>(in)) + ": mapped, exposure in ns");
    }
    row.exposure_us = 0;
    m.reset();
    core_media(&row, m);
    require(m && m->exposure_ns == -1 && m->instant == Instant::Arrival,
            "an exposure of 0 us: unknown (-1)");
  }
  { // The envelope a pull gives a camera frame, in a Sample's tensor as in a TensorList
    // (pulled_envelope): the stamp and the media row; the Sample's own fields follow that stamp.
    // A message without a media row gives no media.
    namespace df = ::simaai::dataflow;
    using simaai::neat::runtime::dataflow_codec::pulled_envelope;
    pipeline_internal::StreamNames streams("cam");
    df::Stamp at;
    at.stream = df::StreamId{streams.intern("cam")};
    at.seq = 7;
    at.frame_id = 6;
    at.source_time = df::TimePoint{1'000'000'000, df::ClockId::Monotonic};
    df::MediaRow row;
    row.pts = 240'000'000;
    row.codec = df::MediaRow::Codec::H265;
    row.flags = df::MediaRow::kAfterLoss;
    row.lost = 3;
    row.exposure_us = 10'000;
    row.instant = df::MediaRow::Instant::FrameEnd;
    row.wall = 1'796'900'001'000'000'000;
    Tensor frame = cpu_tensor();
    frame.envelope = pulled_envelope(at, &row, streams, 40'000'000);
    const TensorMetadata md = frame.metadata();
    require(md.stamp.stream_name == "cam" && md.stamp.seq == 7 && md.stamp.frame_id == 6 &&
                md.stamp.source_time.ns == 1'000'000'000,
            "camera frame: the stamp");
    require(md.media && md.media->pts_ns == 240'000'000 && md.media->duration_ns == 40'000'000 &&
                md.media->after_loss && md.media->lost == 3 &&
                md.media->codec == EncodedSpec::Codec::H265 &&
                md.media->exposure_ns == 10'000'000 &&
                md.media->instant == TensorMetadata::Media::Instant::FrameEnd &&
                md.media->wall_ns == 1'796'900'001'000'000'000,
            "camera frame: the media row");
    // A model's output computed from the frame: its port carries the frame's row, and the
    // pulled output tensor gives the same time facts.
    Tensor scores = cpu_tensor();
    scores.envelope = pulled_envelope(at, &row, streams, 40'000'000);
    const TensorMetadata out = scores.metadata();
    require(out.media && out.media->exposure_ns == 10'000'000 &&
                out.media->instant == TensorMetadata::Media::Instant::FrameEnd &&
                out.media->wall_ns == 1'796'900'001'000'000'000 &&
                out.stamp.source_time.ns == 1'000'000'000,
            "model output: the frame's exposure, instant and wall clock");
    Sample sample;
    pipeline_internal::apply_pulled_stamp(frame.stamp(), sample);
    require(sample.stream_id == "cam" && sample.frame_id == 6, "camera frame: the Sample's fields");
    require(!pulled_envelope(at, nullptr, streams)->media.has_value(), "no media row: no media");
  }
#endif
}

RUN_TEST("unit_tensor_metadata_test", ([] {
           { // A Tensor that never went through a Run: the default value.
             const TensorMetadata md = cpu_tensor().metadata();
             require(same_stamp(md.stamp, Stamp{}) && !md.media.has_value(),
                     "no envelope: default stamp, no media");
             const TensorMetadata::Media d{};
             require(d.pts_ns == -1 && d.dts_ns == -1 && d.duration_ns == -1 && d.wall_ns == 0 &&
                         d.codec == EncodedSpec::Codec::UNKNOWN && !d.keyframe && d.lost == -1 &&
                         d.decode_ns == -1 && d.exposure_ns == -1 &&
                         d.instant == TensorMetadata::Media::Instant::Unknown,
                     "Media's defaults read unknown");
           }
           const Tensor frame = pulled_camera_frame();
           require_camera(frame, "pulled");

           const Tensor copy = frame; // NOLINT(performance-unnecessary-copy-initialization)
           require_camera(copy, "copy");

           { // A new stamp keeps the media facts (with_stamp changes only the stamp).
             Stamp next = camera_stamp();
             next.frame_id = 99;
             const Tensor restamped = frame.with_stamp(next);
             const TensorMetadata md = restamped.metadata();
             require(md.stamp.frame_id == 99, "with_stamp: new stamp");
             require(md.media.has_value() && same_media(*md.media, camera_media()),
                     "with_stamp: media kept");
             require_camera(frame, "with_stamp leaves the source");
           }

           // A device transfer starts from the source Tensor: on a CPU tensor cpu() is the
           // source itself, and every transfer ends in a copy of it.
           require_camera(frame.cpu(), "cpu()");
           require_camera(frame.to_cpu_if_needed(), "to_cpu_if_needed()");

           { // A record's fields share the item's envelope (as the Dataflow pull sets them).
             const Tensor record = pipeline_internal::make_positional_record(
                 {cpu_tensor(), cpu_tensor()}, camera_stamp());
             auto envelope = std::make_shared<TensorEnvelope>(*record.envelope);
             envelope->media = camera_media();
             std::vector<Tensor> fields = envelope->fields;
             for (Tensor& field : fields) {
               field.envelope = envelope;
             }
             require_camera(fields[1], "record field");
           }

           { // clone() and contiguous() make new data: the default metadata (documented).
             require(!frame.clone().metadata().media.has_value() &&
                         same_stamp(frame.clone().metadata().stamp, Stamp{}),
                     "clone(): default metadata");
           }

           { // The envelope outlives whatever made it: the media facts are a value in it.
             Tensor kept;
             {
               const Tensor scoped = pulled_camera_frame();
               kept = scoped;
             }
             require_camera(kept, "kept after its source went");
           }

           { // A GStreamer pull (its projection of the pulled Sample): the stamp, no media.
             Sample sample;
             sample.kind = SampleKind::TensorSet;
             sample.tensors = {frame};
             const std::optional<TensorList> pulled =
                 pipeline_internal::tensors_from_pulled_sample(sample, camera_stamp());
             require(pulled && pulled->size() == 1U, "GStreamer projection: one tensor");
             const TensorMetadata md = pulled->front().metadata();
             require(same_stamp(md.stamp, camera_stamp()) && !md.media.has_value(),
                     "GStreamer projection: stamp, empty media");
           }

           dataflow_media_rows();
         }));
