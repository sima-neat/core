// The video of a file and of an HTTP camera on the Dataflow backend (DataflowMediaReader.h).

#include "pipeline/runtime/DataflowMediaReader.h"

// Without libavformat's headers only a source analysis compiles this file: a build that links the
// Dataflow runtime requires them (CMakeLists.txt).
#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && __has_include(<libavformat/avformat.h>)

#include "nodes/io/HttpSource.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dataflow/media/unit_parser.h"

extern "C" {
#include <libavcodec/bsf.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
}

namespace simaai::neat::runtime {

namespace {

namespace df = pipeline_internal::df;
using df::MediaRow;
using df::media::StreamDescription;

constexpr const char* kWriteAgain =
    "Check that the file is complete, or write it again: ffmpeg -i input -c copy output.mp4";
constexpr const char* kEncodeAgain =
    "Encode the file again: ffmpeg -i input -c:v libx264 -pix_fmt yuv420p output.mp4";

std::string av_text(int error) {
  char text[AV_ERROR_MAX_STRING_SIZE] = {};
  av_strerror(error, text, sizeof text);
  return text;
}

df::Result<StreamDescription> describe(std::span<const std::byte> units) {
  return df::media::UnitParser::describe_stream(MediaRow::Codec::H264, units);
}

} // namespace

void DataflowMediaReader::Delete::operator()(AVFormatContext* format) const noexcept {
  avformat_close_input(&format);
}
void DataflowMediaReader::Delete::operator()(AVBSFContext* filter) const noexcept {
  av_bsf_free(&filter);
}
void DataflowMediaReader::Delete::operator()(AVPacket* packet) const noexcept {
  av_packet_free(&packet);
}

DataflowUnitReader::DataflowUnitReader(std::string node, std::string where)
    : node_(std::move(node)), where_(std::move(where)) {}

void DataflowUnitReader::refuse(const char* code, const std::string& fact, const char* hint) const {
  pipeline_internal::error_util::throw_session_error(
      code, where_ + ": node " + node_ + ": " + fact + ".", {}, hint);
}

DataflowUnitReader::Read DataflowUnitReader::fail(std::string why) {
  failure_ = std::move(why);
  return Read::Failed;
}

DataflowUnitReader::Read DataflowUnitReader::next() {
  if (stopping_) {
    return Read::Stopped;
  }
  if (!failure_.empty()) {
    return Read::Failed;
  }
  return std::exchange(first_kept_, false) ? Read::Unit : read();
}

DataflowMediaReader::DataflowMediaReader(const std::string& path, int video_track, std::string node,
                                         std::string where)
    : DataflowUnitReader(std::move(node), std::move(where)) {
  open_file(path);
  select_track(video_track);
  open_video();
}

void DataflowMediaReader::open_file(const std::string& path) {
  struct stat file {};
  if (::stat(path.c_str(), &file) != 0 && errno == ENOENT) {
    refuse(error_codes::kFileNotFound, "there is no such file", "Check the path.");
  }
  if (::access(path.c_str(), R_OK) != 0) {
    refuse(error_codes::kIoOpen,
           "it cannot be read (" + std::generic_category().message(errno) + ")",
           "Check the path and the file's permissions.");
  }
  if (!S_ISREG(file.st_mode)) { // a pipe would block here
    refuse(error_codes::kIoOpen, "it is not a file", "Give the path of an MP4 or MOV file.");
  }
  format_.reset(avformat_alloc_context());
  packet_.reset(av_packet_alloc());
  if (!format_ || !packet_) {
    throw std::bad_alloc();
  }
  format_->interrupt_callback = {
      [](void* stop) { return static_cast<std::atomic<bool>*>(stop)->load() ? 1 : 0; }, &stopping_};
  AVDictionary* options = nullptr;
  av_dict_set(&options, "protocol_whitelist", "file", 0);
  av_dict_set(&options, "ignore_editlist", "1", 0);
  AVFormatContext* opened = format_.release(); // freed by the call when it fails
  const int rc =
      avformat_open_input(&opened, ("file:" + path).c_str(), av_find_input_format("mov"), &options);
  av_dict_free(&options);
  if (rc < 0) {
    refuse(error_codes::kIoOpen,
           "it is no MP4 or MOV file, or its index is cut off (" + av_text(rc) + ")",
           "This backend reads H.264 video from MP4 and MOV files. Put a stream of another file "
           "into one without encoding it again: ffmpeg -i input -c copy output.mp4");
  }
  format_.reset(opened);
}

void DataflowMediaReader::select_track(int video_track) {
  int videos = 0;
  for (unsigned i = 0; i < format_->nb_streams; ++i) {
    AVStream* const stream = format_->streams[i];
    stream->discard = AVDISCARD_ALL;
    const bool video = stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                       (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0;
    if (video && videos++ == video_track) {
      track_ = stream;
    }
  }
  if (videos == 0) {
    refuse(error_codes::kMediaFormat, "the file has no video", "Give a file with H.264 video.");
  }
  if (!track_) {
    refuse(error_codes::kOptionOutOfRange,
           "the file has " + std::to_string(videos) + " video track(s), and track " +
               std::to_string(video_track) + " is asked, counted from 0",
           "Set VideoInputGroupOptions::demux_video_pad_index (VideoTrackSelect's index) to a "
           "track of the file.");
  }
  track_->discard = AVDISCARD_DEFAULT;
  if (track_->codecpar->codec_id != AV_CODEC_ID_H264) {
    refuse(error_codes::kMediaFormat,
           std::string("the file's video is ") + avcodec_get_name(track_->codecpar->codec_id) +
               ", and VideoInputGroup decodes H.264",
           kEncodeAgain);
  }
}

// The filter for units behind `header` (avcC), at the start and when the header changes. 0, or
// libavcodec's error.
int DataflowMediaReader::open_filter(std::span<const std::uint8_t> header) {
  AVBSFContext* made = nullptr;
  int rc = av_bsf_alloc(av_bsf_get_by_name("h264_mp4toannexb"), &made);
  filter_.reset(made);
  if (rc >= 0) {
    rc = avcodec_parameters_copy(made->par_in, track_->codecpar);
  }
  if (rc >= 0) {
    av_freep(&made->par_in->extradata);
    made->par_in->extradata =
        static_cast<std::uint8_t*>(av_mallocz(header.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    made->par_in->extradata_size = static_cast<int>(header.size());
    if (!made->par_in->extradata) {
      return AVERROR(ENOMEM);
    }
    std::copy(header.begin(), header.end(), made->par_in->extradata);
    rc = av_bsf_init(made);
  }
  if (rc >= 0) {
    const auto* const sets = reinterpret_cast<const std::byte*>(made->par_out->extradata);
    header_sets_.assign(sets, sets + made->par_out->extradata_size);
  }
  return rc;
}

void DataflowMediaReader::open_video() {
  const AVCodecParameters& par = *track_->codecpar;
  const int rc = par.extradata_size > 0
                     ? open_filter({par.extradata, static_cast<std::size_t>(par.extradata_size)})
                     : AVERROR_INVALIDDATA;
  if (rc < 0) {
    refuse(error_codes::kInvalidH264Stream,
           "the file's H.264 header (avcC) does not read (" + av_text(rc) + ")", kWriteAgain);
  }
  if (read_unit() != Read::Unit) {
    refuse(error_codes::kInvalidH264Stream,
           failure_.empty() ? "the file has no picture of its video" : failure_, kWriteAgain);
  }
  // The header's parameter sets, or the first unit's when the file keeps them there alone.
  df::Result<StreamDescription> described =
      describe(header_sets_.empty() ? unit_.bytes : header_sets_);
  if (df::failure(described) != nullptr) {
    refuse(error_codes::kInvalidH264Stream,
           "neither the file's header nor its first picture holds the H.264 parameter sets",
           kWriteAgain);
  }
  video_.description = std::get<StreamDescription>(described);
  const df::media::ParameterSetFacts& sets = video_.description.parameter_sets;
  if (sets.bit_depth_luma != 8U || sets.bit_depth_chroma != 8U ||
      video_.description.chroma_format != 1U) {
    refuse(error_codes::kMediaFormat,
           "its H.264 video has " +
               std::to_string(std::max(sets.bit_depth_luma, sets.bit_depth_chroma)) +
               " bits a sample and chroma format " +
               std::to_string(video_.description.chroma_format) +
               ", and the decoder takes 8-bit 4:2:0 (chroma format 1)",
           kEncodeAgain);
  }
  state_rate();
  first_kept_ = finish_unit() == Read::Unit;
  if (!first_kept_) {
    refuse(error_codes::kInvalidH264Stream, failure_, kEncodeAgain);
  }
}

// The rate as qtdemux and h264parse state it: the file's, else the parameter sets', else that of
// the first picture's duration (a fragmented file's header states none).
void DataflowMediaReader::state_rate() {
  const df::media::ParameterSetFacts& sets = video_.description.parameter_sets;
  AVRational rate = track_->r_frame_rate.num > 0 ? track_->r_frame_rate : track_->avg_frame_rate;
  if (rate.num <= 0 || rate.den <= 0) {
    const std::int64_t ticks = packet_->duration * track_->time_base.num;
    const bool timed = sets.time_scale > 0U && sets.num_units_in_tick > 0U;
    av_reduce(&rate.num, &rate.den, timed ? sets.time_scale : track_->time_base.den,
              timed ? std::int64_t{sets.num_units_in_tick} * 2 : ticks, INT32_MAX);
  }
  if (rate.num > 0 && rate.den > 0) {
    video_.fps_num = static_cast<std::uint32_t>(rate.num);
    video_.fps_den = static_cast<std::uint32_t>(rate.den);
    video_.description.framerate_milli = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        (std::uint64_t{video_.fps_num} * 1000U + video_.fps_den / 2U) / video_.fps_den,
        UINT32_MAX));
  }
}

// The track's next unit in `packet_` and `unit.bytes`, Annex B.
DataflowMediaReader::Read DataflowMediaReader::read_unit() {
  for (;;) {
    av_packet_unref(packet_.get());
    int rc = av_bsf_receive_packet(filter_.get(), packet_.get());
    if (rc == AVERROR(EAGAIN)) {
      rc = av_read_frame(format_.get(), packet_.get());
      if (stopping_) {
        return Read::Stopped;
      }
      if (rc == AVERROR_EOF || (rc >= 0 && (packet_->flags & AV_PKT_FLAG_CORRUPT) != 0)) {
        if (rc >= 0 || units_ < track_->nb_frames) {
          std::fprintf(stderr,
                       "[WARN] %s: the file is cut off: its video ends after picture %lld\n",
                       node_.c_str(), static_cast<long long>(units_));
        }
        return Read::End;
      }
      if (rc >= 0 && (packet_->stream_index != track_->index || packet_->size == 0)) {
        continue;
      }
      std::size_t size = 0;
      const std::uint8_t* const header =
          rc < 0 ? nullptr
                 : av_packet_get_side_data(packet_.get(), AV_PKT_DATA_NEW_EXTRADATA, &size);
      if (header) { // another header from this unit on
        rc = open_filter({header, size});
      }
      rc = rc < 0 ? rc : av_bsf_send_packet(filter_.get(), packet_.get());
      if (rc >= 0) {
        continue;
      }
    }
    if (rc < 0) {
      return fail("reading access unit " + std::to_string(units_) + " failed (" + av_text(rc) +
                  ")");
    }
    if (units_++ == 0 && packet_->dts != AV_NOPTS_VALUE && packet_->dts < 0) {
      shift_ = -packet_->dts;
    }
    unit_.bytes = std::as_bytes(std::span(packet_->data, static_cast<std::size_t>(packet_->size)));
    return Read::Unit;
  }
}

// The unit's row, and a keyframe's parameter sets, which the decoder's contract asks for.
DataflowMediaReader::Read DataflowMediaReader::finish_unit() {
  const auto nanoseconds = [this](std::int64_t time) {
    return av_rescale_q_rnd(time, track_->time_base, {1, 1'000'000'000}, AV_ROUND_DOWN);
  };
  unit_.row = {.pts = packet_->pts == AV_NOPTS_VALUE ? -1 : nanoseconds(packet_->pts + shift_),
               .dts = packet_->dts == AV_NOPTS_VALUE ? -1 : nanoseconds(packet_->dts + shift_),
               .duration = packet_->duration > 0 ? nanoseconds(packet_->duration) : -1,
               .codec = MediaRow::Codec::H264};
  if ((packet_->flags & AV_PKT_FLAG_KEY) != 0) {
    unit_.row.flags = MediaRow::kKeyframe;
    df::Result<StreamDescription> own = describe(unit_.bytes);
    if (df::failure(own) != nullptr) {
      with_sets_.assign(header_sets_.begin(), header_sets_.end());
      with_sets_.insert(with_sets_.end(), unit_.bytes.begin(), unit_.bytes.end());
      unit_.bytes = with_sets_;
      own = describe(unit_.bytes);
    }
    if (const auto* const d = std::get_if<StreamDescription>(&own)) {
      unit_.row.flags |= MediaRow::kParameterSets;
      // Another size than the first makes the decoder end the Run and say so.
      unit_.row.coded_width = static_cast<std::uint16_t>(d->coded_width);
      unit_.row.coded_height = static_cast<std::uint16_t>(d->coded_height);
      unit_.row.crop_left = static_cast<std::uint16_t>(d->crop_left);
      unit_.row.crop_top = static_cast<std::uint16_t>(d->crop_top);
    }
  }
  if (unit_.bytes.size() > video_.description.max_unit_bytes) {
    return fail("access unit " + std::to_string(units_ - 1) + " has " +
                std::to_string(unit_.bytes.size()) + " bytes, and the decoder takes " +
                std::to_string(video_.description.max_unit_bytes) + " for this frame size");
  }
  return Read::Unit;
}

DataflowMediaReader::Read DataflowMediaReader::read() {
  const Read read = read_unit();
  return read == Read::Unit ? finish_unit() : read;
}

// ---- an HTTP camera -----------------------------------------------------------------------------

namespace {

constexpr std::size_t kHttpRead = 32768; // libavformat's own buffer
/// The largest JPEG taken while the camera's frame size is not known: that of the decoder's
/// largest frame, 4096x2304.
constexpr std::size_t kLargestJpeg = std::size_t{4096} * 2304 * 3 / 2;
constexpr const char* kCheckCamera =
    "Check the URL, and that the camera answers from the DevKit. A login goes in front of the host "
    "in the URL (user:password@host). ssl_strict = false accepts a certificate that does not "
    "verify.";

std::int64_t steady_ns() {
  return std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string jpeg_text(const StreamDescription& jpeg) {
  return std::to_string(jpeg.width) + "x" + std::to_string(jpeg.height) +
         (jpeg.chroma_format == 2U ? " 4:2:2" : " 4:2:0");
}

} // namespace

void DataflowHttpReader::Close::operator()(AVIOContext* stream) const noexcept {
  avio_closep(&stream);
}

DataflowHttpReader::DataflowHttpReader(const HttpSourceOptions& options, std::string node,
                                       std::string where)
    : DataflowUnitReader(std::move(node), std::move(where)),
      timeout_(std::max(options.timeout_seconds, 0)) {
  // A camera that does not answer may be starting; any answer is final.
  for (int left = options.retries; !open(options); left -= left > 0 ? 1 : 0) {
    if (left == 0) {
      refuse(error_codes::kIoOpen, failure_, kCheckCamera);
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  opened_ = first_kept_ = true;
}

// One attempt, up to the first JPEG in unit_. False and failure_: the camera did not answer.
bool DataflowHttpReader::open(const HttpSourceOptions& options) {
  failure_.clear();
  picture_ = at_ = end_ = 0;
  begun_ = false;
  deadline_ = std::chrono::steady_clock::now() + timeout_;
  AVDictionary* settings = nullptr;
  av_dict_set(&settings, "protocol_whitelist", "http,https,tcp,tls,httpproxy", 0);
  av_dict_set(&settings, "timeout", "2147483647", 0); // us: interrupted() has the deadline
  av_dict_set(&settings, "seekable", "0", 0);         // no Range in the request
  av_dict_set(&settings, "icy", "0", 0);
  av_dict_set(&settings, "tls_verify", options.ssl_strict ? "1" : "0", 0);
  if (!options.user_agent.empty()) {
    av_dict_set(&settings, "user_agent", options.user_agent.c_str(), 0);
  }
  const AVIOInterruptCB interrupt{interrupted, this};
  AVIOContext* stream = nullptr;
  const int rc =
      avio_open2(&stream, options.location.c_str(), AVIO_FLAG_READ, &interrupt, &settings);
  av_dict_free(&settings);
  stream_.reset(stream);
  if (rc < 0) {
    if (rc == AVERROR_PROTOCOL_NOT_FOUND) {
      refuse(error_codes::kIoOpen, "the libavformat of this system reads no https:// address",
             "Install a libavformat with TLS, or give the camera's http:// address.");
    }
    if (rc != AVERROR_EXIT && rc < -4096) { // no system error: what the server answered
      refuse(error_codes::kIoOpen, "it cannot be read (" + av_text(rc) + ")", kCheckCamera);
    }
    fail(rc == AVERROR_EXIT ? silent() : "it does not answer (" + av_text(rc) + ")");
    return false;
  }
  // As GStreamer's multipartdemux: the answer starts with a boundary.
  Read got = Read::Unit;
  while (got == Read::Unit && at_ + 2 > end_) {
    got = receive();
    while (at_ < end_ && std::isspace(std::to_integer<unsigned char>(data_[at_])) != 0) {
      ++at_;
    }
  }
  if (got == Read::Unit && (data_[at_] != std::byte{'-'} || data_[at_ + 1] != std::byte{'-'})) {
    refuse(
        error_codes::kMediaFormat, "its answer is no multipart stream (multipart/x-mixed-replace)",
        "Give the URL of the camera's Motion JPEG stream, not that of a page or of one picture.");
  }
  got = got == Read::Unit ? read() : got;
  if (got == Read::End) {
    refuse(error_codes::kMediaFormat, "its stream ended without a JPEG picture", kCheckCamera);
  }
  if (got == Read::Failed && stream_->error == 0) { // the connection holds: its pictures
    refuse(error_codes::kMediaFormat, failure_, kCheckCamera);
  }
  return got == Read::Unit;
}

bool DataflowHttpReader::late() const noexcept {
  return timeout_.count() > 0 && std::chrono::steady_clock::now() >= deadline_;
}

std::string DataflowHttpReader::silent() const {
  return "it sent nothing for " + std::to_string(timeout_.count()) + " s (timeout_seconds)";
}

int DataflowHttpReader::interrupted(void* self) noexcept {
  const auto* const reader = static_cast<const DataflowHttpReader*>(self);
  return reader->stopping_ || reader->late() ? 1 : 0;
}

DataflowHttpReader::Read DataflowHttpReader::receive() {
  // What is still needed goes to the front: a picture in progress, or the bytes not looked at.
  if (const std::size_t from = std::min(begun_ ? picture_ : at_, end_); from > 0) {
    std::memmove(data_.data(), data_.data() + from, end_ - from);
    picture_ = 0;
    at_ -= from;
    end_ -= from;
  }
  if (data_.size() < end_ + kHttpRead) {
    data_.resize(end_ + kHttpRead);
  }
  if (opened_) { // the build's deadline is one for the whole attempt
    deadline_ = std::chrono::steady_clock::now() + timeout_;
  }
  const int got = avio_read_partial(
      stream_.get(), reinterpret_cast<unsigned char*>(data_.data() + end_), kHttpRead);
  if (stopping_) {
    return Read::Stopped;
  }
  if (got <= 0) {
    // The end of an answer that states no length is EIO there, as if the length were not reached.
    const bool end =
        got == 0 || got == AVERROR_EOF || (got == AVERROR(EIO) && avio_size(stream_.get()) < 0);
    return end      ? Read::End
           : late() ? fail(silent())
                    : fail("its connection was lost (" + av_text(got) + ")");
  }
  received_ = steady_ns();
  end_ += static_cast<std::size_t>(got);
  return Read::Unit;
}

// Goes on from at_ to the end of a JPEG: true when it is whole, [picture_, at_). What is outside of
// a JPEG, and one that the next cuts off, is passed over.
bool DataflowHttpReader::find_picture() {
  const auto byte = [this](std::size_t i) { return std::to_integer<unsigned>(data_[i]); };
  for (;;) {
    if (!begun_) {
      while (at_ + 3 <= end_ &&
             (byte(at_) != 0xFFU || byte(at_ + 1) != 0xD8U || byte(at_ + 2) != 0xFFU)) {
        ++at_;
      }
      if (at_ + 3 > end_) {
        return false;
      }
      begun_ = true;
      scan_ = false;
      picture_ = at_;
      at_ += 2;
      arrival_ = std::max(received_, arrival_ + 1); // two of one read: the times still rise
    }
    if (!scan_) { // a header segment, by its length
      if (at_ + 4 > end_) {
        return false;
      }
      const unsigned marker = byte(at_) == 0xFFU ? byte(at_ + 1) : 0U;
      const std::size_t length = byte(at_ + 2) << 8U | byte(at_ + 3);
      if (marker == 0xFFU) {
        ++at_; // a fill byte
      } else if (marker < 0xC0U || (marker >= 0xD0U && marker <= 0xD9U) || length < 2) {
        begun_ = false; // no JPEG, or the start of the next
      } else {
        scan_ = marker == 0xDAU;
        at_ += 2 + length;
      }
      continue;
    }
    // The picture's data, in which a marker is a restart (or a stuffed 0), the end, or a new start.
    while (at_ < end_ && byte(at_) != 0xFFU) {
      ++at_;
    }
    if (at_ + 2 > end_) {
      return false;
    }
    const unsigned marker = byte(at_ + 1);
    begun_ = marker != 0xD8U && marker != 0xD9U;
    if (marker == 0xD9U) {
      at_ += 2;
      return true;
    }
    at_ += !begun_ ? 0 : marker == 0xFFU ? 1 : 2;
  }
}

DataflowHttpReader::Read DataflowHttpReader::read() {
  StreamDescription& video = video_.description;
  for (;;) {
    const bool whole = find_picture();
    const std::size_t size = whole ? at_ - picture_ : begun_ ? end_ - picture_ : 0;
    if (const std::size_t most = video.width > 0U ? video.max_unit_bytes : kLargestJpeg;
        size > most) {
      return fail("one of its pictures has more than the " + std::to_string(most) +
                  " bytes that the decoder takes; lower the camera's JPEG quality");
    }
    if (!whole) {
      if (const Read got = receive(); got != Read::Unit) {
        return got;
      }
      continue;
    }
    unit_.bytes = std::span(data_).subspan(picture_, size);
    const df::Result<StreamDescription> described =
        df::media::UnitParser::describe_stream(MediaRow::Codec::Jpeg, unit_.bytes);
    if (const df::Error* const error = df::failure(described)) {
      if (error->code != df::ErrorCode::Unsupported) {
        continue; // its header does not read: passed over, as jpegparse does
      }
      return fail("the decoder does not take its JPEGs: set the camera to baseline JPEG (not "
                  "progressive) with 4:2:0 or 4:2:2 color");
    }
    const StreamDescription& jpeg = std::get<StreamDescription>(described);
    if (video.width == 0U) {
      video = jpeg;
    }
    // Refused here: a decoder that fails ends every camera of its Session.
    if (jpeg.width != video.width || jpeg.height != video.height ||
        jpeg.chroma_format != video.chroma_format) {
      return fail("its pictures changed from " + jpeg_text(video) + " to " + jpeg_text(jpeg) +
                  "; build the Graph again for the new ones");
    }
    unit_.row = {
        .pts = arrival_,
        .wall =
            std::chrono::nanoseconds(std::chrono::system_clock::now().time_since_epoch()).count() -
            (steady_ns() - arrival_),
        .codec = MediaRow::Codec::Jpeg,
        .flags = MediaRow::kKeyframe,
        .coded_width = static_cast<std::uint16_t>(jpeg.coded_width),
        .coded_height = static_cast<std::uint16_t>(jpeg.coded_height),
        .instant = MediaRow::Instant::Arrival};
    return Read::Unit;
  }
}

df::PortSpec dataflow_units_spec(const StreamDescription& description) {
  const std::int64_t bound = std::max<std::int64_t>(description.max_unit_bytes, 1);
  return df::PortSpec{.payload = df::TensorSpec{.dtype = df::DType::UInt8,
                                                .shape = df::Shape::of({df::Dim{1, bound}}),
                                                .layout = df::Dense{}},
                      .media = true};
}

DataflowMediaSource::DataflowMediaSource(std::unique_ptr<DataflowUnitReader> reader,
                                         std::uint32_t stream,
                                         std::function<void(const std::string&)> on_failure)
    : reader_(std::move(reader)), stream_{stream}, on_failure_(std::move(on_failure)),
      units_(dataflow_units_spec(reader_->video().description)) {}

DataflowMediaSource::~DataflowMediaSource() {
  DataflowMediaSource::stop();
}

df::OperatorSpec DataflowMediaSource::describe() {
  df::OperatorSpec spec;
  spec.outputs.push_back({.name = "units", .spec = &units_, .stream = stream_, .source = &port_});
  spec.drive = df::Drive::Application;
  return spec;
}

df::Status DataflowMediaSource::start(df::StartContext&) {
  try {
    thread_ = std::thread([this] { read_units(); });
  } catch (const std::system_error&) {
    return df::make_error(df::ErrorCode::ResourceExhausted, df::Phase::Start,
                          "the system refused the thread that reads the video");
  }
  pthread_setname_np(thread_.native_handle(), "neat-media");
  return {};
}

df::Result<df::InFlight> DataflowMediaSource::process(df::Step&) noexcept {
  return df::make_error(df::ErrorCode::Internal, df::Phase::Process, "a media source has no input");
}

// The Session closed the port before this: a thread that waits there is on its way out.
void DataflowMediaSource::stop() noexcept {
  reader_->stop();
  if (thread_.joinable()) {
    thread_.join();
  }
}

void DataflowMediaSource::read_units() {
  using Read = DataflowUnitReader::Read;
  for (std::int64_t frame_id = 0;; ++frame_id) {
    const Read read = reader_->next();
    if (read == Read::Stopped) {
      return;
    }
    if (read == Read::Failed) {
      on_failure_(reader_->failure());
    }
    if (read != Read::Unit) {
      (void)port_.finish();
      return;
    }
    const DataflowUnitReader::Unit& unit = reader_->unit();
    df::Result<df::WriteLoan> slot = port_.alloc(df::Acquire::Block);
    if (df::failure(slot) != nullptr) {
      return; // the Session stops, or failed elsewhere
    }
    df::WriteLoan loan = std::get<df::WriteLoan>(std::move(slot));
    std::memcpy(loan.bytes().data(), unit.bytes.data(), unit.bytes.size());
    *loan.media() = unit.row;
    df::Stamp stamp;
    stamp.stream = stream_;
    stamp.frame_id = frame_id;
    // The file's own time, as GStreamer's pull says it, or the arrival of a camera's picture. A
    // match needs it to rise from picture to picture as they are shown.
    if (unit.row.pts >= 0) {
      stamp.source_time = {unit.row.pts, unit.row.instant == MediaRow::Instant::Arrival
                                             ? df::ClockId::Monotonic
                                             : df::ClockId::SensorLocal};
    }
    const auto extent = df::Extent::of({static_cast<std::int64_t>(unit.bytes.size())});
    if (df::failure(port_.push(std::move(loan), stamp, extent)) != nullptr) {
      return;
    }
  }
}

} // namespace simaai::neat::runtime

#endif
