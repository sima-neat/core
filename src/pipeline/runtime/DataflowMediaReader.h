#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The H.264 video of an MP4 or MOV file (nodes::groups::VideoInputGroup) and the Motion JPEG of an
// HTTP camera (nodes::groups::HttpMjpegDecodedInput) on the Dataflow backend:
//
//   DataflowMediaReader (a file)        | libavformat: one access unit at a time
//   DataflowHttpReader (an HTTP camera) |
//     -> DataflowMediaSource, its operator with a thread of its own -> soc::DecodeOp -> as behind
//        a camera (DataflowMediaSource.h)
//
// Every access unit of the file is given once, in the file's order (decode order), as the decoder
// takes a camera's: Annex B, each keyframe with its parameter sets in front, its MediaRow with the
// file's own times as GStreamer's qtdemux gives them. No picture is decoded here, and no edit list
// is applied: the pictures it would cut away are given too.
//
// Of an HTTP camera's answer (multipart/x-mixed-replace) every whole JPEG is given, with the time
// its first byte arrived. libavformat gives the bytes alone (http, https, redirects, login): a JPEG
// says itself where it begins and ends, so no part's header is believed. The source takes them all
// and hands on the newest (the link to the decoder drops), so a slow decoder never holds the
// camera's connection back.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA)

#include "pipeline/internal/DataflowRuntime.h"

struct AVBSFContext; // libavcodec's and libavformat's: their headers stay in the .cpp
struct AVFormatContext;
struct AVIOContext;
struct AVPacket;
struct AVStream;

namespace simaai::neat {
struct HttpSourceOptions;
}

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

/// A stream's access units, one at a time: what DataflowMediaSource reads. A reader is open, and
/// its first unit read, once it is made.
class DataflowUnitReader {
public:
  virtual ~DataflowUnitReader() = default;
  DataflowUnitReader(const DataflowUnitReader&) = delete;
  DataflowUnitReader& operator=(const DataflowUnitReader&) = delete;

  /// The video: its parameter sets' facts (a JPEG's header's), and its frame rate as the file
  /// states it, reduced (30000/1001; 0 / 1: nothing states one).
  struct Video {
    pipeline_internal::df::media::StreamDescription description;
    std::uint32_t fps_num = 0;
    std::uint32_t fps_den = 1;
  };
  const Video& video() const noexcept {
    return video_;
  }

  struct Unit {
    std::span<const std::byte> bytes;
    pipeline_internal::df::MediaRow row;
  };
  enum class Read {
    Unit,    ///< unit() is the next access unit, until the next call
    End,     ///< every whole access unit was given
    Stopped, ///< stop() was called
    Failed,  ///< failure() says why; the reader gives nothing more
  };
  Read next();
  const Unit& unit() const noexcept {
    return unit_;
  }
  const std::string& failure() const noexcept {
    return failure_;
  }

  /// Ends a next() in progress and every later one. From any thread.
  void stop() noexcept {
    stopping_ = true;
  }

protected:
  DataflowUnitReader(std::string node, std::string where);
  /// Throws the build's NeatError: "<where>: node <node>: <fact>.".
  [[noreturn]] void refuse(const char* code, const std::string& fact, const char* hint) const;
  Read fail(std::string why);
  virtual Read read() = 0; ///< the next unit in unit_

  const std::string node_;
  const std::string where_;
  std::atomic<bool> stopping_{false};
  bool first_kept_ = false; ///< the first unit, read at the open, is still to be given
  Video video_;
  Unit unit_;
  std::string failure_;
};

class DataflowMediaReader final : public DataflowUnitReader {
public:
  /// Opens the file at `path`, its video track number `video_track` (from 0), and reads the first
  /// access unit. Throws for a file that is not there or cannot be read, one that is no MP4 or MOV
  /// file, and a video the decoder does not take.
  DataflowMediaReader(const std::string& path, int video_track, std::string node,
                      std::string where);

private:
  struct Delete {
    void operator()(AVFormatContext* format) const noexcept;
    void operator()(AVBSFContext* filter) const noexcept;
    void operator()(AVPacket* packet) const noexcept;
  };

  void open_file(const std::string& path);
  void select_track(int video_track);
  void open_video();
  int open_filter(std::span<const std::uint8_t> header);
  void state_rate();
  Read read() override;
  Read read_unit();
  Read finish_unit();

  std::unique_ptr<AVFormatContext, Delete> format_;
  /// From the file's framing (a length in front of each NAL) to Annex B.
  std::unique_ptr<AVBSFContext, Delete> filter_;
  std::unique_ptr<AVPacket, Delete> packet_;
  AVStream* track_ = nullptr;
  std::vector<std::byte> header_sets_; ///< the SPS and PPS of the file's header, Annex B
  std::vector<std::byte> with_sets_;   ///< a keyframe that comes without any, header_sets_ in front
  std::int64_t shift_ = 0; ///< added to every time: the first decode time is never negative
  std::int64_t units_ = 0; ///< read
};

class DataflowHttpReader final : public DataflowUnitReader {
public:
  /// Connects to the camera and waits for its first JPEG: HttpSourceOptions::timeout_seconds for
  /// each attempt (0: without a limit), and `retries` more attempts, one second apart, while it
  /// does not answer. Throws for a camera that never answers, an answer that is no Motion JPEG
  /// stream, and a JPEG the decoder does not take. A name lookup in progress ends by the resolver's
  /// own timeout; nothing is looked up or connected after the build.
  DataflowHttpReader(const HttpSourceOptions& options, std::string node, std::string where);

private:
  struct Close {
    void operator()(AVIOContext* stream) const noexcept;
  };

  bool open(const HttpSourceOptions& options);
  bool late() const noexcept;
  std::string silent() const;
  static int interrupted(void* self) noexcept;
  Read read() override;
  Read receive();
  bool find_picture();

  const std::chrono::seconds timeout_; ///< of an attempt to open, then of each read; 0: none
  std::chrono::steady_clock::time_point deadline_{};
  std::unique_ptr<AVIOContext, Close> stream_;
  /// The bytes received and not given yet: from picture_ (a JPEG's first byte, when begun_) to
  /// end_, looked at up to at_. Never more than one picture of the largest size and one read.
  std::vector<std::byte> data_;
  bool opened_ = false; ///< its first picture was read
  std::size_t picture_ = 0;
  std::size_t at_ = 0;
  std::size_t end_ = 0;
  bool begun_ = false;        ///< inside a JPEG
  bool scan_ = false;         ///< behind its headers
  std::int64_t received_ = 0; ///< when the last read returned (steady clock, ns)
  std::int64_t arrival_ = 0;  ///< the picture's first byte's
};

/// The access units of `description`'s stream as one port hands them on: UInt8, a unit at most
/// max_unit_bytes long, each with its MediaRow.
pipeline_internal::df::PortSpec
dataflow_units_spec(const pipeline_internal::df::media::StreamDescription& description);

/// The operator that reads the units on its thread; its link says whether it waits when the decoder
/// has enough (a file) or drops (a camera). At the end of the units its stream ends. When the
/// reading fails, `on_failure` gets the text first and then the stream ends: the other sources of
/// the Session go on.
class DataflowMediaSource final : public pipeline_internal::df::SourceOp {
public:
  DataflowMediaSource(std::unique_ptr<DataflowUnitReader> reader, std::uint32_t stream,
                      std::function<void(const std::string&)> on_failure);
  ~DataflowMediaSource() override;

  pipeline_internal::df::OperatorSpec describe() override;
  pipeline_internal::df::Status start(pipeline_internal::df::StartContext& context) override;
  pipeline_internal::df::Result<pipeline_internal::df::InFlight>
  process(pipeline_internal::df::Step& step) noexcept override;
  void stop() noexcept override;

private:
  void read_units();

  std::unique_ptr<DataflowUnitReader> reader_;
  const pipeline_internal::df::StreamId stream_;
  const std::function<void(const std::string&)> on_failure_;
  const pipeline_internal::df::PortSpec units_;
  pipeline_internal::df::SourcePort port_;
  std::thread thread_;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW_MEDIA
