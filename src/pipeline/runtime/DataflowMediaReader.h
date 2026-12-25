#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The H.264 video of an MP4 or MOV file on the Dataflow backend (nodes::groups::VideoInputGroup):
//
//   DataflowMediaReader (libavformat: one access unit at a time)
//     -> DataflowFileSource, its operator with a thread of its own -> soc::DecodeOp -> as behind a
//        camera (DataflowMediaSource.h)
//
// Every access unit of the file is given once, in the file's order (decode order), as the decoder
// takes a camera's: Annex B, each keyframe with its parameter sets in front, its MediaRow with the
// file's own times as GStreamer's qtdemux gives them. No picture is decoded here, and no edit list
// is applied: the pictures it would cut away are given too.

#include <atomic>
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
struct AVPacket;
struct AVStream;

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

class DataflowMediaReader {
public:
  /// Opens the file at `path`, its video track number `video_track` (from 0), and reads the first
  /// access unit. Throws the build's NeatError for a file that is not there or cannot be read, one
  /// that is no MP4 or MOV file, and a video the decoder does not take: "<where>: node <node>:
  /// ...".
  DataflowMediaReader(const std::string& path, int video_track, std::string node,
                      std::string where);
  DataflowMediaReader(const DataflowMediaReader&) = delete;
  DataflowMediaReader& operator=(const DataflowMediaReader&) = delete;

  /// The video, known once it is open: its parameter sets' facts, and its frame rate as the file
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

private:
  struct Delete {
    void operator()(AVFormatContext* format) const noexcept;
    void operator()(AVBSFContext* filter) const noexcept;
    void operator()(AVPacket* packet) const noexcept;
  };

  [[noreturn]] void refuse(const char* code, const std::string& fact, const char* hint) const;
  Read fail(std::string why);
  void open_file(const std::string& path);
  void select_track(int video_track);
  void open_video();
  int open_filter(std::span<const std::uint8_t> header);
  void state_rate();
  Read read_unit();
  Read finish_unit();

  const std::string node_;
  const std::string where_;
  std::atomic<bool> stopping_{false};
  std::unique_ptr<AVFormatContext, Delete> format_;
  /// From the file's framing (a length in front of each NAL) to Annex B.
  std::unique_ptr<AVBSFContext, Delete> filter_;
  std::unique_ptr<AVPacket, Delete> packet_;
  AVStream* track_ = nullptr;
  std::vector<std::byte> header_sets_; ///< the SPS and PPS of the file's header, Annex B
  std::vector<std::byte> with_sets_;   ///< a keyframe that comes without any, header_sets_ in front
  std::int64_t shift_ = 0;  ///< added to every time: the first decode time is never negative
  std::int64_t units_ = 0;  ///< read
  bool first_kept_ = false; ///< the first unit, read at the open, is still to be given
  Video video_;
  Unit unit_;
  std::string failure_;
};

/// The access units of `description`'s stream as one port hands them on: UInt8, a unit at most
/// max_unit_bytes long, each with its MediaRow.
pipeline_internal::df::PortSpec
dataflow_units_spec(const pipeline_internal::df::media::StreamDescription& description);

/// The operator that reads the file on its thread and waits when the decoder has enough. At the end
/// of the file its stream ends. When the reading fails, `on_failure` gets the text first and then
/// the stream ends: the other sources of the Session go on.
class DataflowFileSource final : public pipeline_internal::df::SourceOp {
public:
  DataflowFileSource(std::unique_ptr<DataflowMediaReader> reader, std::uint32_t stream,
                     std::function<void(const std::string&)> on_failure);
  ~DataflowFileSource() override;

  pipeline_internal::df::OperatorSpec describe() override;
  pipeline_internal::df::Status start(pipeline_internal::df::StartContext& context) override;
  pipeline_internal::df::Result<pipeline_internal::df::InFlight>
  process(pipeline_internal::df::Step& step) noexcept override;
  void stop() noexcept override;

private:
  void read_file();

  std::unique_ptr<DataflowMediaReader> reader_;
  const pipeline_internal::df::StreamId stream_;
  const std::function<void(const std::string&)> on_failure_;
  const pipeline_internal::df::PortSpec units_;
  pipeline_internal::df::SourcePort port_;
  std::thread thread_;
};

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW_MEDIA
