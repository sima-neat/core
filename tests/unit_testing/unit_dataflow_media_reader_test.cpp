// The reader of an MP4 or MOV file alone (DataflowMediaReader.h): no decoder, no Session, no
// device.
//
//   films      every access unit once, in decode order, with the file's times and rate, each
//              keyframe with its parameter sets; also from a fragmented file, one with audio and
//              two videos, one that keeps its parameter sets in the stream, and one whose size
//              changes
//   ends       a cut file ends after its last whole picture; a unit larger than the decoder takes
//              fails
//   refusals   what is no H.264 video in an MP4 or MOV file, each with its text
//   damage     a film cut at any place, or with bytes overwritten, ends or is refused
//   stop       ends the reading
//
// The films are tests/assets/video (make_films.py).

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/runtime/DataflowMediaReader.h"
#include "asset_utils.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace simaai::neat;
using pipeline_internal::df::MediaRow;
using runtime::DataflowMediaReader;
using Read = DataflowMediaReader::Read;

std::string film(const std::string& name) {
  return sima_test::test_shared_asset_path(fs::path("tests/assets/video") / name).string();
}

DataflowMediaReader open(const std::string& path, int track = 0) {
  return DataflowMediaReader(path, track, "FileInput 'film'", "Graph::build");
}

// The time of picture `n` of a film of 30000/1001 pictures a second, the nanoseconds cut off.
std::int64_t time_of(std::int64_t n) {
  return n * 1001 * 1'000'000'000 / 30000;
}

// Reads the film `name` to its end. Every film shows its pictures two frame times after the first
// decode time: B-frames.
void a_film(const std::string& name, std::size_t count, int track = 0) {
  DataflowMediaReader reader = open(film(name), track);
  require(reader.video().fps_num == 30000U && reader.video().fps_den == 1001U,
          name + ": the file's rate");
  std::vector<std::int64_t> shown;
  Read read = reader.next();
  for (; read == Read::Unit; read = reader.next()) {
    const auto& [bytes, row] = reader.unit();
    const std::string which = name + ", unit " + std::to_string(shown.size());
    require(bytes.size() > 4U && bytes[0] == std::byte{0} && bytes[1] == std::byte{0},
            which + ": Annex B");
    require(row.dts == time_of(static_cast<std::int64_t>(shown.size())),
            which + ": its decode time " + std::to_string(row.dts));
    require(row.duration == time_of(1), which + ": its duration " + std::to_string(row.duration));
    const bool key = shown.size() % 24U == 0U;
    require(row.flags == (key ? MediaRow::kKeyframe | MediaRow::kParameterSets : 0U),
            which + ": its flags " + std::to_string(row.flags));
    shown.push_back(row.pts);
  }
  require(read == Read::End && reader.next() == Read::End, name + ": ends, and stays at its end");
  require(shown.size() == count, name + ": " + std::to_string(shown.size()) + " units");
  std::ranges::sort(shown);
  // A cut file has the last pictures' references but not all pictures between them.
  for (std::size_t n = 0; n < (name == "cut.mp4" ? count - 4U : count); ++n) {
    require(shown[n] == time_of(static_cast<std::int64_t>(n) + 2),
            name + ": the time of picture " + std::to_string(n) + ": " + std::to_string(shown[n]));
  }
  std::cout << "[OK] " << name << " track " << track << "\n";
}

void the_facts() {
  const DataflowMediaReader numbers = open(film("numbers.mp4"));
  const auto& d = numbers.video().description;
  require(d.coded_width == 640U && d.coded_height == 368U && d.width == 640U && d.height == 360U,
          "a 640x360 film: coded 640x368");
  DataflowMediaReader changes = open(film("size_change.mp4"));
  for (int n = 0; n < 48; ++n) {
    require(changes.next() == Read::Unit, "size_change.mp4 reads on");
    if (n % 24 == 0) {
      const MediaRow& row = changes.unit().row;
      require(row.coded_width == (n == 0 ? 640 : 320) && row.coded_height == (n == 0 ? 368 : 240),
              "each keyframe states its own size: " + std::to_string(row.coded_width));
    }
  }
}

// The decoder's input holds one unit of a bound that follows from the frame size.
void a_large_unit() {
  DataflowMediaReader reader = open(film("large_unit.mp4"));
  for (int n = 0; n < 8; ++n) {
    require(reader.next() == Read::Unit, "the units in front of the large one");
  }
  require(reader.next() == Read::Failed && reader.next() == Read::Failed, "the large one fails");
  require_contains(reader.failure(), "access unit 8 has ", "which unit it is");
  require_contains(reader.failure(), "bytes, and the decoder takes 12288 for this frame size",
                   "why it fails");
}

void refused(const std::string& path, const char* code, const std::string& fact, int track = 0) {
  require_neat_error([&] { (void)open(path, track); }, code,
                     "Graph::build: node FileInput 'film': " + fact);
  std::cout << "[OK] refused: " << fact << "\n";
}

void write(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

std::string bytes_of(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

void refusals(const std::string& scratch) {
  namespace codes = error_codes;
  refused("/nonexistent/film.mp4", codes::kFileNotFound, "there is no such file");
  refused("/dev/null", codes::kIoOpen, "it is not a file");
  refused(fs::temp_directory_path().string(), codes::kIoOpen, "it is not a file");
  write(scratch, "");
  refused(scratch, codes::kIoOpen, "it is no MP4 or MOV file, or its index is cut off");
  write(scratch, std::string(100'000, 'x'));
  refused(scratch, codes::kIoOpen, "it is no MP4 or MOV file, or its index is cut off");
  refused(film("h265.mp4"), codes::kMediaFormat,
          "the file's video is hevc, and VideoInputGroup decodes H.264");
  refused(film("ten_bit.mp4"), codes::kMediaFormat,
          "its H.264 video has 10 bits a sample and chroma format 1, and the decoder takes 8-bit "
          "4:2:0 (chroma format 1)");
  for (const int track : {2, -1}) {
    refused(film("audio_two_videos.mp4"), codes::kOptionOutOfRange,
            "the file has 2 video track(s), and track " + std::to_string(track) +
                " is asked, counted from 0",
            track);
  }
}

// Whatever the bytes are, the file is refused or read to an end.
void damage(const std::string& scratch) {
  const std::string files[] = {bytes_of(film("numbers.mp4")), bytes_of(film("fragmented.mp4")),
                               bytes_of(film("cut.mp4")), bytes_of(film("size_change.mp4"))};
  int opened = 0;
  int refusals = 0;
  const auto reads = [&](const std::string& bytes) {
    write(scratch, bytes);
    try {
      DataflowMediaReader reader = open(scratch);
      ++opened;
      std::size_t units = 0;
      while (reader.next() == Read::Unit) {
        ++units;
        require(reader.unit().bytes.size() <= reader.video().description.max_unit_bytes,
                "a unit that the decoder's input holds");
        require(units <= 100'000U, "a damaged file ends");
      }
    } catch (const NeatError& e) {
      ++refusals;
      require(!e.report().error_code.empty(), std::string("a code: ") + e.what());
    }
  };
  std::uint32_t random = 1;
  const auto next_random = [&random] { return random = random * 1664525U + 1013904223U; };
  for (const std::string& whole : files) {
    for (std::size_t size = 0; size < whole.size(); size += 97U) {
      reads(whole.substr(0, size));
    }
    for (int round = 0; round < 150; ++round) {
      std::string bytes = whole;
      for (int n = 0; n < 1 + round % 8; ++n) {
        bytes[(next_random() >> 8U) % bytes.size()] = static_cast<char>(next_random() >> 24U);
      }
      reads(bytes);
    }
  }
  require(opened > 0 && refusals > 0, "some damaged files open, some do not");
  std::cout << "[OK] damage: " << opened << " files read to an end, " << refusals << " refused\n";
}

void stop() {
  DataflowMediaReader reader = open(film("numbers.mp4"));
  require(reader.next() == Read::Unit, "the first unit");
  reader.stop();
  require(reader.next() == Read::Stopped && reader.next() == Read::Stopped, "stopped");
}

} // namespace

int main() {
  return sima_test::run_test("unit_dataflow_media_reader_test", [] {
    for (const char* name : {"numbers.mp4", "fragmented.mp4"}) {
      a_film(name, 60);
    }
    a_film("audio_two_videos.mp4", 60, 0);
    a_film("audio_two_videos.mp4", 60, 1);
    a_film("cut.mp4", 38);
    a_film("sets_in_band.mp4", 24);
    a_film("size_change.mp4", 48);
    the_facts();
    a_large_unit();
    const std::string scratch =
        (sima_test::test_tmp_root() / ("reader_" + std::to_string(::getpid()) + ".mp4")).string();
    fs::create_directories(sima_test::test_tmp_root());
    refusals(scratch);
    damage(scratch);
    fs::remove(scratch);
    stop();
  });
}
