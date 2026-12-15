#include "nodes/common/internal/IsoBmffVideoTracks.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <system_error>

namespace simaai::neat::nodes::internal {
namespace {

constexpr std::uint64_t kBoxHeaderSize = 8;       // size(4) type(4)
constexpr std::uint64_t kLargeBoxHeaderSize = 16; // size(4)=1 type(4) largesize(8)

std::uint32_t read_be32(const unsigned char* p) {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

std::uint64_t read_be64(const unsigned char* p) {
  return (static_cast<std::uint64_t>(read_be32(p)) << 32) | read_be32(p + 4);
}

bool read_at(std::istream& in, std::uint64_t offset, unsigned char* dst, std::size_t n) {
  in.clear();
  in.seekg(static_cast<std::streamoff>(offset));
  if (!in) {
    return false;
  }
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
  return static_cast<std::size_t>(in.gcount()) == n;
}

struct Box {
  std::string type;
  std::uint64_t payload_begin = 0;
  std::uint64_t end = 0;
};

// Reads the box header at `offset`. False when the header does not fit before `limit` or the
// box declares a size that is shorter than its header or runs past `limit`.
bool read_box(std::istream& in, std::uint64_t offset, std::uint64_t limit, Box& box) {
  if (limit - offset < kBoxHeaderSize) {
    return false;
  }
  unsigned char header[kLargeBoxHeaderSize];
  if (!read_at(in, offset, header, kBoxHeaderSize)) {
    return false;
  }
  std::uint64_t size = read_be32(header);
  std::uint64_t header_size = kBoxHeaderSize;
  if (size == 1) {
    if (limit - offset < kLargeBoxHeaderSize ||
        !read_at(in, offset + kBoxHeaderSize, header + kBoxHeaderSize,
                 kLargeBoxHeaderSize - kBoxHeaderSize)) {
      return false;
    }
    size = read_be64(header + kBoxHeaderSize);
    header_size = kLargeBoxHeaderSize;
  } else if (size == 0) {
    size = limit - offset; // The box runs to the end of its parent.
  }
  if (size < header_size || size > limit - offset) {
    return false;
  }
  box.type.assign(reinterpret_cast<const char*>(header + 4), 4);
  box.payload_begin = offset + header_size;
  box.end = offset + size;
  return true;
}

// Visits the boxes laid out in [begin, end) in order. The visitor returns false to stop early.
// Returns false when a header that could not be read or is malformed ended the walk before
// `end`, so the boxes after it were never seen.
template <typename Visit>
bool for_each_box(std::istream& in, std::uint64_t begin, std::uint64_t end, Visit&& visit) {
  std::uint64_t offset = begin;
  Box box;
  while (offset < end) {
    if (!read_box(in, offset, end, box)) {
      return false;
    }
    if (!visit(box)) {
      return true;
    }
    offset = box.end;
  }
  return true;
}

// `hdlr` is a FullBox: version(1) flags(3), then pre_defined (ISO) or component_type (QuickTime)
// (4) and the handler type (4). Both layouts keep the handler type at the same offset.
std::string handler_type(std::istream& in, const Box& hdlr) {
  unsigned char fields[12];
  if (hdlr.end - hdlr.payload_begin < sizeof fields ||
      !read_at(in, hdlr.payload_begin, fields, sizeof fields)) {
    return {};
  }
  return std::string(reinterpret_cast<const char*>(fields + 8), 4);
}

// The trak's `mdia/hdlr` handler type, or empty when it has none.
std::string trak_handler(std::istream& in, const Box& trak) {
  std::string handler;
  for_each_box(in, trak.payload_begin, trak.end, [&](const Box& child) {
    if (child.type != "mdia") {
      return true;
    }
    for_each_box(in, child.payload_begin, child.end, [&](const Box& grandchild) {
      if (grandchild.type != "hdlr") {
        return true;
      }
      handler = handler_type(in, grandchild);
      return false;
    });
    return false;
  });
  return handler;
}

} // namespace

std::optional<int> count_iso_bmff_video_tracks(std::istream& in, std::uint64_t size) {
  std::optional<int> count;
  for_each_box(in, 0, size, [&](const Box& box) {
    if (box.type != "moov") {
      return true; // ftyp, mdat, free, ...: only the header is read, then skipped.
    }
    int video_tracks = 0;
    bool unknown = false;
    // A walk cut short may have missed tracks, so its partial count is not an upper bound.
    const bool complete = for_each_box(in, box.payload_begin, box.end, [&](const Box& child) {
      if (child.type == "cmov") {
        // QuickTime stores the whole movie header zlib-compressed here, so the traks are not
        // readable in place. qtdemux decompresses it and plays the file, so leave the count
        // unknown rather than reporting zero tracks.
        unknown = true;
        return false;
      }
      if (child.type == "trak") {
        // qtdemux exposes `vide` tracks as video pads, and may also expose a track with another
        // handler (`auxv`, for one) when its sample description yields video caps. Only `vide`
        // and `soun` are certain, so any other handler leaves the count unknown.
        const std::string handler = trak_handler(in, child);
        if (handler == "vide") {
          ++video_tracks;
        } else if (handler != "soun") {
          unknown = true;
          return false;
        }
      }
      return true;
    });
    if (complete && !unknown) {
      count = video_tracks;
    }
    return false;
  });
  return count;
}

std::optional<int> count_iso_bmff_video_tracks(const std::string& path) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) {
    return std::nullopt;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return std::nullopt;
  }
  return count_iso_bmff_video_tracks(in, static_cast<std::uint64_t>(size));
}

} // namespace simaai::neat::nodes::internal
