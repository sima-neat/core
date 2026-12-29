/**
 * @file
 * @brief Video track count of an ISO BMFF (MP4, M4V) or QuickTime (MOV) file.
 *
 * `qtdemux` exposes at most one `video_<n>` pad per `trak` box whose `hdlr` handler type is
 * `vide`, numbered from 0 in file order. `VideoInputGroup` reads that count before the pipeline
 * is built so a `demux_video_pad_index` the file cannot satisfy is refused as a configuration
 * error instead of surfacing as an unclassified stage failure at `build()`.
 */
#pragma once

#include <cstdint>
#include <istream>
#include <optional>
#include <string>

namespace simaai::neat::nodes::internal {

/// Number of `vide` tracks under the file's `moov` box, or `std::nullopt` when the count cannot
/// be established: the file cannot be read, it has no `moov` box, a read fails or a box length
/// is invalid before the end of `moov`, that box holds a QuickTime compressed movie header
/// (`cmov`) whose tracks only `qtdemux` can expand, or a track has a handler other than `vide`
/// and `soun`, which `qtdemux` may still expose as video.
///
/// The count is an upper bound of the `video_<n>` pads `qtdemux` exposes: the demuxer may skip
/// a track (a short preview track, for one) but never adds one. An index at or past the count
/// therefore cannot exist, while an index below it is still the demuxer's to accept.
std::optional<int> count_iso_bmff_video_tracks(const std::string& path);

/// Same, over an open binary stream of `size` bytes. The function seeks; the position on return
/// is unspecified.
std::optional<int> count_iso_bmff_video_tracks(std::istream& in, std::uint64_t size);

} // namespace simaai::neat::nodes::internal
