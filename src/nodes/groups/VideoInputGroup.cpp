#include "nodes/groups/VideoInputGroup.h"

#include "contracts/ConfigurationError.h"
#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/common/internal/IsoBmffVideoTracks.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoScale.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/internal/SyncBuild.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const VideoInputGroupOptions::OutputCaps& c) {
  return c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
}

std::string video_track_count_text(int tracks) {
  if (tracks == 0) {
    return "no video track";
  }
  if (tracks == 1) {
    return "1 video track (index 0)";
  }
  return std::to_string(tracks) + " video tracks (indices 0.." + std::to_string(tracks - 1) + ")";
}

// The demuxer names a file's video tracks video_0, video_1, ... in file order. A pad the file
// does not have is a configuration mistake, so refuse it here with the option named rather than
// letting the pipeline fail at build() as an unclassified stage failure (#1561). Only an index
// the file cannot satisfy is refused; one below the track count is still the demuxer's to
// accept. A missing file stays with the pipeline, which reports it as io.file_not_found; a file
// whose track index this check cannot read (not an MP4/MOV container) stays with the demuxer.
void require_demux_video_pad_index(const VideoInputGroupOptions& opt) {
  const int index = opt.demux_video_pad_index;
  if (index < 0) {
    contracts::throw_invalid_option(
        "VideoInputGroup: demux_video_pad_index=" + std::to_string(index) +
        " is negative; the demuxer numbers a file's video tracks from 0, so use 0 for the first "
        "video track.");
  }
  std::error_code ec;
  if (opt.path.empty() || !std::filesystem::is_regular_file(opt.path, ec) || ec) {
    return;
  }
  const std::optional<int> tracks = nodes::internal::count_iso_bmff_video_tracks(opt.path);
  if (!tracks.has_value() || index < *tracks) {
    return;
  }
  contracts::throw_invalid_option(
      "VideoInputGroup: demux_video_pad_index=" + std::to_string(index) +
      " selects a video track that the file does not have; '" + opt.path + "' has " +
      video_track_count_text(*tracks) + ".");
}

} // namespace

simaai::neat::Graph VideoInputGroup(const VideoInputGroupOptions& opt) {
  require_demux_video_pad_index(opt);

  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;

  nodes.push_back(nodes::FileInput(opt.path));
  nodes.push_back(nodes::VideoTrackSelect(opt.demux_video_pad_index));

  const bool force_sync = simaai::neat::pipeline_internal::sync_build_mode();
  if (force_sync && opt.insert_queue && !opt.sync_mode) {
    simaai::neat::pipeline_internal::warn_sync_override("VideoInputGroup");
  }
  const bool insert_queue = opt.insert_queue && !(opt.sync_mode || force_sync);
  if (insert_queue)
    nodes.push_back(nodes::Queue());

  if (opt.parse_enforce_au) {
    nodes.push_back(nodes::H264ParseAu(opt.parse_config_interval));
  } else {
    nodes.push_back(nodes::H264Parse(opt.parse_config_interval));
  }

  if (insert_queue)
    nodes.push_back(nodes::Queue());

  simaai::neat::SimaDecodeOptions dec;
  dec.type = simaai::neat::SimaDecodeType::H264;
  dec.sima_allocator_type = opt.sima_allocator_type;
  dec.out_format = opt.out_format;
  // Native output preserves the decoder DMA-BUF. A non-native format is an
  // explicit conversion request and retains SimaDecode's adapter behavior. An
  // explicit SystemMemory tail also needs the adapter to materialize the copy;
  // a caps filter alone cannot change the buffer's memory type.
  const bool system_memory_output =
      caps_enabled(opt.output_caps) &&
      opt.output_caps.memory == simaai::neat::CapsMemory::SystemMemory;
  dec.raw_output =
      !system_memory_output && (opt.out_format.empty() || opt.out_format.tag == FormatTag::NV12 ||
                                opt.out_format.tag == FormatTag::I420);
  nodes.push_back(nodes::SimaDecode(dec));

  if (opt.use_videoconvert)
    nodes.push_back(nodes::VideoConvert());
  if (opt.use_videoscale)
    nodes.push_back(nodes::VideoScale());

  if (caps_enabled(opt.output_caps)) {
    const auto& c = opt.output_caps;
    nodes.push_back(nodes::CapsRaw(c.format, c.width, c.height, c.fps, c.memory));
  }

  if (!opt.extra_fragment.empty()) {
    nodes.push_back(nodes::Custom(opt.extra_fragment));
  }

  simaai::neat::Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

} // namespace simaai::neat::nodes::groups
