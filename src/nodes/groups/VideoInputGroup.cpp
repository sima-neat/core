#include "nodes/groups/VideoInputGroup.h"

#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoScale.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/SyncBuild.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const VideoInputGroupOptions::OutputCaps& c) {
  return c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
}

// The decoder emits the file's own size and frame rate, and the group has no
// rate converter, so a requested size without a scaler or any requested rate
// can never negotiate; refuse it here instead of stalling at run time.
void require_producible_output_caps(const VideoInputGroupOptions& opt) {
  const auto& c = opt.output_caps;
  std::vector<std::string> fields;
  std::vector<std::string> remedies;
  if (!opt.use_videoscale && (c.width > 0 || c.height > 0)) {
    if (c.width > 0)
      fields.push_back("output_caps.width=" + std::to_string(c.width));
    if (c.height > 0)
      fields.push_back("output_caps.height=" + std::to_string(c.height));
    remedies.push_back("set use_videoscale=true to resize the decoded frames");
  }
  if (c.fps > 0) {
    fields.push_back("output_caps.fps=" + std::to_string(c.fps));
    remedies.push_back("remove output_caps.fps (leave it -1); this group has no rate converter "
                       "and delivers the file's own frame rate");
  }
  if (fields.empty())
    return;

  auto join = [](const std::vector<std::string>& parts, const char* sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i > 0)
        out += sep;
      out += parts[i];
    }
    return out;
  };
  const std::string note =
      "VideoInputGroup: the decoder emits the video file's own size and frame rate and cannot "
      "produce " +
      join(fields, ", ") + "; " + join(remedies, "; ");
  GraphReport rep;
  rep.error_code = error_codes::kCaps;
  rep.repro_note = note;
  throw NeatError("[" + std::string(error_codes::kCaps) + "] " + note, std::move(rep));
}

} // namespace

simaai::neat::Graph VideoInputGroup(const VideoInputGroupOptions& opt) {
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
    require_producible_output_caps(opt);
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
