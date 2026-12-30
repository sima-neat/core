#include "nodes/groups/HttpMjpegDecodedInput.h"

#include "contracts/ConfigurationError.h"
#include "nodes/common/Caps.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/groups/internal/DecodedInputChecks.h"
#include "nodes/io/HttpSource.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/internal/SyncBuild.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const HttpMjpegDecodedInputOptions::OutputCaps& c) {
  return c.enable;
}

int resolve_source_fps(const HttpMjpegDecodedInputOptions& opt) {
  if (opt.source_fps > 0 && opt.dec_fps > 0 && opt.dec_fps != opt.source_fps) {
    contracts::throw_invalid_caps("HttpMjpegDecodedInput: source_fps conflicts with dec_fps");
  }
  return (opt.source_fps > 0) ? opt.source_fps : opt.dec_fps;
}

int resolve_video_rate_fps(const HttpMjpegDecodedInputOptions& opt, int source_fps) {
  if (opt.video_rate_fps > 0 && !opt.use_videorate) {
    contracts::throw_invalid_caps(
        "HttpMjpegDecodedInput: video_rate_fps requires use_videorate=true");
  }
  if (!opt.use_videorate) {
    if (opt.source_fps > 0 && caps_enabled(opt.output_caps) && opt.output_caps.fps > 0 &&
        opt.output_caps.fps != source_fps) {
      contracts::throw_invalid_caps(
          "HttpMjpegDecodedInput: output_caps.fps conflicts with source_fps; use video_rate_fps "
          "for rate conversion");
    }
    return -1;
  }

  const int fps = (opt.video_rate_fps > 0) ? opt.video_rate_fps : source_fps;
  if (fps <= 0) {
    contracts::throw_invalid_caps(
        "HttpMjpegDecodedInput: use_videorate requires video_rate_fps or source_fps");
  }
  if (caps_enabled(opt.output_caps) && opt.output_caps.fps > 0 && opt.output_caps.fps != fps) {
    contracts::throw_invalid_caps(
        "HttpMjpegDecodedInput: output_caps.fps conflicts with video_rate_fps");
  }
  return fps;
}

// The v1 guarantee covers the default source path only. Silently losing attributes inside an
// unverified transform would be worse than refusing to build the graph, so reject the shapes
// whose metadata preservation has not been proven instead of hoping they pass it through.
void reject_unsupported_capture_topology(const HttpMjpegDecodedInputOptions& opt) {
  const char* unsupported = nullptr;
  if (opt.use_videoconvert) {
    unsupported = "use_videoconvert";
  } else if (opt.use_videoscale) {
    unsupported = "use_videoscale";
  } else if (opt.use_videorate) {
    unsupported = "use_videorate";
  } else if (!opt.extra_fragment.empty()) {
    unsupported = "extra_fragment";
  }
  if (unsupported) {
    contracts::throw_invalid_pipeline_shape(
        std::string("HttpMjpegDecodedInput: header_capture does not support ") + unsupported +
        "; per-frame attributes are only guaranteed through the default decode path, "
        "Queue/Branch, and materialized Core boundaries");
  }
}

} // namespace

simaai::neat::Graph HttpMjpegDecodedInput(const HttpMjpegDecodedInputOptions& opt) {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;
  const int source_fps = resolve_source_fps(opt);
  const int video_rate_fps = resolve_video_rate_fps(opt, source_fps);

  // Built once here: its constructor validates the allowlist, and the same node joins the graph.
  simaai::neat::MultipartJpegDemuxOptions demux_opt;
  demux_opt.boundary = opt.multipart_boundary;
  demux_opt.single_stream = opt.multipart_single_stream;
  demux_opt.header_capture = opt.header_capture;
  auto demux = std::make_shared<simaai::neat::MultipartJpegDemux>(std::move(demux_opt));
  const bool capture_enabled = !demux->capture_headers().empty();
  if (capture_enabled) {
    reject_unsupported_capture_topology(opt);
  }
  // HTTP multipart MJPEG carries no frame rate, and the decoder refuses JPEG caps without one.
  // The header-capture element negotiates caps the decoder accepts without a declared rate.
  if (source_fps <= 0 && !capture_enabled) {
    contracts::throw_invalid_caps(
        "HttpMjpegDecodedInput: source_fps is required; an HTTP multipart MJPEG stream carries no "
        "frame rate, so set source_fps (or dec_fps) to the stream's rate");
  }

  const bool force_sync = simaai::neat::pipeline_internal::sync_build_mode();
  if (force_sync && opt.insert_queue && !opt.sync_mode) {
    simaai::neat::pipeline_internal::warn_sync_override("HttpMjpegDecodedInput");
  }
  const bool insert_queue = opt.insert_queue && !(opt.sync_mode || force_sync);

  simaai::neat::HttpSourceOptions source;
  source.location = opt.url;
  source.timeout_seconds = opt.timeout_seconds;
  source.retries = opt.retries;
  source.is_live = opt.is_live;
  source.do_timestamp = opt.do_timestamp;
  source.user_agent = opt.user_agent;
  source.ssl_strict = opt.ssl_strict;
  nodes.push_back(nodes::HttpSource(std::move(source)));

  if (insert_queue)
    nodes.push_back(nodes::Queue());

  nodes.push_back(std::move(demux));

  // The capture element already emits complete, parsed JPEG frames with negotiated caps.
  // Keeping `jpegparse` there would re-frame each buffer, and memory-tagged metadata is not
  // carried across that re-framing, so it would be lost before the decoder sees it.
  if (!capture_enabled) {
    nodes.push_back(nodes::JpegParse());
  }

  if (insert_queue)
    nodes.push_back(nodes::Queue());

  if (source_fps > 0) {
    nodes.push_back(nodes::EncodedCapsFixup({"image/jpeg", source_fps}));
  }

  simaai::neat::SimaDecodeOptions dec;
  dec.type = simaai::neat::SimaDecodeType::MJPEG;
  dec.sima_allocator_type = opt.sima_allocator_type;
  dec.out_format = opt.out_format;
  dec.decoder_name = opt.decoder_name;
  dec.raw_output = opt.decoder_raw_output;
  dec.next_element = opt.decoder_next_element;
  dec.dec_width = opt.dec_width;
  dec.dec_height = opt.dec_height;
  dec.dec_fps = source_fps;
  dec.num_buffers = opt.num_buffers;
  internal::require_decoder_output_format(dec, "HttpMjpegDecodedInput");
  nodes.push_back(nodes::SimaDecode(dec));

  if (opt.use_videoconvert)
    nodes.push_back(nodes::VideoConvert());
  if (opt.use_videorate)
    nodes.push_back(nodes::VideoRate());
  if (opt.use_videoscale)
    nodes.push_back(nodes::VideoScale());

  if (caps_enabled(opt.output_caps) || opt.use_videorate) {
    const auto& c = opt.output_caps;
    const bool tail_caps = caps_enabled(c);
    const auto memory = tail_caps ? c.memory : simaai::neat::CapsMemory::Any;
    const int fps = (video_rate_fps > 0) ? video_rate_fps : c.fps;
    nodes.push_back(nodes::CapsRaw(tail_caps ? c.format : simaai::neat::FormatSpec{},
                                   tail_caps ? c.width : -1, tail_caps ? c.height : -1, fps,
                                   memory));
  }

  if (!opt.extra_fragment.empty()) {
    nodes.push_back(nodes::Custom(opt.extra_fragment));
  }

  simaai::neat::Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }

  if (!caps_enabled(opt.output_caps)) {
    const auto& c = opt.output_caps;
    internal::warn_disabled_output_caps("HttpMjpegDecodedInput", c.width > 0, c.height > 0,
                                        c.fps > 0);
  }
  return graph;
}

} // namespace simaai::neat::nodes::groups
