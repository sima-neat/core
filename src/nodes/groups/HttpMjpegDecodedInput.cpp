#include "nodes/groups/HttpMjpegDecodedInput.h"

#include "nodes/common/Caps.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/io/HttpSource.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/SyncBuild.h"

#include <memory>
#include <stdexcept>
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
    throw std::invalid_argument("HttpMjpegDecodedInput: source_fps conflicts with dec_fps");
  }
  return (opt.source_fps > 0) ? opt.source_fps : opt.dec_fps;
}

int resolve_video_rate_fps(const HttpMjpegDecodedInputOptions& opt, int source_fps) {
  if (opt.video_rate_fps > 0 && !opt.use_videorate) {
    throw std::invalid_argument(
        "HttpMjpegDecodedInput: video_rate_fps requires use_videorate=true");
  }
  if (!opt.use_videorate) {
    if (opt.source_fps > 0 && caps_enabled(opt.output_caps) && opt.output_caps.fps > 0 &&
        opt.output_caps.fps != source_fps) {
      throw std::invalid_argument(
          "HttpMjpegDecodedInput: output_caps.fps conflicts with source_fps; use video_rate_fps "
          "for rate conversion");
    }
    return -1;
  }

  const int fps = (opt.video_rate_fps > 0) ? opt.video_rate_fps : source_fps;
  if (fps <= 0) {
    throw std::invalid_argument(
        "HttpMjpegDecodedInput: use_videorate requires video_rate_fps or source_fps");
  }
  if (caps_enabled(opt.output_caps) && opt.output_caps.fps > 0 && opt.output_caps.fps != fps) {
    throw std::invalid_argument(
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
    throw std::invalid_argument(
        std::string("HttpMjpegDecodedInput: header_capture does not support ") + unsupported +
        "; per-frame attributes are only guaranteed through the default decode path, "
        "Queue/Branch, and materialized Core boundaries");
  }
}

// The tail caps constrain what the decoder emits when no scaler or rate converter sits in front
// of them. A size or rate the decoder is not declared to produce can never negotiate and would
// stall at run time, so refuse it at construction.
void require_producible_output_caps(const HttpMjpegDecodedInputOptions& opt,
                                    const simaai::neat::SimaDecodeOptions& dec) {
  const auto& c = opt.output_caps;
  auto mismatch = [](int requested, int declared) {
    return requested > 0 && (declared <= 0 || requested != declared);
  };
  std::vector<std::string> fields;
  std::vector<std::string> remedies;
  if (!opt.use_videoscale) {
    const bool bad_w = mismatch(c.width, dec.dec_width);
    const bool bad_h = mismatch(c.height, dec.dec_height);
    if (bad_w)
      fields.push_back("output_caps.width=" + std::to_string(c.width));
    if (bad_h)
      fields.push_back("output_caps.height=" + std::to_string(c.height));
    if (bad_w || bad_h) {
      remedies.push_back("declare the decoded size with dec_width/dec_height to match, or set "
                         "use_videoscale=true to resize");
    }
  }
  if (!opt.use_videorate && mismatch(c.fps, dec.dec_fps)) {
    fields.push_back("output_caps.fps=" + std::to_string(c.fps));
    remedies.push_back("set use_videorate=true with video_rate_fps to convert the rate, or "
                       "declare source_fps to match");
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
  const std::string note = "HttpMjpegDecodedInput: the decoder is not declared to produce " +
                           join(fields, ", ") + "; " + join(remedies, "; ");
  GraphReport rep;
  rep.error_code = error_codes::kCaps;
  rep.repro_note = note;
  throw NeatError("[" + std::string(error_codes::kCaps) + "] " + note, std::move(rep));
}

} // namespace

simaai::neat::Graph HttpMjpegDecodedInput(const HttpMjpegDecodedInputOptions& opt) {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;
  const int source_fps = resolve_source_fps(opt);
  const int video_rate_fps = resolve_video_rate_fps(opt, source_fps);

  // Validates and normalizes the allowlist; throws on a malformed configuration.
  const bool capture_enabled =
      !simaai::neat::normalize_multipart_header_capture(opt.header_capture).empty();
  if (capture_enabled) {
    reject_unsupported_capture_topology(opt);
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

  simaai::neat::MultipartJpegDemuxOptions demux;
  demux.boundary = opt.multipart_boundary;
  demux.single_stream = opt.multipart_single_stream;
  demux.header_capture = opt.header_capture;
  nodes.push_back(nodes::MultipartJpegDemux(std::move(demux)));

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
  nodes.push_back(nodes::SimaDecode(dec));

  if (opt.use_videoconvert)
    nodes.push_back(nodes::VideoConvert());
  if (opt.use_videorate)
    nodes.push_back(nodes::VideoRate());
  if (opt.use_videoscale)
    nodes.push_back(nodes::VideoScale());

  if (caps_enabled(opt.output_caps))
    require_producible_output_caps(opt, dec);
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
  return graph;
}

} // namespace simaai::neat::nodes::groups
