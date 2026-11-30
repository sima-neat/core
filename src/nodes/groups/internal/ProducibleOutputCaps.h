/**
 * @file
 * @brief Output-caps producibility rule shared by the decoded-input builders and their OutputSpec.
 *
 * A builder and the OutputSpec that declares what it emits must refuse the same configurations
 * with the same error: the declared spec is a promise about the built pipeline. Keeping one
 * definition here upholds that invariant by construction instead of by review.
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "nodes/groups/HttpMjpegDecodedInput.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/VideoInputGroup.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace internal {

/// What a group's tail caps request and what its decoder path can produce.
/// Requested values <= 0 are unspecified; decoded values <= 0 are undeclared.
struct TailCapsRequest {
  int width = -1;
  int height = -1;
  int fps = -1;
  int decoded_width = -1;
  int decoded_height = -1;
  int decoded_fps = -1;
  bool scaler = false;         // use_videoscale
  bool rate_converter = false; // use_videorate (VideoInputGroup has none)
};

/// Group-specific wording of the refusal.
struct TailCapsWording {
  std::string_view lead; // "<Group>: ... produce " (ends with a space)
  std::string_view size_remedy;
  std::string_view fps_remedy;
};

inline constexpr std::string_view kDecodedSizeRemedy =
    "declare the decoded size with dec_width/dec_height to match, or set "
    "use_videoscale=true to resize";
inline constexpr std::string_view kDecodedFpsRemedy =
    "set use_videorate=true with video_rate_fps to convert the rate, or "
    "declare source_fps to match";

/// Throws NeatError (misconfig.caps) naming every unproducible requested field and its remedy;
/// returns when every requested field is producible.
inline void require_producible_tail_caps(const TailCapsRequest& request,
                                         const TailCapsWording& wording) {
  auto mismatch = [](int requested, int declared) {
    return requested > 0 && (declared <= 0 || requested != declared);
  };
  std::vector<std::string> fields;
  std::vector<std::string> remedies;
  if (!request.scaler) {
    const bool bad_w = mismatch(request.width, request.decoded_width);
    const bool bad_h = mismatch(request.height, request.decoded_height);
    if (bad_w)
      fields.push_back("output_caps.width=" + std::to_string(request.width));
    if (bad_h)
      fields.push_back("output_caps.height=" + std::to_string(request.height));
    if (bad_w || bad_h)
      remedies.emplace_back(wording.size_remedy);
  }
  if (!request.rate_converter && mismatch(request.fps, request.decoded_fps)) {
    fields.push_back("output_caps.fps=" + std::to_string(request.fps));
    remedies.emplace_back(wording.fps_remedy);
  }
  if (fields.empty())
    return;

  auto join = [](const std::vector<std::string>& parts, const char* sep) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      if (i > 0)
        out += sep;
      out += parts[i];
    }
    return out;
  };
  const std::string note =
      std::string(wording.lead) + join(fields, ", ") + "; " + join(remedies, "; ");
  GraphReport rep;
  rep.error_code = error_codes::kCaps;
  rep.repro_note = note;
  throw NeatError("[" + std::string(error_codes::kCaps) + "] " + note, std::move(rep));
}

} // namespace internal

/// VideoInputGroup builder and VideoInputGroupOutputSpec. The decoder emits the file's own size
/// and frame rate and the group has no rate converter, so a requested size without a scaler or
/// any requested rate can never negotiate.
inline void require_producible_output_caps(const VideoInputGroupOptions& opt) {
  const auto& c = opt.output_caps;
  internal::TailCapsRequest request;
  request.width = c.width;
  request.height = c.height;
  request.fps = c.fps;
  request.scaler = opt.use_videoscale;
  request.rate_converter = false;
  internal::require_producible_tail_caps(
      request,
      {"VideoInputGroup: the decoder emits the video file's own size and frame rate and cannot "
       "produce ",
       "set use_videoscale=true to resize the decoded frames",
       "remove output_caps.fps (leave it -1); this group has no rate converter "
       "and delivers the file's own frame rate"});
}

/// RtspDecodedInput builder and RtspDecodedInputOutputSpec. The decoder emits the size and frame
/// rate it is declared with (`dec`), and only a scaler or rate converter changes them.
inline void require_producible_output_caps(const RtspDecodedInputOptions& opt,
                                           const simaai::neat::SimaDecodeOptions& dec) {
  const auto& c = opt.output_caps;
  internal::TailCapsRequest request;
  request.width = c.width;
  request.height = c.height;
  request.fps = c.fps;
  request.decoded_width = dec.dec_width;
  request.decoded_height = dec.dec_height;
  request.decoded_fps = dec.dec_fps;
  request.scaler = opt.use_videoscale;
  request.rate_converter = opt.use_videorate;
  const std::string size_remedy =
      (opt.codec == RtspCodec::H264)
          ? std::string("declare the decoded size with h264_width/h264_height or "
                        "dec_width/dec_height to match, or set use_videoscale=true to resize")
          : std::string(internal::kDecodedSizeRemedy);
  internal::require_producible_tail_caps(
      request, {"RtspDecodedInput: the decoder is not declared to produce ", size_remedy,
                internal::kDecodedFpsRemedy});
}

/// HttpMjpegDecodedInput builder and HttpMjpegDecodedInputOutputSpec; same contract as RTSP.
inline void require_producible_output_caps(const HttpMjpegDecodedInputOptions& opt,
                                           const simaai::neat::SimaDecodeOptions& dec) {
  const auto& c = opt.output_caps;
  internal::TailCapsRequest request;
  request.width = c.width;
  request.height = c.height;
  request.fps = c.fps;
  request.decoded_width = dec.dec_width;
  request.decoded_height = dec.dec_height;
  request.decoded_fps = dec.dec_fps;
  request.scaler = opt.use_videoscale;
  request.rate_converter = opt.use_videorate;
  internal::require_producible_tail_caps(
      request, {"HttpMjpegDecodedInput: the decoder is not declared to produce ",
                internal::kDecodedSizeRemedy, internal::kDecodedFpsRemedy});
}

} // namespace simaai::neat::nodes::groups
