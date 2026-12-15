/**
 * @file
 * @ingroup nodes_groups
 * @brief `ImageInputGroup` — still-image source Graph that emits a video-shaped stream.
 *
 * Bundles a file source, an image decoder (JPEG, PNG, or auto-detected), and an
 * `imagefreeze`-style stage that promotes the single still frame into a continuous
 * video stream at a chosen frame rate. Typical placement: very first Graph in a
 * Graph that wants to test or demo a vision pipeline against a single image instead
 * of a live source.
 *
 * @see VideoInputGroup
 * @see RtspDecodedInput
 */
#pragma once

#include "pipeline/Graph.h"
#include "contracts/ContractTypes.h"
#include "pipeline/FormatSpec.h"

#include <string>

namespace simaai::neat::nodes::groups {

/**
 * @brief Configuration for `ImageInputGroup`.
 *
 * Drives the image source path, the chosen decoder backend, and the optional output
 * caps that the Graph fragment advertises downstream.
 *
 * @ingroup nodes_groups
 */
struct ImageInputGroupOptions {
  std::string path; ///< Filesystem path to the still image to read.
  /// Number of buffers `imagefreeze` should produce (-1 = unlimited).
  /// Positive finite counts are honored exactly; use a dedicated decoder stress test for bursts.
  int imagefreeze_num_buffers = -1;
  /// Output frame rate when `use_videorate` or `sima_decoder` is set and `output_caps.fps` is not.
  /// Otherwise, `imagefreeze` negotiates the frame rate with downstream elements. The
  /// unconstrained default is 25 fps.
  int fps = 30;
  /// Not used by this group; it does not pace output. To consume frames at the stream rate, use
  /// `OutputOptions::Clocked()` on the output.
  bool sync_mode = false;

  bool use_videorate = false;   ///< Insert `videorate` to enforce `fps` exactly.
  bool use_videoconvert = true; ///< Insert `videoconvert` for format adaptation.
  bool use_videoscale = false;  ///< Insert `videoscale` for resolution adaptation.

  /// Optional explicit output caps applied at the group's tail.
  struct OutputCaps {
    /// Apply output caps even if no positive size or frame rate is set or inferred.
    bool enable = true;
    FormatSpec format = FormatTag::NV12; ///< Pixel format the group should advertise.
    int width = -1;                      ///< Output width (nonpositive = unspecified).
    int height = -1;                     ///< Output height (nonpositive = unspecified).
    int fps = -1;                        ///< Output frame rate (-1 = leave unspecified).
    simaai::neat::CapsMemory memory =
        simaai::neat::CapsMemory::SystemMemory; ///< Buffer memory domain.
  } output_caps;                                ///< Output caps applied at the group's tail.

  /// Decoder selection strategy.
  enum class Decoder {
    Auto = 0,  ///< `decodebin` — auto-detect JPEG/PNG.
    ForceJpeg, ///< Force `jpegdec`.
    ForcePng,  ///< Force `pngparse ! pngdec`; a non-PNG file fails with `codec.decode_failed`.
    Custom,    ///< Use `custom_decoder_fragment` verbatim.
  };

  Decoder decoder = Decoder::Auto;     ///< Selected decoder backend.
  std::string custom_decoder_fragment; ///< Raw GStreamer fragment used when `decoder == Custom`.

  /// Optional SiMa hardware decoder configuration (replaces the software decoder when enabled).
  struct SimaDecoder {
    bool enable = false;                  ///< Enable the SiMa hardware decoder path.
    int sima_allocator_type = 2;          ///< SiMa allocator type for decoder output buffers.
    std::string decoder_name = "decoder"; ///< Element instance name for the decoder.
    bool raw_output = false;              ///< Request raw (non-encoded) output from the decoder.
    /// Optional output consumer ("DSP" or "CPU") for `neatdecoder`.
    std::string next_element;
    bool use_sw_encoder = false; ///< Insert software H264 encoder before the SiMa decoder.
    int sw_bitrate_kbps = 4000;  ///< Bitrate for the optional software H264 encoder.
  } sima_decoder; ///< SiMa hardware decoder configuration; overrides the software path when
                  ///< enabled.

  /// Optional raw GStreamer fragment inserted before `imagefreeze` (advanced use).
  std::string extra_fragment;
};

/**
 * @brief Build an image-input Graph: file source, decoder, and `imagefreeze` to a video stream.
 *
 * The group decodes the still, repeats it with `imagefreeze`, and applies the configured
 * frame rate, format, and size. When the group requests NV12 or I420 with an unspecified
 * dimension, it negotiates an even pixel grid, scaling the decoded still only if needed
 * and before repeating it. Resizing may change the pixel aspect ratio.
 *
 * @param opt Configuration controlling source path, decoder backend, and output caps.
 * @return The configured `Graph` ready to be `add()`ed to a Graph.
 * @throws NeatError with `misconfig.caps` for a positive odd output width or height when
 * the group requests NV12 or I420, including NV12 required by the SiMa decoder path.
 *
 * @see VideoInputGroup
 * @see RtspDecodedInput
 * @ingroup nodes_groups
 */
simaai::neat::Graph ImageInputGroup(const ImageInputGroupOptions& opt);

} // namespace simaai::neat::nodes::groups
