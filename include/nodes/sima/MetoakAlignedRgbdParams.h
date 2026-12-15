/**
 * @file
 * @ingroup nodes_sima
 * @brief The parameter block of the `MetoakAlignedRgbd` Node (EV74 graph 22).
 *
 * The application writes one `MetoakAlignedRgbdParams` into the node's `params_src` input
 * tensor before each frame. The kernel reads it on every frame, so any field can change from
 * one frame to the next without rebuilding the graph or the firmware.
 *
 * This is the host mirror of `struct metoak_aligned_rgbd_params` in the firmware tree
 * (`graphs/metoak_aligned_rgbd/config/metoak_aligned_rgbd_params.h`): same fields, same
 * order, 208 bytes, every field 4 bytes, no padding. The firmware rejects a block whose
 * `version` or `size_bytes` differs, and rejects out-of-range values instead of clamping
 * them. Values the firmware cannot default (calibration) are zero here and must be filled.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace simaai::neat {

/// How the disparity plane's rows (360 for the S315) become the output's rows (480).
enum class MetoakDepthUpscaleMode : std::int32_t {
  Center = 0,  ///< Native rows in the middle, "no data" rows above and below.
  Pad = 1,     ///< Native rows at the top, "no data" rows below.
  Nearest = 2, ///< Stretched over all rows, nearest source row.
  Linear = 3,  ///< Stretched, two rows blended away from depth edges.
};

/// The four bytes of one YUV 4:2:2 macropixel (two pixels) of the ISP frame.
enum class MetoakIspPixelOrder : std::int32_t {
  VYUY = 0, ///< V Y0 U Y1: what the S315 ISP channel sends.
  UYVY = 1,
  YUYV = 2,
  YVYU = 3,
};

struct MetoakAlignedRgbdParams {
  std::uint32_t version = 1;
  std::uint32_t size_bytes = 208;

  /// Live SIMOR calibration: depth_mm = bf_mm * disparity_scale / disparity, native focal
  /// length in pixels = bf_mm / base_mm. Both must be positive.
  float bf_mm = 0.0F;
  float base_mm = 0.0F;
  /// Disparity sub-pixel scale: 32 for the S315.
  float disparity_scale = 32.0F;

  /// Principal point of the disparity plane at its native size (EEPROM reference camera).
  float depth_cx = 0.0F;
  float depth_cy = 0.0F;

  /// A `MetoakDepthUpscaleMode`.
  std::int32_t depth_upscale_mode = static_cast<std::int32_t>(MetoakDepthUpscaleMode::Center);
  /// "No data" rows above the native rows in the Center and Pad modes. -1 picks the mode's
  /// own value (Center: half the added rows, Pad: 0).
  std::int32_t depth_pad_top_rows = -1;
  /// Linear only: two rows are blended only where they differ by no more than 1/this of the
  /// nearer one.
  std::int32_t depth_linear_max_jump_divisor = 10;

  /// 1: the color image takes the depth image's pinhole model (pixel aligned).
  /// 0: it takes `color_rect_k`, the ISP's own rectified model.
  std::int32_t color_align_to_depth = 1;
  /// Aligned only: horizontal shift of the color picture in native depth pixels.
  float color_align_x_offset_px = -0.6F;
  /// Aligned only: when 1, zoom depth and color together about the image centre by
  /// `color_align_zoom` (1.0 .. 1.5).
  std::int32_t color_align_zoom_enable = 0;
  float color_align_zoom = 1.05F;

  /// The eye to rectify: its first column in the ISP frame and its width, both even
  /// (640 and 640 for the S315's right eye; the width may not exceed 640).
  std::int32_t isp_eye_x = 640;
  std::int32_t isp_eye_width = 640;
  /// A `MetoakIspPixelOrder`.
  std::int32_t isp_pixel_order = static_cast<std::int32_t>(MetoakIspPixelOrder::VYUY);

  /// Calibration of that eye at `isp_eye_width` x ISP height (EEPROM ISP block):
  /// fx, fy, cx, cy; plumb_bob k1, k2, p1, p2, k3; rectification rotation, row-major.
  float color_k[4] = {};
  float color_d[5] = {};
  float color_r[9] = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
  /// The ISP's own rectified model (fx, fy, cx, cy); used only when
  /// `color_align_to_depth` is 0.
  float color_rect_k[4] = {};

  /// Rows at the top of the disparity plane that carry disparity; only these are filtered.
  /// 0 = all rows. The S315 zero-pads the last 4 of its 360 rows, so its driver uses 356.
  std::int32_t disp_valid_rows = 0;

  /// Spatial (edge-preserving) disparity filter, applied first.
  std::int32_t spatial_enable = 0;
  std::int32_t spatial_magnitude = 2;     ///< Iterations, 1..5.
  float spatial_smooth_alpha = 0.5F;      ///< Weight of the pixel itself, 0.25..1.
  std::int32_t spatial_smooth_delta = 20; ///< Raw disparity units, 1..50.
  /// Longest hole filled along a row: 0 none, 1 = 2 px, 2 = 4, 3 = 8, 4 = 16, 5 unlimited.
  std::int32_t spatial_holes_fill = 0;

  /// Temporal disparity filter, applied after the spatial one.
  std::int32_t temporal_enable = 0;
  float temporal_smooth_alpha = 0.4F;      ///< Weight of the current frame, 0..1.
  std::int32_t temporal_smooth_delta = 20; ///< Raw disparity units, 1..100.
  /// When an empty pixel keeps its last valid value: 0 never .. 8 always.
  std::int32_t temporal_persistence = 3;
  /// 1 = forget the stored history for this frame. Send 1 on the first frame of a stream.
  std::int32_t temporal_reset = 0;

  std::uint32_t reserved[2] = {};
};

static_assert(sizeof(MetoakAlignedRgbdParams) == 208, "MetoakAlignedRgbdParams ABI size");
static_assert(std::is_standard_layout_v<MetoakAlignedRgbdParams>);
static_assert(std::is_trivially_copyable_v<MetoakAlignedRgbdParams>);
static_assert(offsetof(MetoakAlignedRgbdParams, bf_mm) == 8);
static_assert(offsetof(MetoakAlignedRgbdParams, depth_upscale_mode) == 28);
static_assert(offsetof(MetoakAlignedRgbdParams, color_align_to_depth) == 40);
static_assert(offsetof(MetoakAlignedRgbdParams, isp_eye_x) == 56);
static_assert(offsetof(MetoakAlignedRgbdParams, color_k) == 68);
static_assert(offsetof(MetoakAlignedRgbdParams, color_d) == 84);
static_assert(offsetof(MetoakAlignedRgbdParams, color_r) == 104);
static_assert(offsetof(MetoakAlignedRgbdParams, color_rect_k) == 140);
static_assert(offsetof(MetoakAlignedRgbdParams, disp_valid_rows) == 156);
static_assert(offsetof(MetoakAlignedRgbdParams, spatial_enable) == 160);
static_assert(offsetof(MetoakAlignedRgbdParams, temporal_enable) == 180);
static_assert(offsetof(MetoakAlignedRgbdParams, reserved) == 200);

} // namespace simaai::neat
