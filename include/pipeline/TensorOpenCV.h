/**
 * @file
 * @ingroup tensors
 * @brief OpenCV helpers for Tensor.
 *
 * Provides a `cv::Mat` to `Tensor` adapter, available only when the framework
 * is built with OpenCV support (`SIMA_WITH_OPENCV`). Returned tensors can
 * either reference the Mat's data (zero-copy) or take ownership of
 * the bytes; see the function-level docs for which mode is selected.
 *
 * @see TensorAdapters.h for the GStreamer-side adapter.
 */
#pragma once

#include "pipeline/TensorCore.h"

#if defined(SIMA_WITH_OPENCV)
namespace simaai::neat {

/**
 * @brief Wrap a `cv::Mat` as a borrowed CPU `Tensor` view.
 *
 * The layout and lifetime rules of `from_cv_mat_view` apply.
 * @param mat       Source matrix; row stride is preserved.
 * @param fmt       Pixel format describing the existing bytes in @p mat.
 * @param read_only If true, disallow writes through the view. Neither value copies the data.
 * @return Tensor with shape and dtype derived from @p mat.
 * @deprecated Use the TensorMemory overload. The two-argument overload uses DSP placement.
 *             Pass TensorMemory::CPU explicitly for CPU placement.
 */
[[deprecated("Use from_cv_mat(mat, fmt, TensorMemory::DSP/CPU/MLA); "
             "from_cv_mat(mat, fmt) defaults to DSP placement.")]] Tensor
from_cv_mat(const cv::Mat& mat, ImageSpec::PixelFormat fmt, bool read_only);

/**
 * @brief Wrap a `cv::Mat` as a zero-copy CPU tensor view.
 *
 * For explicit NV12, pass a 2D `CV_8UC1` Mat with even width: H rows of Y followed by
 * H/2 rows of interleaved UV at the same byte stride, with even H. The Tensor shape is
 * `{H, W}` and the planes preserve the Mat row stride. No color conversion is performed.
 * The view retains the refcounted Mat allocation. Caller-owned external bytes must outlive
 * the view and any outstanding consumers.
 */
Tensor from_cv_mat_view(const cv::Mat& mat,
                        ImageSpec::PixelFormat fmt = ImageSpec::PixelFormat::BGR,
                        bool read_only = true);

/// Copy into an owned Tensor (DSP by default). Explicit stacked NV12 is described by
/// `from_cv_mat_view`; the copy packs both planes without row padding.
Tensor from_cv_mat(const cv::Mat& mat, ImageSpec::PixelFormat fmt = ImageSpec::PixelFormat::BGR,
                   TensorMemory memory = TensorMemory::DSP);
Tensor from_cv_mat(const cv::Mat& mat, TensorMemory memory);

} // namespace simaai::neat
#endif
