/**
 * @file
 * @ingroup tensors
 * @brief Adapters for mapping GStreamer samples into Tensor.
 */
#pragma once

#include "pipeline/TensorCore.h"

#if defined(SIMA_WITH_OPENCV)
#include "pipeline/TensorOpenCV.h"
#endif

typedef struct _GstSample GstSample;

namespace simaai::neat {

/// Wrap a GstSample as a read-only Tensor without copying. NV12, NV16 and I420 chroma planes
/// cover every stored chroma sample (odd sizes round up); `Tensor::validate()` still refuses a
/// 4:2:0 or 4:2:2 frame off its even grid. Throws `NeatError` (`misconfig.input_shape`) when the
/// buffer is too small for the planes of an odd-sized frame.
Tensor from_gst_sample(GstSample* sample);

} // namespace simaai::neat
