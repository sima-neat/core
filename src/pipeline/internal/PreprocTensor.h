#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/StageRun.h"

namespace simaai::neat::stages::internal {

enum class PreprocOutput { Retained, ForImmediateMla };

Tensor preproc_tensor(const cv::Mat& input, const Model& model, PreprocOutput output,
                      ImageSpec::PixelFormat image_format = ImageSpec::PixelFormat::UNKNOWN);

// Copies a prepared tensor into its own device buffer, which releases the producer's buffer.
// `storage_bytes` makes that buffer larger than the tensor; 0 keeps the tensor's size.
Tensor own_preproc_output(const Tensor& tensor, std::size_t storage_bytes = 0U);

// When the buffer of `tensor` has preprocess metadata, returns a view of the same memory with
// `geometry` in its place; an empty one reads as none. The buffer itself does not change.
Tensor with_frame_geometry(Tensor tensor, const PreprocessRuntimeMeta& geometry);

} // namespace simaai::neat::stages::internal
