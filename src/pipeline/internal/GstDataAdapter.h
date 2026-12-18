#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/TensorCore.h"
#include "pipeline/GraphOptions.h"

#include <cstddef>
#include <cstdint>
#include <string>

typedef struct _GstBuffer GstBuffer;
typedef struct _GstCaps GstCaps;
typedef struct _GstSample GstSample;

namespace simaai::neat {
struct SampleSpec;
} // namespace simaai::neat

namespace simaai::neat::pipeline_internal {

struct GstBufferBuildPolicy {
  bool allow_zero_copy = true;
  bool require_video_meta = false;
  bool allow_appsrc_pool = false;
  bool require_contiguous = false;
  bool allow_device_memory = false;
};

std::size_t tensor_plane_bytes_tight(const simaai::neat::Plane& plane, TensorDType dtype);
std::size_t tensor_bytes_tight(const simaai::neat::Tensor& input);

bool copy_tensor_payload_to(const simaai::neat::Tensor& tensor, uint8_t* dst, std::size_t dst_bytes,
                            std::string* err);
// Copy from a Read mapping of `tensor` the caller already holds, so sizing and copying an
// encoded payload share one CPU mapping. `dst` must hold `dst_bytes`.
bool copy_tensor_payload_to(const simaai::neat::Tensor& tensor,
                            const simaai::neat::Mapping& mapping, uint8_t* dst,
                            std::size_t dst_bytes, std::string* err);

// Raw video retains carrier-relative plane offsets in GstVideoMeta. A packed
// Tensor mapping already starts at byte_offset; preserve that placement in dst.
// Reads only visible rows and writes zero elsewhere; YUY2 copies its view as it lies.
bool copy_video_payload_to(const Tensor& tensor, const Mapping& mapping, uint8_t* dst,
                           std::size_t dst_bytes, std::string* err);

bool canonicalize_sample_spec(SampleSpec* spec, std::string* err);

bool derive_field_spec(const Sample& field, SampleSpec* out, std::string* err);

GstBuffer* build_gst_buffer_from_tensor(const simaai::neat::Tensor& tensor, const SampleSpec& spec,
                                        const GstBufferBuildPolicy& policy, std::string* err);

GstSample* build_gst_sample_from_tensor(const simaai::neat::Tensor& tensor, const SampleSpec& spec,
                                        const GstBufferBuildPolicy& policy, GstCaps* override_caps,
                                        std::string* err);

GstBuffer* build_copy_buffer_from_tensor(const simaai::neat::Tensor& tensor, const SampleSpec& spec,
                                         std::string* err);

GstBuffer* buffer_from_holder_if_gstsample(const simaai::neat::Tensor& tensor, std::string* err);

void copy_custom_meta(GstBuffer* dst, GstBuffer* src, const char* meta_name);

bool validate_buffer_video_meta(GstBuffer* buffer, const SampleSpec& spec, std::string* err);

// Payload bytes of an encoded Sample: the spec's size, else the whole Read mapping of its tensor.
bool resolve_encoded_payload_bytes(const simaai::neat::Mapping& mapping, const SampleSpec& spec,
                                   std::size_t* out_bytes, std::string* err);

bool attach_video_meta(GstBuffer** buffer, const SampleSpec& spec, std::string* err);
bool apply_tensor_size(GstBuffer** buffer, const SampleSpec& spec, std::string* err);

// Ensure a buffer can accept metadata writes without copying the payload.  Borrowed
// GstSample-backed buffers are often not writable even though their payload can be shared; in
// that case this replaces *buffer with a shallow GstBuffer view that references the same memory
// and parent buffer, while giving callers a writable metadata envelope.
bool ensure_writable_for_meta(GstBuffer** buffer, const SampleSpec& spec, const char* tag,
                              std::string* err);

bool wrap_cpu_dense_zero_copy(const simaai::neat::Tensor& tensor, GstBuffer** out,
                              std::string* err);

} // namespace simaai::neat::pipeline_internal
