#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/TensorCore.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

typedef struct _GstSample GstSample;
typedef struct _GstBuffer GstBuffer;

namespace simaai::neat {
struct Sample;
}

namespace simaai::neat::pipeline_internal {

// Preserve the ordinals used by existing C++ callers and Python enum pickles.
inline constexpr auto kLegacyA65TensorMemory = static_cast<TensorMemory>(3);
inline constexpr auto kLegacyApuDeviceType = static_cast<DeviceType>(1);

inline constexpr bool tensor_memory_is_cpu(TensorMemory memory) {
  return memory == TensorMemory::CPU || memory == kLegacyA65TensorMemory;
}

struct TensorIoStats {
  std::uint64_t tensor_copy_count = 0;
  std::uint64_t tensor_copy_bytes = 0;
  std::uint64_t tensor_view_count = 0;
  std::uint64_t gst_memory_map_calls = 0;
  std::uint64_t holder_fast_path_hits = 0;
  std::uint64_t bundle_projection_count = 0;
  std::uint64_t packed_view_reuse_hits = 0;
  std::uint64_t packed_view_reuse_opportunities = 0;

  double packed_view_reuse_ratio() const {
    if (packed_view_reuse_opportunities == 0) {
      return 1.0;
    }
    return static_cast<double>(packed_view_reuse_hits) /
           static_cast<double>(packed_view_reuse_opportunities);
  }
};

std::shared_ptr<simaai::neat::Storage> make_gst_sample_storage(GstSample* sample);
std::shared_ptr<simaai::neat::Storage>
make_gst_sample_storage_with_segments(GstSample* sample,
                                      std::vector<simaai::neat::Segment> segments);
// Rebind admitted names to this frame's live carrier extents without admitting
// descriptors, mapping payloads, or acquiring a CPU synchronization epoch.
enum class TensorBufferBindingResult { Current, IncompatibleCarrierCount, Invalid };
TensorBufferBindingResult tensor_buffer_current_segments(
    GstBuffer* buffer, const std::vector<simaai::neat::Segment>& admitted_segments,
    std::vector<simaai::neat::Segment>* current_segments, std::string* err);
TensorIoStats snapshot_tensor_io_stats();
void reset_tensor_io_stats();
void record_tensor_holder_fast_path_hit();
void record_tensor_bundle_projection(std::size_t field_count);
void record_tensor_packed_view_reuse(std::size_t logical_output_count,
                                     std::size_t unique_memory_count, bool materialize_output);
const char* storage_kind_name(simaai::neat::StorageKind kind);

// Data type names in tensor caps and tags (`FP32`, `EVXX_BF16`, ...) for Owned-output trimming
// and the tensor caps adapter; exact, case-insensitive, no allocation. `MLA` is a transport.
std::optional<simaai::neat::TensorDType> parse_dtype_token(std::string_view token) noexcept;

// Get a ref-counted GstBuffer from a tensor holder (e.g. GstSample holder).
// The returned buffer must be unref'd if it is not pushed into appsrc.
GstBuffer* buffer_from_tensor_holder(const std::shared_ptr<void>& holder);

// Map tensor payload for CPU access. Uses device-aware mapping for GstSample-backed
// tensors when available, and falls back to the storage mapping for other cases.
simaai::neat::Mapping map_tensor_view(const simaai::neat::Tensor& tensor,
                                      simaai::neat::MapMode mode);

// A bound, dense numerical rank-zero Tensor describes one dtype element. Empty
// shape alone does not turn an unbound/default Tensor or an explicitly opaque
// carrier into a scalar. Geometry/bounds remain separate admission checks: a
// malformed scalar must fail them rather than fall back to whole-carrier access.
inline bool is_bound_dense_scalar(const simaai::neat::Tensor& tensor) noexcept {
  return tensor.storage && tensor.is_dense() && tensor.shape.empty() && !tensor.semantic.encoded &&
         !tensor.semantic.byte_stream && !tensor.semantic.tess && !tensor.semantic.text;
}

// Internal checked dense READ for shape-bounded consumers. Returns the exact
// reachable tensor span (including positive stride gaps), with byte_offset
// applied once. Invalid/unsupported geometry or insufficient authority returns
// an empty Mapping. Does not change public Tensor::map/view semantics or bypass
// the existing custom/selected-segment mapping contract.
simaai::neat::Mapping map_dense_tensor_read(const simaai::neat::Tensor& tensor);

// Metadata-only check that a single-plane, non-tiled view lies inside its bound storage:
// byte_offset, stride rank, dimensions and the strided byte range against
// storage->size_bytes (0 means unknown and skips only the upper bound). Never maps the
// storage, so a mapper wider than the tensor's segment cannot widen the view. Returns
// nullptr when the view is in bounds or the rule does not apply.
const char* dense_storage_bounds_error(const simaai::neat::Tensor& tensor) noexcept;

// Turn a dense 2-D UInt8 view of a stacked NV12 frame (H rows of Y, then H/2 rows of interleaved
// UV, both at the view's row stride) into a composite tensor with Y and UV planes. Validates the
// real strides and the extent; returns nullptr on success, else the reason, leaving the tensor
// unchanged. Callers word the error and set the image semantic.
const char* describe_stacked_nv12(simaai::neat::Tensor& tensor);

// The metadata part of describe_stacked_nv12 (dtype, layout, shape, strides), without storage.
const char* stacked_nv12_layout_error(const simaai::neat::Tensor& tensor);

// The I420 counterpart of describe_stacked_nv12: H rows of Y, then the U and V planes with H/2
// rows of W/2 bytes each, without row padding. Gives the tensor Y, U and V planes.
const char* describe_stacked_i420(simaai::neat::Tensor& tensor);

// The metadata part of describe_stacked_i420 (dtype, layout, shape, strides), without storage.
const char* stacked_i420_layout_error(const simaai::neat::Tensor& tensor);

// Materialize public output storage once per carrier, retaining tensor views and
// metadata but no producer buffer/pool loan. Auto may preserve actual DMA-BUFs
// and certified framework terminal host carriers, selected per tensor span.
void materialize_owned_output(Sample& sample, bool preserve_framework = false);

// True when the tensor's storage is a copy made by materialize_owned_output.
bool tensor_is_owned_copy(const simaai::neat::Tensor& tensor);

// Copy a specific GstBuffer memory index into an owned simaai::neat::Tensor.
simaai::neat::Tensor copy_tensor_from_sample_memory(const simaai::neat::Tensor& ref,
                                                    int memory_index, bool keep_holder = true);
simaai::neat::Tensor tensor_view_from_sample_memory(const simaai::neat::Tensor& ref,
                                                    int memory_index, bool keep_holder = true);
simaai::neat::Tensor tensor_view_from_sample_segment(const simaai::neat::Tensor& ref,
                                                     const std::string& segment_name,
                                                     int fallback_memory_index,
                                                     bool keep_holder = true);
std::shared_ptr<void> holder_from_tensor(const simaai::neat::Tensor& tensor);

} // namespace simaai::neat::pipeline_internal
