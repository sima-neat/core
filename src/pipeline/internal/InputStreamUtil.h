#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include <array>
#include <span>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pipeline/TensorTypes.h"
#include "pipeline/TensorCore.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "pipeline/internal/InputStreamTeardownPolicy.h"

#include <gst/gst.h>

namespace cv {
class Mat;
} // namespace cv

namespace simaai::neat {

struct InputOptions;
struct Sample;
struct SampleSpec;
struct InputStreamOptions;

struct Status {
  std::string message;
};

template <typename T, typename E> class Expected {
public:
  Expected(const T& value) : value_(value) {}
  Expected(T&& value) : value_(std::move(value)) {}
  Expected(const E& error) : error_(error) {}
  Expected(E&& error) : error_(std::move(error)) {}

  explicit operator bool() const {
    return value_.has_value();
  }
  bool ok() const {
    return value_.has_value();
  }

  const T& value() const {
    return *value_;
  }
  T& value() {
    return *value_;
  }
  const E& error() const {
    return *error_;
  }
  E& error() {
    return *error_;
  }

private:
  std::optional<T> value_;
  std::optional<E> error_;
};

enum class SampleMediaKind {
  RawVideo,
  Tensor,
  Encoded,
};

struct PlaneInfo {
  simaai::neat::PlaneRole role = simaai::neat::PlaneRole::Unknown;
  int width = -1;
  int height = -1;
  int64_t stride_bytes = 0;
  int64_t offset_bytes = 0;
  size_t size_bytes = 0;
};

// Interpretation travels with raw pixels across segmented graph edges. Empty
// fields mean unspecified; never replace them with guessed color defaults.
// Specs and keys leave it unset for frames that carry none.
struct RawVideoInterpretation {
  std::string colorimetry;
  std::string chroma_site;
  std::string interlace_mode;
  int par_n = 0;
  int par_d = 1;
  bool operator==(const RawVideoInterpretation&) const = default;
};

struct CapKey {
  SampleMediaKind kind = SampleMediaKind::Tensor;
  std::string media_type;
  std::string format;
  int width = -1;
  int height = -1;
  int fps_n = 0;
  int fps_d = 1;
  std::optional<RawVideoInterpretation> video;
  TensorDType dtype = TensorDType::UInt8;
  TensorLayout layout = TensorLayout::Unknown;
  std::vector<int64_t> shape;
  bool tensor_envelope_transport = false;
  std::size_t caps_hash = 0;

  bool operator==(const CapKey& other) const {
    if (kind != other.kind)
      return false;
    switch (kind) {
    case SampleMediaKind::RawVideo:
      return media_type == other.media_type && format == other.format && width == other.width &&
             height == other.height && fps_n == other.fps_n && fps_d == other.fps_d &&
             video == other.video;
    case SampleMediaKind::Tensor:
      return dtype == other.dtype && shape == other.shape &&
             tensor_envelope_transport == other.tensor_envelope_transport;
    case SampleMediaKind::Encoded:
      return caps_hash == other.caps_hash;
    }
    return false;
  }
  bool operator!=(const CapKey& other) const {
    return !(*this == other);
  }

  std::string to_string() const;
};

struct CapKeyHash {
  std::size_t operator()(const CapKey& key) const;
};

struct TensorCompatDims {
  int width = -1;
  int height = -1;
  int depth = -1;
};

std::vector<int64_t> tensor_shape_from_compat_dims(int width, int height, int depth,
                                                   TensorLayout layout);
TensorCompatDims tensor_compat_dims_from_shape(std::span<const int64_t> shape, TensorLayout layout);

// Project only the batch-one alias authorized by the selected Model ingress.
void project_model_input_spec(SampleSpec& spec, std::span<const std::int64_t> model_shape);

CapKey capkey_from_spec(const SampleSpec& spec);
std::string caps_string_from_spec(const SampleSpec& spec);

struct SampleSpec {
  SampleMediaKind kind = SampleMediaKind::Tensor;
  std::string media_type;
  std::string format;
  TensorDType dtype = TensorDType::UInt8;
  TensorLayout layout = TensorLayout::Unknown;
  std::vector<int64_t> shape;
  // Raw-video compatibility only. Tensor truth is carried in `shape`.
  int width = -1;
  int height = -1;
  int depth = -1;
  bool tensor_envelope_transport = false;
  int fps_n = 0;
  int fps_d = 1;
  std::optional<RawVideoInterpretation> video;
  std::vector<PlaneInfo> planes;
  // Selected tensor view bytes; required_bytes_actual may instead describe a
  // larger TensorBuffer carrier transported without a copy.
  size_t tensor_view_bytes_actual = 0;
  size_t required_bytes_actual = 0;
  CapKey caps_key;
  std::string caps_string;
};

// Borrowed metadata only: no mapping, payload ownership, caps or heap allocation.
// Shape borrows the input and therefore must not outlive the call's input value.
struct InputGeometry {
  SampleMediaKind kind = SampleMediaKind::Tensor;
  std::string_view media_type;
  std::string_view format;
  TensorDType dtype = TensorDType::UInt8;
  TensorLayout layout = TensorLayout::Unknown;
  std::span<const int64_t> shape;
  int width = -1, height = -1, depth = -1;
  struct Planes {
    std::array<PlaneInfo, 3> values{};
    std::size_t count = 0;
    void clear() noexcept {
      count = 0;
    }
    void push_back(const PlaneInfo& plane) {
      values.at(count++) = plane;
    }
    auto begin() const noexcept {
      return values.begin();
    }
    auto end() const noexcept {
      return values.begin() + count;
    }
  } planes;
  size_t tensor_view_bytes_actual = 0;
  size_t required_bytes_actual = 0;
};
// Exact tensor contract matching with the existing unit-batch projection and
// single-channel HW convenience view; non-unit axes/batches never disappear.
bool input_geometry_matches_logical_shape(const InputGeometry&,
                                          std::span<const std::int64_t> expected,
                                          TensorLayout expected_layout) noexcept;
InputGeometry describe_tensor_geometry_or_throw(const Tensor&, const InputOptions&, const char*);
InputGeometry describe_mat_geometry_or_throw(const cv::Mat&, const InputOptions&, const char*);
SampleSpec derive_mat_spec_or_throw(const cv::Mat&, const InputOptions&);
// Caller rejection is synchronous and never mutates Run terminal/error state.
void validate_sample_attributes(const Sample&, const char* where);
void validate_public_input(const cv::Mat&, const InputOptions&, const InputStreamOptions&,
                           const char*);
void validate_public_input(const Tensor&, const InputOptions&, const InputStreamOptions&,
                           const char*);
void validate_public_input(const Sample&, const InputOptions&, const InputStreamOptions&,
                           const char*);

Expected<SampleSpec, Status> derive_sample_spec_or_error(const Sample& sample);
// fps_n/fps_d: stream framerate to describe in raw-video caps; 0/1 leaves it out.
SampleSpec derive_sample_spec_or_throw(const Sample& sample, int fps_n = 0, int fps_d = 1);
// Envelope descriptors retain physical strides separately from logical caps.
SampleSpec describe_tensor_spec_or_throw(const simaai::neat::Tensor& input, const InputOptions& opt,
                                         const char* where);
SampleSpec derive_tensor_spec_or_throw(const simaai::neat::Tensor& input, const InputOptions& opt,
                                       const char* where);
simaai::neat::Tensor tensor_from_cv_mat(const cv::Mat& mat, const InputOptions& opt,
                                        const char* where,
                                        pipeline_internal::InputMemoryTarget target =
                                            pipeline_internal::InputMemoryTarget::Unspecified);

struct InputBufferPoolGuard {
  std::unique_ptr<GstBufferPool, void (*)(GstBufferPool*)> pool{nullptr, +[](GstBufferPool*) {}};
};

struct ResolvedInputMemoryPolicy {
  pipeline_internal::InputMemoryTarget allocation;
  const char* target_source = "heuristic";
};

ResolvedInputMemoryPolicy
resolve_input_memory_policy(const InputOptions& opt,
                            pipeline_internal::InputMemoryTarget target =
                                pipeline_internal::InputMemoryTarget::Unspecified);

// Driver-backed async stages own submitted work until their GStreamer stop
// callback reaps it. Their appsrc pipelines must therefore reach NULL instead
// of being handed to the detached reaper.
pipeline_internal::InputStreamTeardownPolicy
inputstream_pipeline_teardown_policy(std::string_view pipeline);

struct StreamIdOverride {
  std::optional<std::string> value;
  StreamIdOverride() = default;
  StreamIdOverride(std::nullopt_t) : value(std::nullopt) {}
  StreamIdOverride(std::optional<std::string> v) : value(std::move(v)) {}
};

struct BufferNameOverride {
  std::optional<std::string> value;
  BufferNameOverride() = default;
  BufferNameOverride(std::nullopt_t) : value(std::nullopt) {}
  BufferNameOverride(std::optional<std::string> v) : value(std::move(v)) {}
};

struct SampleTimingOverrides {
  std::optional<int64_t> frame_id;
  std::optional<uint64_t> pts_ns;
  std::optional<uint64_t> dts_ns;
  std::optional<uint64_t> duration_ns;

  bool empty() const {
    return !frame_id.has_value() && !pts_ns.has_value() && !dts_ns.has_value() &&
           !duration_ns.has_value();
  }
};

SampleTimingOverrides sample_timing_overrides_from_sample(const Sample& sample);

GstCaps* caps_from_spec(const SampleSpec& spec);
GstBuffer* allocate_input_buffer(size_t bytes, const InputOptions& opt, InputBufferPoolGuard& guard,
                                 pipeline_internal::InputMemoryTarget target =
                                     pipeline_internal::InputMemoryTarget::Unspecified);
int64_t next_input_frame_id();
// GstSimaMeta of `buffer`, found through its registered API type; nullptr when
// absent or not registered yet.
GstCustomMeta* sima_meta_find(GstBuffer* buffer);
enum class SimaMetaWrite {
  Existing,     ///< Write only a GstSimaMeta the buffer already carries.
  AddIfMissing, ///< Add an empty GstSimaMeta when the buffer has none.
};
// Edit in place only: the structure shares the buffer's refcount, so shared writes are refused.
// Returns nullptr when shared, unregistered, or missing in Existing mode.
GstStructure* sima_meta_structure_for_write(GstBuffer* buffer, SimaMetaWrite mode);
// Borrowed identity structure (null field means outer); null on a shared or unavailable target.
// Throws std::runtime_error on malformed compact metadata or failed materialisation.
GstStructure* ensure_sima_meta_fields(GstBuffer* buffer, const Sample& bundle, const Sample* field,
                                      const char* buffer_name);
bool maybe_add_simaai_meta(GstBuffer* buffer, int64_t frame_id, const InputOptions& opt);
void dump_buffer_memories(GstBuffer* buffer, const char* label);
void dump_sima_meta(GstBuffer* buffer, const char* label);
void dump_sima_meta_full(GstBuffer* buffer, const char* label);
void debug_input_buffer_release(GstBuffer* buffer, const char* where);
void track_input_pool_acquire(GstBufferPool* pool, GstBuffer* buffer, size_t bytes,
                              const char* where, double wait_ms, bool ok);
void track_input_pool_release(GstBuffer* buffer, const char* where);
GstBuffer*
attach_simaai_meta_inplace(GstBuffer* buffer, const InputOptions& opt, InputBufferPoolGuard& guard,
                           const char* label,
                           const std::optional<int64_t>& frame_id_override = std::nullopt,
                           const StreamIdOverride& stream_id_override = {},
                           const BufferNameOverride& buffer_name_override = {});
bool update_simaai_meta_fields(
    GstBuffer* buffer, const std::optional<int64_t>& frame_id_override,
    const std::optional<int64_t>& input_seq_override,
    const std::optional<int64_t>& orig_input_seq_override,
    const std::optional<std::string>& stream_id_override,
    const std::optional<std::string>& buffer_name_override,
    const std::optional<uint64_t>& timestamp_override = std::nullopt,
    const std::optional<std::string>& origin_stage_id_override = std::nullopt,
    const std::optional<int>& origin_output_slot_override = std::nullopt);
bool write_sample_timing_to_gst_buffer(GstBuffer* buffer, const SampleTimingOverrides& timing);
void restore_sample_timing_from_gst_buffer(GstBuffer* buffer, Sample* out);
bool write_simaai_preprocess_meta(GstBuffer* buffer, const PreprocessRuntimeMeta& meta);
// Merge `axis_perm` (and only that field) onto an existing GstSimaMeta on
// `buffer`. Adds GstSimaMeta if absent. The plugin path no longer writes
// preproc_axis_perm because that field is framework-owned semantic
// (the user's resolved layout_convert.perm); the framework merges it onto
// the buffer's existing meta at handoff time without overwriting any
// plugin-authored geometry/affine/flag fields.
bool merge_simaai_preprocess_axis_perm(GstBuffer* buffer, const std::vector<int>& axis_perm);
// Read the observed window independently of the ROI request flag.
bool read_preprocess_source_rect(const GstStructure* fields, std::array<int, 4>& rect);
// A missing transform is not an error. A partial or contradictory one is.
const char* read_preprocess_affine(const PreprocessRuntimeMeta& meta,
                                   std::optional<std::array<double, 6>>& matrix);
const char* read_preprocess_affine(const GstStructure* fields,
                                   std::optional<std::array<double, 6>>& matrix);
std::optional<PreprocessRuntimeMeta> read_simaai_preprocess_meta(GstBuffer* buffer);
// Presence, not validation: probes must never replace malformed facts with a template.
bool has_simaai_preprocess_meta(GstBuffer* buffer);
// Collect evidence for one image only. A head may omit the mapping of a
// whole frame, but cannot contradict another head's source or placement.
struct PreprocessHeads {
  int width = 0, height = 0;
  std::array<std::int64_t, 4> placed{};
  std::optional<std::array<double, 6>> matrix;
  bool missing = false;
  bool partial = false;

  bool add(int w, int h, const std::array<std::int64_t, 4>& placement,
           const std::optional<std::array<double, 6>>& affine, bool is_partial);
  bool consistent(bool requires_affine) const;
  const char* collect(std::optional<PreprocessRuntimeMeta>& image,
                      const PreprocessRuntimeMeta& head);
};
// Whether a model-to-original affine maps the scaled image's {x, y, width, height}
// on the canvas onto the whole original image, to within half a canvas pixel (below
// the resolution masks are decoded at): the one transform the Segment Anything mask
// kernel reproduces. A crop or ROI composed before the resize maps it onto part of
// the image instead.
bool preprocess_affine_covers_image(const std::array<double, 6>& model_to_original,
                                    int original_width, int original_height,
                                    const std::array<std::int64_t, 4>& placed,
                                    double tolerance = 0.5);
bool copy_simaai_preprocess_meta(GstBuffer* dst, GstBuffer* src, std::string* err = nullptr);
std::optional<std::string>
validate_simaai_preprocess_meta_required_fields(GstBuffer* buffer,
                                                const std::vector<std::string>& required_fields,
                                                PreprocessRuntimeMeta* out_meta = nullptr);
std::optional<PreprocessRuntimeMeta>
make_simaai_preprocess_meta_from_template(const InputOptions& opt, int input_width,
                                          int input_height);
bool apply_simaai_preprocess_meta_template(GstBuffer* buffer, const InputOptions& opt,
                                           int input_width, int input_height);

} // namespace simaai::neat
