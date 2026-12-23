/**
 * @file
 * @ingroup tensors
 * @brief The `Tensor` type — a labeled box of numbers, plus all its supporting types.
 *
 * This is the framework's universal data carrier. A `Tensor` knows what numbers it holds
 * (`dtype`, `shape`, `strides_bytes`), where they live (`device`, `storage` of one of
 * four `StorageKind`s), and what they *represent* (`Semantic` — image, audio, tessellated
 * tile, encoded video, quantization payload, or preprocessing residue). The Tensor's storage
 * is typically zero-copy across processors via the unified IOMMU; this file defines the
 * `TensorBuffer` abstraction that hides the per-storage-kind details.
 *
 * Headline types in this file:
 *   - `Tensor` — the user-facing struct.
 *   - `TensorBuffer` (alias `Storage`) — the storage handle with `map_fn` for read/write.
 *   - `Mapping` — a scoped read/write window into a buffer (RAII-unmap on destruction).
 *   - `Plane` — per-plane info for composite formats (NV12 = Y + UV, I420 = Y + U + V).
 *   - `Semantic` — discriminated union of "what this tensor means" (image, audio, tess, etc.).
 *   - `TensorRouteMeta` — routing metadata used by multi-output models.
 *   - `Stamp` / `TimePoint` — the context a Tensor carries (stream, sequence, frame id, times).
 *   - `TensorEnvelope` — a Tensor's stamp and, for a record, its named fields.
 *   - `Device` / `DeviceType` — where the tensor lives (CPU, DSP, or MLA).
 *
 * @see "Tensors: hiding the memory mess" (§0.10 of the design deep dive)
 * @see TensorTypes.h for dtype/layout/axis-semantic enums
 * @see TensorSpec.h for `TensorConstraint` (the matching contract)
 */
#pragma once

#include "pipeline/TensorTypes.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core.hpp>
#endif

namespace simaai::neat {

/**
 * @brief Where a tensor's data lives — which processor can read it directly.
 *
 * CPU is the host Cortex-A65. DSP identifies memory accessible to the EV74 DSP.
 * MLA identifies memory accessible to the machine learning accelerator. Some buffers
 * can be accessed by multiple devices without a transfer.
 * @ingroup tensors
 */
enum class DeviceType {
  CPU = 0,     ///< Host CPU (Arm Cortex-A65).
  DSP = 2,     ///< Memory accessible to the DSP (EV74).
  MLA = 3,     ///< Memory accessible to the machine learning accelerator.
  UNKNOWN = 4, ///< Placement not specified.
  /// Legacy application-processor device value.
  SIMA_APU [[deprecated("Use DeviceType::CPU. This name will be removed in a future release.")]] =
      1,
  SIMA_CVU [[deprecated("Use DeviceType::DSP. This name will be removed in a future release.")]] =
      DSP,
  SIMA_MLA [[deprecated("Use DeviceType::MLA. This name will be removed in a future release.")]] =
      MLA,
};

/// Device descriptor: type + numeric ID (for multi-device boards).
struct Device {
  DeviceType type = DeviceType::CPU; ///< Which processor this device refers to.
  int id = 0; ///< Numeric ID disambiguating multiple devices of the same type.
};

/**
 * @brief How a `TensorBuffer`'s memory was acquired and how to access it.
 *
 * Determines the framework's strategy for `map()` and lifetime management. `CpuOwned` is the
 * default — framework allocated, framework frees. `CpuExternal` wraps a foreign pointer
 * (cv::Mat data, NumPy array, mmap'd file). `GstSample` carries a reference to a GStreamer
 * sample. That sample may retain a producer pool loan (`Auto`/`ZeroCopy`) or own an independent
 * system-memory copy (`Owned`); the storage kind alone does not distinguish them.
 * `DeviceHandle` lives in accelerator memory (e.g., MLA scratchpad) and
 * requires an explicit transfer for CPU access.
 * @ingroup tensors
 */
enum class StorageKind {
  CpuOwned = 0, ///< Framework allocated; freed when the storage refcount hits zero.
  CpuExternal,  ///< Wraps a foreign pointer; lifetime tracked via `holder`.
  GstSample,    ///< Refcounted GStreamer carrier, either borrowed or independently allocated.
  DeviceHandle, ///< Lives in accelerator memory; CPU access requires an explicit transfer.
  Unknown,
};

/**
 * @brief Placement for Tensor creators that materialize owned storage.
 *
 * Owning creators default to DSP placement in DSP-accessible DDR/CMA. Use CPU for
 * ordinary malloc-backed host tensors, or MLA for DMS0-backed tensors when the
 * runtime allocator is available.
 */
enum class TensorMemory {
  DSP = 0,
  CPU = 1,
  MLA = 2,
  Auto = 4,
  EV74 [[deprecated("Use TensorMemory::DSP. This name will be removed in a future release.")]] =
      DSP,
  A65 [[deprecated("Use TensorMemory::CPU. This name will be removed in a future release.")]] = 3,
};

/// Short public alias for memory placement in Tensor/Sample constructors.
using Memory = TensorMemory;

/**
 * @brief Role of a plane within a composite (multi-plane) tensor.
 *
 * Composite tensors carry their planes as separate `Plane` records. NV12 has Y + UV; I420
 * has Y + U + V; single-plane formats use the default `Unknown`.
 * @ingroup tensors
 */
enum class PlaneRole {
  Unknown = 0,
  Y,  ///< Luminance plane.
  U,  ///< Chrominance-U plane (I420).
  V,  ///< Chrominance-V plane (I420).
  UV, ///< Interleaved chrominance plane (NV12).
};

/// Access mode for `TensorBuffer::map()`. Affects whether the framework treats the mapping as read
/// or write.
enum class MapMode {
  Read = 0,  ///< Read-only map; framework may skip cache invalidation if known clean.
  Write,     ///< Write-only map; framework may skip read-back; flushes cache on unmap.
  ReadWrite, ///< Both directions; framework treats as full ownership transfer for the mapping's
             ///< lifetime.
};

/**
 * @brief Image-tensor metadata: pixel format and (optional) color space.
 *
 * Set on the `Tensor::semantic.image` optional when the tensor carries pixel data. The
 * pixel format is the structural shape (channels, plane count). Raw-video transport forwards a
 * valid GStreamer colorimetry in `color_space` into the caps and ignores any other value.
 * @ingroup tensors
 */
struct ImageSpec {
  /// Pixel format enumeration covering the framework's supported image layouts.
  enum class PixelFormat {
    RGB = 0, ///< Packed RGB, 3 channels, 8 bits per channel.
    BGR,     ///< Packed BGR (OpenCV's native default), 3 channels, 8 bpp.
    GRAY8,   ///< Single-channel 8-bit grayscale.
    NV12,    ///< 4:2:0 chroma with interleaved UV plane (camera-native on most chips).
    I420,    ///< 4:2:0 chroma with separate U and V planes.
    UNKNOWN,
    NV16 = 6, ///< 4:2:2 chroma with a full-height interleaved UV plane.
    YUYV = 7, ///< Packed HWC2 storage; two bytes per pixel, shared chroma.
  };

  PixelFormat format = PixelFormat::UNKNOWN; ///< Pixel format of the image data.
  /// GStreamer colorimetry (e.g., `"bt709"`, `"bt601"`, `"sRGB"`); raw-video
  /// transport forwards it into the caps when valid. Empty = unspecified.
  std::string color_space;
};

/// Short public alias for image pixel format in Tensor/Sample constructors.
using ImageType = ImageSpec::PixelFormat;

/// Audio-tensor metadata: sample rate, channel count, interleaving.
struct AudioSpec {
  int sample_rate = 0; ///< Hz.
  int channels = 0;    ///< Channel count (1 = mono, 2 = stereo).
  bool interleaved =
      true; ///< If `true`, channels are interleaved (LRLRLR…); if `false`, planar (LL…RR…).
};

/// Token-tensor metadata for NLP-style tensors.
struct TokensSpec {
  int vocab_size = 0; ///< Vocabulary size (used for one-hot widths and bounds checks).
};

/**
 * @brief UTF-8 text tensor metadata.
 *
 * Text is carried as a normal dense `UInt8` 1D tensor containing UTF-8 bytes.
 * Prompt interpretation is intentionally not part of this semantic; graph nodes
 * decide how text samples are interpreted.
 */
struct TextSpec {
  std::string encoding = "utf-8"; ///< Text encoding. The only supported value is UTF-8.
};

/**
 * @brief Encoded-stream tensor metadata: which codec the bytes represent.
 *
 * Set on `Tensor::semantic.encoded` when the tensor carries an encoded media bitstream
 * (e.g., output of an H.264 encoder, input to a decoder).
 * @ingroup tensors
 */
struct EncodedSpec {
  /// Codec identifier for an encoded media bitstream.
  enum class Codec {
    H264 = 0, ///< Raw H.264 Annex-B bitstream.
    H265,     ///< Raw H.265 / HEVC bitstream.
    RTP_H264, ///< RTP-packetized H.264.
    RTP_H265, ///< RTP-packetized H.265.
    JPEG,     ///< JPEG-encoded image.
    UNKNOWN,
  };

  Codec codec = Codec::UNKNOWN; ///< Codec identifier for the encoded bitstream.
};

/**
 * @brief Opaque byte-stream tensor metadata.
 *
 * Set on `Tensor::semantic.byte_stream` when the tensor carries raw bytes that should not be
 * interpreted as a structured numeric tensor by the transport layer. The downstream stage owns
 * the byte contract (size, layout, meaning).
 * @ingroup tensors
 */
struct ByteStreamSpec {
  /// Byte-level payload formats for opaque raw-byte tensors.
  enum class ByteFormat {
    Raw = 0, ///< Raw opaque bytes; downstream interprets byte contract out-of-band.
  };

  ByteFormat format = ByteFormat::Raw; ///< Byte payload format.
  std::string description; ///< Optional human-readable contract hint; empty = unspecified.
};

/// Convenience top-level alias for `ByteStreamSpec::ByteFormat`.
/// @ingroup tensors
using ByteFormat = ByteStreamSpec::ByteFormat;

/**
 * @brief Quantization metadata for INT8/INT16 tensors.
 *
 * For per-tensor quantization, set `scale` and `zero_point` directly. For per-channel
 * (typical for quantized weights), populate `scales` and `zero_points` and set `axis` to
 * the channel dimension index.
 * @ingroup tensors
 */
struct QuantSpec {
  float scale = 1.0f;        ///< Per-tensor scale (`x_real = (x_int - zero_point) * scale`).
  int32_t zero_point = 0;    ///< Per-tensor zero point.
  int axis = -1;             ///< Channel axis for per-channel quantization (-1 = per-tensor).
  std::vector<float> scales; ///< Per-channel scales (used when `axis >= 0`).
  std::vector<int32_t> zero_points; ///< Per-channel zero points (used when `axis >= 0`).
};

/**
 * @brief Tessellation metadata — tile geometry for the MLA's tile-block layout.
 *
 * Tensors flowing into the MLA are tile-blocked into VCCM-sized chunks. `slice_shape` is the
 * tile geometry (e.g., `[8, 8, 32]` for an 8×8×32 tile). The `format` token identifies the
 * specific tessellation variant.
 * @see "Tessellation/quant/cast" (§17 of the design deep dive)
 * @ingroup tensors
 */
struct TessSpec {
  std::vector<int64_t> slice_shape; ///< Per-axis tile dimensions.
  std::string format; ///< Tessellation format token (specific to the MLA hardware revision).
  // Explicit checked storage description. Empty axes/zero bytes retain legacy
  // format-only annotations, which do not prove a non-dense physical layout.
  std::vector<int64_t> axes;     ///< D/H/W/C logical axes; -1 is an absent unit axis.
  std::size_t storage_bytes = 0; ///< Exact tiled payload extent, including tile padding.

  /// Replace the slice shape (move-friendly).
  void set_slice_shape(std::vector<int64_t> shape) {
    slice_shape = std::move(shape);
  }
};

/**
 * @brief Detection-decoder metadata — tags tensors that carry packed detection output.
 *
 * Set on tensors produced by detection-decoder stages (`BoxDecode` today). The `format` token
 * identifies the wire layout the
 * consumer should parse — for example `"BBOX"` for the standard
 * `uint32 count + N × 24-byte RawBox` layout consumed by
 * `decode_bbox_tensor` / `pyneat.decode_bbox`, or task-specific BoxDecode tokens for pose and
 * segmentation payloads.
 *
 * Historically this information was overloaded onto `TessSpec::format`, but tessellation is
 * about MLA tile geometry, not about detection payload formats. `DetectionSpec` is the
 * type-honest home for detection-stage output tags.
 *
 * @ingroup tensors
 */
struct DetectionSpec {
  /// Wire-format token (e.g., `"BBOX"`). Consumer dispatches on this string.
  std::string format;
};

/** Feature-extractor output metadata (for example SuperPoint feature points). */
struct FeatureSpec {
  /// Versioned wire-format token (for example `"FEATURE_POINTS_V1"`).
  std::string format;
};

/**
 * @brief One runtime ROI window consumed by preprocessing.
 *
 * `batch_index` selects the source image inside the incoming image batch. `x`/`y`
 * are signed so callers can request windows that partly fall outside the source
 * image; preprocess pads those out-of-frame pixels.
 *
 * @ingroup tensors
 */
struct PreprocessRoi {
  int batch_index = 0; ///< Source image index inside the incoming image batch.
  int x = 0;           ///< ROI left coordinate in source-frame pixels.
  int y = 0;           ///< ROI top coordinate in source-frame pixels.
  int width = 0;       ///< ROI width in pixels; must be positive when active.
  int height = 0;      ///< ROI height in pixels; must be positive when active.
};

/// Per-ROI 2×3 affine matrix from model/preprocessed coordinates to source-frame coordinates.
struct PreprocessAffine {
  double m00 = 1.0;
  double m01 = 0.0;
  double m02 = 0.0;
  double m10 = 0.0;
  double m11 = 1.0;
  double m12 = 0.0;
};

/**
 * @brief Per-buffer preprocessing context — the inverse-transform breadcrumb trail.
 *
 * When the framework's preprocess stage resizes/letterboxes/normalizes an input image, it
 * records what it did into this struct and attaches it as `Tensor::semantic.preprocess`. The
 * downstream BoxDecode (and any user code) uses these fields to map model-space coordinates
 * (e.g., detected boxes in 640×640) back to original image coordinates.
 *
 * The `affine_*` fields encode the full 2×3 affine transform from model input coordinates
 * to original image coordinates, matching preprocess publication and ROI affine metadata.
 * @ingroup tensors
 */
struct PreprocessRuntimeMeta {
  int original_width = 0;  ///< Width of the source frame in pixels before preprocess.
  int original_height = 0; ///< Height of the source frame in pixels before preprocess.
  int resized_width = 0;   ///< Width after the resize step (before any padding).
  int resized_height = 0;  ///< Height after the resize step (before any padding).
  int scaled_width = 0;    ///< Width after scaling (resize × additional scale factor).
  int scaled_height = 0;   ///< Height after scaling (resize × additional scale factor).
  int pad_left = 0;        ///< Letterbox padding added on the left edge, in pixels.
  int pad_right = 0;       ///< Letterbox padding added on the right edge, in pixels.
  int pad_top = 0;         ///< Letterbox padding added on the top edge, in pixels.
  int pad_bottom = 0;      ///< Letterbox padding added on the bottom edge, in pixels.

  std::string resize_mode; ///< Resize policy token (e.g., `"letterbox"`, `"stretch"`).
  std::string color_in;    ///< Input color format token (e.g., `"bgr"`, `"nv12"`).
  std::string color_out;   ///< Output color format token after color-convert.
  /// Axis permutation applied by preprocess layout_convert, if any.
  std::vector<int> axis_perm;

  bool normalize = false;  ///< True if a normalize step (mean/scale) was applied.
  bool quantize = false;   ///< True if an INT8/INT16 quantize step was applied.
  bool tessellate = false; ///< True if a tessellate step (tile-block layout) was applied.

  double affine_m00 = 1.0;      ///< 2×3 affine matrix element (row 0, col 0): x scale.
  double affine_m01 = 0.0;      ///< 2×3 affine matrix element (row 0, col 1): x shear.
  double affine_m02 = 0.0;      ///< 2×3 affine matrix element (row 0, col 2): x translation.
  double affine_m10 = 0.0;      ///< 2×3 affine matrix element (row 1, col 0): y shear.
  double affine_m11 = 1.0;      ///< 2×3 affine matrix element (row 1, col 1): y scale.
  double affine_m12 = 0.0;      ///< 2×3 affine matrix element (row 1, col 2): y translation.
  double affine_scale_x = 1.0;  ///< Scalar X scale factor from model to original coordinates.
  double affine_scale_y = 1.0;  ///< Scalar Y scale factor from model to original coordinates.
  double affine_offset_x = 0.0; ///< Scalar X offset in original-image coordinates.
  double affine_offset_y = 0.0; ///< Scalar Y offset in original-image coordinates.

  bool roi_list_enabled = false; ///< True when runtime ROI-list metadata is intentionally present.
  std::vector<PreprocessRoi> rois; ///< Runtime ROI windows in output-slot order.
  int roi_input_batch_size = 0;    ///< Number of source images available to `batch_index`.
  int roi_source_width = 0;        ///< Width of each source image before ROI extraction.
  int roi_source_height = 0;       ///< Height of each source image before ROI extraction.
  int roi_source_stride_bytes = 0; ///< Source row stride in bytes, if known.
  int roi_pad_value = 0;           ///< Pad value used for out-of-frame ROI pixels.
  int roi_capacity = 0;            ///< Output-slot capacity reserved for this ROI-list dispatch.
  int roi_valid_count = 0;         ///< Number of ROI output slots containing valid data.
  int roi_input_count = 0;         ///< Number of ROIs requested before runtime filtering.
  int roi_dropped_invalid = 0;     ///< ROIs dropped because their descriptor was invalid.
  int roi_dropped_overflow = 0;    ///< ROIs dropped because they exceeded output capacity.
  std::vector<PreprocessAffine>
      roi_affines; ///< Per-valid-ROI affines in output-slot order, when available.

  /// True iff `axis_perm` is non-empty (a layout permutation was recorded).
  bool has_axis_perm() const noexcept {
    return !axis_perm.empty();
  }

  /// True iff runtime ROI-list metadata is intentionally present.
  bool has_roi_list() const noexcept {
    return roi_list_enabled || !rois.empty();
  }
};

/**
 * @brief Discriminated union of "what this tensor represents".
 *
 * A single tensor can be image data, audio, tokens, an opaque byte stream, a tessellated tile,
 * an encoded video frame, a quantization payload, or a preprocessing residue — and sometimes more
 * than one
 * at once (e.g., quantized image data). Each spec is an `std::optional`; only the relevant
 * ones are set. Consumers query the optional that matters to them.
 *
 * @code
 *   if (tensor.semantic.image.has_value()) {
 *     auto fmt = tensor.semantic.image->format;
 *     // ...
 *   }
 * @endcode
 *
 * @ingroup tensors
 */
struct Semantic {
  std::optional<ImageSpec> image;            ///< Set for image tensors.
  std::optional<AudioSpec> audio;            ///< Set for audio tensors.
  std::optional<TokensSpec> tokens;          ///< Set for token-stream tensors (NLP).
  std::optional<TextSpec> text;              ///< Set for UTF-8 text tensors.
  std::optional<ByteStreamSpec> byte_stream; ///< Set for opaque raw-byte tensors.
  std::optional<TessSpec> tess;              ///< Set for tessellated tile-layout tensors.
  std::optional<EncodedSpec> encoded;        ///< Set for encoded-stream tensors (H.264, etc.).
  std::optional<QuantSpec> quant;            ///< Set for quantized integer tensors.
  std::optional<DetectionSpec> detection;    ///< Set for detection-decoder outputs (BBOX, etc.).
  std::optional<FeatureSpec> feature;        ///< Set for feature-extractor outputs.
  std::optional<PreprocessRuntimeMeta>
      preprocess; ///< Set when the tensor was produced by a preprocess stage.
};

/**
 * @brief Scoped read/write window into a `TensorBuffer`.
 *
 * RAII: the destructor calls `unmap` (handling cache flush/sync). Move-only — a Mapping
 * uniquely owns its mapping. Created by `TensorBuffer::map(MapMode)`. Hold the Mapping while
 * you read/write `data`; let it go out of scope to release.
 *
 * @code
 *   auto m = tensor.storage->map(MapMode::Read);
 *   const uint8_t* bytes = static_cast<const uint8_t*>(m.data);
 *   // ... read m.size_bytes from bytes ...
 * @endcode
 *
 * @ingroup tensors
 */
struct Mapping {
  void* data =
      nullptr; ///< Pointer to mapped memory (CPU-readable for the duration of the Mapping).
  std::size_t size_bytes = 0; ///< Size of the mapped region in bytes.
  std::function<void()>
      unmap; ///< Cleanup callback invoked on destructor (cache flush, refcount decrement).
  std::shared_ptr<void>
      keepalive; ///< Optional lifetime guard; ensures the underlying storage outlives the Mapping.

  /// Construct an empty (unmapped) Mapping; assignable from a real mapping later.
  Mapping() = default;
  /// Mappings are non-copyable: each Mapping uniquely owns its scope.
  Mapping(const Mapping&) = delete;
  /// Mappings are non-copy-assignable: each Mapping uniquely owns its scope.
  Mapping& operator=(const Mapping&) = delete;
  /// Move-construct from another Mapping; the source becomes empty.
  Mapping(Mapping&& other) noexcept {
    *this = std::move(other);
  }
  /// Move-assign from another Mapping; runs `unmap` on the prior contents first.
  Mapping& operator=(Mapping&& other) noexcept {
    if (this != &other) {
      if (unmap)
        unmap();
      data = other.data;
      size_bytes = other.size_bytes;
      unmap = std::move(other.unmap);
      keepalive = std::move(other.keepalive);
      other.data = nullptr;
      other.size_bytes = 0;
      other.unmap = nullptr;
      other.keepalive.reset();
    }
    return *this;
  }
  /// Destructor; runs `unmap` if set, releasing the mapping.
  ~Mapping() {
    if (unmap)
      unmap();
  }
};

#if defined(SIMA_WITH_OPENCV)
/// Bundles a `Mapping` with a non-owning `cv::Mat` view over the same memory.
/// Lifetime of the cv::Mat is tied to the Mapping's lifetime.
struct CvMatView {
  Mapping mapping; ///< The underlying buffer mapping.
  cv::Mat mat;     ///< OpenCV view of `mapping.data`. Don't outlive the Mapping.
};
#endif

/// One named memory segment within a multi-segment tensor buffer (e.g., separate Y / UV planes).
struct Segment {
  std::string name;           ///< Segment label (e.g., `"Y"`, `"UV"`, `"weights"`).
  std::size_t size_bytes = 0; ///< Size of this segment in bytes.
};

/**
 * @brief Storage handle for a tensor — opaque container for one of four backing memory kinds.
 *
 * `TensorBuffer` is the abstraction over the four `StorageKind`s. The `map_fn` callback
 * unifies the access path: regardless of where the bytes live (CPU heap, GStreamer pool,
 * accelerator scratch), `map(mode)` returns a `Mapping` you can read or write. The `holder`
 * shared_ptr keeps the underlying memory alive for the lifetime of the buffer (and any
 * `Mapping` derived from it).
 *
 * Multi-segment buffers (`sima_segments`) carry several named regions in one allocation —
 * used for composite formats like NV12 (Y + UV) and packed multi-tensor MLA outputs.
 *
 * @ingroup tensors
 */
struct TensorBuffer {
  StorageKind kind = StorageKind::Unknown; ///< How the storage was acquired (CPU-owned, external,
                                           ///< GstSample, device).
  Device device{};                         ///< Where the buffer is accessible.
  std::size_t size_bytes = 0;              ///< Total backing-memory size in bytes.
  std::shared_ptr<void>
      holder; ///< Lifetime guard (shared_ptr that owns/refcounts the underlying memory).
  void* data =
      nullptr; ///< Optional direct pointer (some storage kinds set this; others rely on `map_fn`).
  std::function<Mapping(MapMode)>
      map_fn; ///< Custom map function (set for non-trivial storage kinds).
  std::uint64_t sima_mem_target_flags =
      0; ///< SIMA memory target flags (advanced; for accelerator-aware allocators).
  std::uint64_t sima_mem_flags = 0;   ///< SIMA memory flags (cache, alignment, etc.).
  std::vector<Segment> sima_segments; ///< Named segments for multi-region buffers (composite
                                      ///< formats, packed outputs).

  /**
   * @brief Map the buffer for read/write access; returns a scoped `Mapping`.
   *
   * If the storage has a custom `map_fn`, calls it. Otherwise, returns a Mapping wrapping
   * the bare `data` pointer. Always sets `keepalive` to the buffer's `holder` so the
   * Mapping safely outlives buffer destruction.
   */
  Mapping map(MapMode mode) const {
    Mapping mapping;
    if (map_fn) {
      mapping = map_fn(mode);
    } else {
      mapping.data = data;
      mapping.size_bytes = size_bytes;
    }
    if (!mapping.keepalive) {
      mapping.keepalive = holder;
    }
    return mapping;
  }
};

/// Alias for backward-compatibility. New code prefers `TensorBuffer` directly.
using Storage = TensorBuffer;

/// Allocate a CPU-owned heap buffer of `size_bytes`, initialized to zero.
std::shared_ptr<TensorBuffer> make_cpu_owned_storage(std::size_t size_bytes);
/**
 * @brief Wrap a foreign CPU pointer as a `TensorBuffer` without copying.
 *
 * Lifetime of the underlying memory is tracked via the `holder` shared_ptr — pass a custom
 * deleter or a refcounted handle that keeps the original allocation alive. Set `read_only`
 * to indicate the framework should not write through this storage.
 */
std::shared_ptr<TensorBuffer> make_cpu_external_storage(void* data, std::size_t size_bytes,
                                                        std::shared_ptr<void> holder = {},
                                                        bool read_only = true);

/**
 * @brief One plane of a composite (multi-plane) tensor.
 *
 * Composite tensors (NV12, I420) carry a `planes` vector instead of a single contiguous
 * buffer. Each Plane describes a sub-region: shape, strides, byte offset within the parent
 * storage, and the role it plays (Y, U, V, or interleaved UV).
 * @ingroup tensors
 */
struct Plane {
  PlaneRole role = PlaneRole::Unknown; ///< Role of this plane (Y / U / V / UV / Unknown).
  std::vector<int64_t> shape;          ///< Per-dimension sizes of this plane's pixel grid.
  std::vector<int64_t> strides_bytes;  ///< Per-dimension byte strides within this plane.
  int64_t byte_offset = 0; ///< Offset of this plane's first byte from the parent storage start.
};

/// Non-owning view into NV12 pixel data: Y plane + interleaved UV plane.
struct Nv12View {
  int width = 0;               ///< Image width in pixels.
  int height = 0;              ///< Image height in pixels.
  const uint8_t* y = nullptr;  ///< Pointer to the Y (luminance) plane's first byte.
  int64_t y_stride = 0;        ///< Row stride of the Y plane in bytes.
  const uint8_t* uv = nullptr; ///< Pointer to the interleaved UV plane's first byte.
  int64_t uv_stride = 0;       ///< Row stride of the UV plane in bytes.
};

/// Bundles an NV12 view with the `Mapping` that keeps its underlying buffer alive.
struct Nv12Mapped {
  Mapping mapping; ///< Underlying buffer mapping; keeps `view` pointers valid.
  Nv12View view;   ///< NV12 plane pointers and strides into `mapping.data`.
};

/// Non-owning view into I420 pixel data: separate Y, U, V planes.
struct I420View {
  int width = 0;              ///< Image width in pixels.
  int height = 0;             ///< Image height in pixels.
  const uint8_t* y = nullptr; ///< Pointer to the Y (luminance) plane's first byte.
  int64_t y_stride = 0;       ///< Row stride of the Y plane in bytes.
  const uint8_t* u = nullptr; ///< Pointer to the U (chrominance) plane's first byte.
  int64_t u_stride = 0;       ///< Row stride of the U plane in bytes.
  const uint8_t* v = nullptr; ///< Pointer to the V (chrominance) plane's first byte.
  int64_t v_stride = 0;       ///< Row stride of the V plane in bytes.
};

/// Bundles an I420 view with the `Mapping` that keeps its underlying buffer alive.
struct I420Mapped {
  Mapping mapping; ///< Underlying buffer mapping; keeps `view` pointers valid.
  I420View view;   ///< I420 plane pointers and strides into `mapping.data`.
};

/**
 * @brief Routing metadata that travels with a tensor through multi-output pipelines.
 *
 * Multi-head models produce multiple outputs that need to be matched back to logical
 * tensor names. This struct carries the routing identity: which stage produced it
 * (`stage_key`), what logical output index, where in physical memory, and the user-facing
 * name. Most application code doesn't read this — it's used by the framework's pull
 * machinery to assemble correct `Sample` payloads.
 *
 * `name` and `logical_index` identify an output. `stage_key` names the stage that produced
 * it inside the model package (for example `post_cast_0` or `boxdecode`). On the GStreamer
 * backend it is the stage's element name, which carries a per-process Graph number
 * (`post_cast_0_3`) unless the Graph's creator set `GraphOptions::element_name_suffix`; on
 * the Dataflow backend it carries no number. A prefix or suffix set in `GraphOptions` is part
 * of it on both backends.
 * @ingroup tensors
 */
struct TensorRouteMeta {
  std::string stage_key;            ///< Producing stage's name inside the model package.
  int logical_index = -1;           ///< Logical output index (user-facing).
  int backend_output_index = -1;    ///< Backend output index (per-stage; may differ from logical).
  int route_slot = -1;              ///< Internal route-graph slot ID.
  int physical_index = -1;          ///< Physical output index in the producing stage's contract.
  int memory_index = -1;            ///< Memory selector in the current transport envelope.
  int64_t physical_byte_offset = 0; ///< Byte offset within the physical allocation.
  std::string name;                 ///< Logical (user-facing) name of this output tensor.
  std::string backend_name;         ///< Backend (kernel-side) name of this output.
  std::string segment_name; ///< Memory segment name when packed outputs share an allocation.
};

/**
 * @brief Which clock a `TimePoint` was read from.
 *
 * Different clocks are different domains: compare two `TimePoint`s only when their clocks are
 * equal. `SensorLocal` is a source's own media time or counter (for example `Sample::pts_ns`),
 * never this host's clock.
 * @ingroup tensors
 */
enum class ClockId : std::uint16_t {
  None = 0,        ///< No time: the TimePoint is unset.
  Monotonic = 1,   ///< `CLOCK_MONOTONIC` of this host.
  Tai = 2,         ///< `CLOCK_TAI`, PTP-disciplined when a grandmaster is present.
  SensorLocal = 3, ///< A source's own media time or counter.
};

/// A time in nanoseconds on one clock (`ClockId`); unset when `clock` is `ClockId::None`.
struct TimePoint {
  std::int64_t ns = 0;           ///< Nanoseconds on `clock`.
  ClockId clock = ClockId::None; ///< The clock `ns` was read from.

  /// True iff the time is set.
  constexpr bool valid() const noexcept {
    return clock != ClockId::None;
  }
  friend constexpr bool operator==(const TimePoint&, const TimePoint&) = default;
};

/// Conditions a `Stamp` can carry (a bit set).
enum class StampFlags : std::uint16_t {
  None = 0,
  Discontinuity = 1U << 0U, ///< The stream restarted or skipped before this message.
  Gap = 1U << 1U,           ///< Data is known to be missing before this message.
  EndOfStream = 1U << 2U,   ///< The last message of its stream.
  Degraded = 1U << 3U,      ///< Produced under a degraded condition.
};

/// The union of two flag sets.
constexpr StampFlags operator|(StampFlags a, StampFlags b) noexcept {
  return static_cast<StampFlags>(static_cast<std::uint16_t>(a) | static_cast<std::uint16_t>(b));
}
/// The intersection of two flag sets; compare with `StampFlags::None` to test a flag.
constexpr StampFlags operator&(StampFlags a, StampFlags b) noexcept {
  return static_cast<StampFlags>(static_cast<std::uint16_t>(a) & static_cast<std::uint16_t>(b));
}

/**
 * @brief The context a Tensor carries: which stream, which publication, which frame, when.
 *
 * The runtime writes `seq` and `publish_time` when it publishes a message; the application only
 * proposes `stream_name`, `frame_id`, `source_time` and `flags`, on the Tensor it pushes
 * (`Tensor::with_stamp`). A Tensor that never went through a Run has the default Stamp.
 * @see Tensor::stamp
 * @ingroup tensors
 */
struct Stamp {
  static constexpr std::uint16_t kVersion = 1; ///< The layout version of this struct.

  std::uint32_t stream = 0;   ///< The stream's id within its Run; 0: unassigned. Compare ids
                              ///< only within one Run; `stream_name` identifies a stream anywhere.
  std::string stream_name;    ///< The stream's name (`Sample::stream_id`).
  std::uint64_t seq = 0;      ///< Publication sequence of the input, from 1; 0: not published.
  std::int64_t frame_id = -1; ///< The application's correlation key; -1: unset.
  TimePoint source_time{};    ///< Capture or media time, proposed by the application.
  TimePoint publish_time{};   ///< When the runtime published the message; unset when the
                              ///< runtime records none.
  StampFlags flags = StampFlags::None; ///< Conditions proposed by the application.
  std::uint16_t version = kVersion;    ///< `kVersion` of the producer.
};

/**
 * @brief The media facts of a Tensor that came from a media stream (on the Dataflow backend): a
 * camera's frame, or a model's output computed from one (`TensorMetadata::media`, also named
 * `TensorMetadata::Media`). A field the runtime does not know reads "unknown".
 * @ingroup tensors
 */
struct TensorMedia {
  std::int64_t pts_ns = -1;      ///< Presentation time on the stream's clock; -1: unknown.
  std::int64_t dts_ns = -1;      ///< Decode time on the stream's clock; -1: unknown.
  std::int64_t duration_ns = -1; ///< The frame's duration; -1: unknown.
  /// Wall-clock time of the instant `instant` names (ns since 1970); 0: unknown. A camera on this
  /// board: its realtime clock (CLOCK_REALTIME) at the same instant as `stamp.source_time`. An IP
  /// camera: the sender's wall clock for this frame or unit.
  std::int64_t wall_ns = 0;
  EncodedSpec::Codec codec = EncodedSpec::Codec::UNKNOWN; ///< The stream's codec.
  bool keyframe = false;   ///< Decodable on its own (an encoded unit), or decoded from one.
  bool after_loss = false; ///< The first one after data was lost or dropped.
  bool concealed = false;  ///< The decoder concealed an error in this picture.
  std::int64_t lost = -1; ///< Units or packets lost or dropped since the previous one; -1: unknown.
  int coded_width = 0;    ///< The decoder's picture width; 0: unknown.
  int coded_height = 0;   ///< The decoder's picture height; 0: unknown.
  int crop_left = 0;      ///< Where the visible frame starts in the decoder's picture.
  int crop_top = 0;       ///< Where the visible frame starts in the decoder's picture.
  std::int64_t decode_ns =
      -1; ///< From the unit's push into the decoder to its picture; -1: not measured.
  /// The frame's exposure time, as the camera reported it for this frame; -1: unknown (an IP
  /// camera, or a camera that does not report it).
  std::int64_t exposure_ns = -1;

  /// Which instant of the frame `stamp.source_time` (and `wall_ns`) marks.
  enum class Instant : std::uint8_t {
    Unknown,       ///< Not stated.
    ExposureStart, ///< The start of the frame's exposure.
    /// The end of the sensor frame's arrival on this board, before the ISP (a MIPI camera). The
    /// middle of the exposure is `source_time - readout - exposure_ns / 2`; the readout is a
    /// constant of the sensor's mode, which a camera-IMU calibration gives as its fixed time
    /// offset.
    FrameEnd,
    /// The frame's or unit's arrival on this board, after the camera's own work and transport (a
    /// USB or an IP camera).
    Arrival,
  };
  Instant instant = Instant::Unknown; ///< Which instant `stamp.source_time` marks.
};

/**
 * @brief What a Tensor carries besides its numbers: its Stamp and, from a media stream, the media
 * facts (`Tensor::metadata`).
 *
 * Copied out on request. A Tensor that never went through a Run gives the default value. On the
 * GStreamer backend a pulled Tensor gives its stamp (as `Tensor::stamp`) and an empty `media`. The
 * time to fuse sensors on is `stamp.source_time` (its ClockId names the clock); `media` holds what
 * only a media stream has, on the stream's own clock.
 * @see Tensor::metadata
 * @ingroup tensors
 */
struct TensorMetadata {
  /// Which stream, which publication, which frame, when: the same Stamp as `Tensor::stamp()`.
  Stamp stamp;

  /// For a Tensor that came from a media stream (on the Dataflow backend): `TensorMedia`.
  using Media = TensorMedia;
  /// Empty: the Tensor is not from a media stream (always, on the GStreamer backend).
  std::optional<Media> media;
};

/// Position of a field in a record Tensor (`Tensor::operator[](FieldId)`): `FieldId{0}` is the
/// first field.
struct FieldId {
  std::uint16_t value = 0; ///< The field's position.
};

struct TensorEnvelope;

/**
 * @brief Universal tensor type — a labeled box of numbers that flows between Nodes.
 *
 * A `Tensor` is the framework's fundamental data type. It carries:
 *   - **Storage** — a shared `TensorBuffer` describing where the bytes live and how to access them.
 *   - **Type** — `dtype` (the element type) and `layout` (legacy coarse token).
 *   - **Shape & strides** — `shape[]` (per-dimension sizes), `strides_bytes[]` (per-dimension byte
 * strides).
 *   - **Axis semantics** — `axis_semantics[]` tagging each axis (N/D/H/W/C); the long-term layout
 * vocabulary.
 *   - **Device** — where the tensor logically lives.
 *   - **Semantic** — what the numbers represent (image, audio, tessellated, encoded, quantized,
 * etc.).
 *   - **Planes** — for composite formats (NV12, I420), per-plane sub-region records.
 *   - **Route metadata** — for multi-output models, identifies which output this tensor is.
 *   - **Envelope** — the `Stamp` a Run gave it and, for a record, its named fields (`stamp()`,
 *     `is_record()`, `operator[]`, `fields()`, `leaves()`).
 *
 * A Tensor is a *leaf* (one payload) or a *record* (an ordered set of named fields, each a
 * Tensor, sharing one Stamp). `Tensor::record(fields)` builds a positional record, whose field
 * names are `"0"`, `"1"`, ...
 *
 * Tensors are **shared_ptr-friendly** for storage but **value types** for the metadata. Cheap
 * to copy by value (the storage is reference-counted).
 *
 * @code
 *   sima::Tensor t = sima::Tensor::from_cv_mat(my_image, sima::ImageSpec::PixelFormat::BGR);
 *   auto m = t.storage->map(sima::MapMode::Read);
 *   // ... read m.size_bytes from m.data ...
 * @endcode
 *
 * @see TensorBuffer for the storage abstraction
 * @see Mapping for the access window
 * @see Semantic for the discriminated payload-meaning union
 * @see "Tensors: hiding the memory mess" (§0.10 of the design deep dive)
 * @ingroup tensors
 */
struct Tensor {
  std::shared_ptr<TensorBuffer>
      storage; ///< Shared storage handle (one tensor may have copies pointing at the same storage).
  simaai::neat::TensorDType dtype = simaai::neat::TensorDType::UInt8; ///< Element type.
  simaai::neat::TensorLayout layout =
      simaai::neat::TensorLayout::Unknown; ///< Coarse legacy layout token (transitional; prefer
                                           ///< axis_semantics).
  std::vector<int64_t> shape;              ///< Per-dimension sizes.
  std::vector<int64_t> strides_bytes; ///< Per-dimension strides in bytes (empty = compact row-major
                                      ///< derived from shape+dtype).
  int64_t byte_offset =
      0; ///< Offset from the start of `storage->data` to the first element of this tensor view.
  std::vector<TensorAxisSemantic> axis_semantics; ///< Per-axis role tags (N/D/H/W/C/Unknown).
  Device device{};                                ///< Where the tensor lives.
  Semantic semantic{}; ///< What the numbers represent (image, audio, tess, etc.).
  std::vector<Plane>
      planes; ///< Per-plane sub-region records for composite formats (empty for dense tensors).
  bool read_only = true;   ///< If true, framework refuses mutable `data_ptr<T>()` access.
  TensorRouteMeta route{}; ///< Routing metadata (output identity in multi-output models).
  /// The stamp and, for a record, the fields (`stamp()`, `fields()`); shared and immutable.
  /// Empty for a Tensor that never went through a Run's `pull(timeout)`: `stamp()` is then the
  /// default Stamp.
  std::shared_ptr<const TensorEnvelope> envelope;

  /// The context this Tensor carries; the default Stamp when it has no envelope.
  const Stamp& stamp() const noexcept;
  /// A copy of this Tensor carrying `value` as its stamp (a record keeps its fields, a Tensor from
  /// a media stream its media facts). What a push
  /// reads from it: `stream_name`, `frame_id`, `source_time` and `flags`. On the Dataflow backend
  /// the result carries all four, also behind a Model. The GStreamer backend never keeps the clock
  /// of `source_time` (the result says `ClockId::SensorLocal`) nor the flags. It keeps the
  /// nanoseconds through a Graph of Inputs and Outputs, but behind a Model they may be the
  /// pipeline's own time.
  Tensor with_stamp(Stamp value) const;
  /// What this Tensor carries besides its numbers (a copy): its Stamp and, on the Dataflow
  /// backend, the media facts of the stream it came from. Every copy of the Tensor, its record
  /// fields, `with_stamp` and the device transfers (`cpu()`, `cvu()`, `to()`...) answer the same;
  /// `clone()` and `contiguous()` make new data with the default metadata.
  TensorMetadata metadata() const;

  /// True iff this Tensor is a record (it has fields).
  bool is_record() const noexcept;
  /// The record field named `name`; throws `std::out_of_range` when there is none.
  const Tensor& operator[](std::string_view name) const;
  /// The record field at position `id`; throws `std::out_of_range` when there is none.
  const Tensor& operator[](FieldId id) const;
  /// The record's fields in schema order; empty for a leaf.
  std::span<const Tensor> fields() const noexcept;
  /// The record's field names in schema order; empty for a leaf.
  std::span<const std::string> field_names() const noexcept;
  /// Every leaf, depth first: `{*this}` for a leaf, the fields' leaves for a record.
  std::vector<Tensor> leaves() const;
  /// A positional record of `fields` (names `"0"`, `"1"`, ...); throws `std::invalid_argument`
  /// when `fields` is empty.
  static Tensor record(std::vector<Tensor> fields);

  /// True when an explicit physical tile description requires detessellation.
  /// `is_dense()` continues to mean single-plane, not numerical storage order.
  bool has_tiled_storage() const {
    return semantic.tess && semantic.tess->storage_bytes != 0;
  }

  /// True iff this tensor is single-plane.
  bool is_dense() const {
    return planes.empty();
  }
  /// True iff this tensor carries composite plane records (NV12, I420, …).
  bool is_composite() const {
    return !planes.empty();
  }

  /// True iff per-axis semantic tags have been populated.
  bool has_axis_semantics() const noexcept {
    return !axis_semantics.empty();
  }

  /// True iff `axis_semantics` is empty or matches `shape.size()`.
  bool axis_semantics_match_shape() const noexcept {
    return axis_semantics.empty() || axis_semantics.size() == shape.size();
  }

  /// True iff strides describe a compact row-major layout with no internal padding.
  bool is_contiguous() const {
    if (has_tiled_storage())
      return false;
    if (shape.empty())
      return true;
    if (strides_bytes.empty())
      return true;
    std::size_t elem = dtype_bytes(dtype);
    if (elem == 0)
      return false;
    std::int64_t expected = static_cast<std::int64_t>(elem);
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      if (strides_bytes[static_cast<size_t>(i)] != expected)
        return false;
      expected *= shape[static_cast<size_t>(i)];
    }
    return true;
  }

  /// Return a pointer to the plane with the given role, or `nullptr` if absent.
  const Plane* try_plane(PlaneRole role) const noexcept {
    for (const auto& plane : planes) {
      if (plane.role == role)
        return &plane;
    }
    return nullptr;
  }

  /// True iff a plane with the given role exists.
  bool has_plane(PlaneRole role) const noexcept {
    return try_plane(role) != nullptr;
  }

  /// Return the plane with the given role; throws if absent.
  const Plane& plane(PlaneRole role) const {
    const Plane* found = try_plane(role);
    if (!found)
      throw std::runtime_error("Tensor::plane: plane not found");
    return *found;
  }

  /// Map this tensor for access, retaining its storage/producer loan. The
  /// selected storage mapping applies byte_offset once; its accessible extent
  /// may include trailing backing bytes. Custom mapping callbacks and existing
  /// named-segment view bounds remain authoritative.
  Mapping map(MapMode mode) const;

  /// Convenience: map for read-only access.
  Mapping map_read() const {
    return map(MapMode::Read);
  }
  /// Convenience: map for write-only access.
  Mapping map_write() const {
    return map(MapMode::Write);
  }
  /// Compatibility alias for map(); this does not narrow the mapping to shape.
  Mapping view(MapMode mode = MapMode::Read) const;
  /// Convenience: read-only `view`.
  Mapping view_read() const {
    return view(MapMode::Read);
  }

  /// Typed pointer into the (CPU-resident, dense, contiguous) tensor data; throws on mismatch.
  template <typename T> T* data_ptr() {
    if (read_only) {
      throw std::runtime_error("Tensor::data_ptr: tensor is read-only");
    }
    return const_cast<T*>(const_data_ptr<T>());
  }

  /// Read-only typed pointer into the (CPU-resident, dense, contiguous) tensor data.
  template <typename T> const T* data_ptr() const {
    return const_data_ptr<T>();
  }

  /// Return a contiguous-strided copy of this tensor (no-op if already contiguous).
  Tensor contiguous() const;
  /// Return a deep copy with independently-owned storage.
  Tensor clone() const;
  /// Return this tensor materialized on `target` device, copying if necessary.
  Tensor to(Device target) const;
  /// Return this tensor on the host CPU, copying if necessary.
  Tensor cpu() const;
  /// Return this tensor in DSP-accessible memory, copying if necessary.
  Tensor dsp() const;
  /// @deprecated Use dsp().
  [[deprecated("Use Tensor::dsp(). This method will be removed in a future release.")]]
  Tensor cvu() const;
  /// Return an MLA-accessible tensor. Pass `force=true` to require MLA storage.
  Tensor mla(bool force = false) const;
  /// Return a CPU copy if not already on CPU; otherwise return `*this`.
  Tensor to_cpu_if_needed() const;
  /// Validate internal invariants; on failure writes a message to `*err` (if non-null) and returns
  /// false.
  bool validate(std::string* err) const;

  /// Map this tensor as an NV12 view (Y + UV); returns nullopt if not NV12.
  std::optional<Nv12Mapped> map_nv12_read() const;
  /// Bytes required to hold a tightly-packed NV12 copy of this tensor.
  std::size_t nv12_required_bytes() const;
  /// Copy NV12 pixel data into `dst` (`dst_size` ≥ `nv12_required_bytes()`); returns success.
  bool copy_nv12_contiguous_to(uint8_t* dst, std::size_t dst_size) const;
  /// Return a tightly-packed NV12 byte copy of this tensor's pixel data.
  std::vector<uint8_t> copy_nv12_contiguous() const;

  /// Map this tensor as an I420 view (Y + U + V); returns nullopt if not I420.
  std::optional<I420Mapped> map_i420_read() const;
  /// Bytes required to hold a tightly-packed I420 copy of this tensor.
  std::size_t i420_required_bytes() const;
  /// Copy I420 pixel data into `dst` (`dst_size` ≥ `i420_required_bytes()`); returns success.
  bool copy_i420_contiguous_to(uint8_t* dst, std::size_t dst_size) const;
  /// Return a tightly-packed I420 byte copy of this tensor's pixel data.
  std::vector<uint8_t> copy_i420_contiguous() const;

  /// Bytes required to hold a tightly-packed (no-stride-padding) dense copy.
  std::size_t dense_bytes_tight() const;
  /// Copy dense data into `dst` with tight strides; returns success.
  bool copy_dense_bytes_tight_to(uint8_t* dst, std::size_t dst_size) const;
  /// Return a tightly-packed dense byte copy of this tensor's data.
  std::vector<uint8_t> copy_dense_bytes_tight() const;

  /// Copy this tensor's raw payload bytes into `dst`; returns success.
  bool copy_payload_bytes_to(uint8_t* dst, std::size_t dst_size) const;
  /// Return a copy of this tensor's raw payload bytes.
  std::vector<uint8_t> copy_payload_bytes() const;

  /// Width in pixels (image tensors only).
  int width() const;
  /// Height in pixels (image tensors only).
  int height() const;
  /// Number of color channels (image tensors only).
  int channels() const;
  /// Pixel format if this tensor carries an `ImageSpec`; nullopt otherwise.
  std::optional<ImageSpec::PixelFormat> image_format() const;
  /// True iff this tensor is an NV12-format image.
  bool is_nv12() const;
  /// True iff this tensor is an I420-format image.
  bool is_i420() const;

  /// Human-readable single-line summary (for logs and error messages).
  std::string debug_string() const;

  /// Construct a CPU-owned UTF-8 text tensor.
  static Tensor from_text(std::string_view text);
  /// Decode a UTF-8 text tensor back into a string.
  std::string to_text() const;

#if defined(SIMA_WITH_OPENCV)
  /// Construct a Tensor wrapping a `cv::Mat` as CPU-backed storage.
  /// @deprecated Use the TensorMemory overload. The two-argument overload uses DSP placement.
  ///             Pass TensorMemory::CPU explicitly for CPU placement.
  [[deprecated("Use Tensor::from_cv_mat(mat, fmt, TensorMemory::DSP/CPU/MLA); "
               "Tensor::from_cv_mat(mat, fmt) defaults to DSP placement.")]] static Tensor
  from_cv_mat(const cv::Mat& mat, ImageSpec::PixelFormat fmt, bool read_only);
  /// Construct a Tensor wrapping a `cv::Mat` as a zero-copy CPU view.
  static Tensor from_cv_mat_view(const cv::Mat& mat,
                                 ImageSpec::PixelFormat fmt = ImageSpec::PixelFormat::BGR,
                                 bool read_only = true);
  /// Construct a Tensor from a `cv::Mat` in the requested memory placement.
  static Tensor from_cv_mat(const cv::Mat& mat,
                            ImageSpec::PixelFormat fmt = ImageSpec::PixelFormat::BGR,
                            TensorMemory memory = TensorMemory::DSP);
  /// Construct a Tensor from a `cv::Mat` in the requested memory placement.
  static Tensor from_cv_mat(const cv::Mat& mat, TensorMemory memory);
  /// Map this tensor as a `cv::Mat` view in `desired` format; nullopt if conversion needed.
  std::optional<CvMatView> map_cv_mat_view(ImageSpec::PixelFormat desired) const;
  /// Return a `cv::Mat` deep copy in `desired` format.
  cv::Mat to_cv_mat_copy(ImageSpec::PixelFormat desired) const;
#endif

private:
  template <typename T> const T* const_data_ptr() const {
    if (device.type != DeviceType::CPU) {
      throw std::runtime_error("Tensor::data_ptr: tensor is not on CPU");
    }
    if (!is_dense()) {
      throw std::runtime_error("Tensor::data_ptr: tensor is composite");
    }
    if (has_tiled_storage()) {
      throw std::runtime_error("Tensor::data_ptr: tiled storage requires explicit detessellation");
    }
    if (!is_contiguous()) {
      throw std::runtime_error("Tensor::data_ptr: call cpu().contiguous() first");
    }
    if (!storage || !storage->data) {
      throw std::runtime_error("Tensor::data_ptr: tensor storage is not mappable");
    }
    return reinterpret_cast<const T*>(static_cast<const uint8_t*>(storage->data) + byte_offset);
  }

  static std::size_t dtype_bytes(simaai::neat::TensorDType dtype) {
    switch (dtype) {
    case simaai::neat::TensorDType::UInt8:
    case simaai::neat::TensorDType::Int8:
      return 1;
    case simaai::neat::TensorDType::UInt16:
    case simaai::neat::TensorDType::Int16:
    case simaai::neat::TensorDType::BFloat16:
      return 2;
    case simaai::neat::TensorDType::Int32:
    case simaai::neat::TensorDType::Float32:
      return 4;
    case simaai::neat::TensorDType::Float64:
      return 8;
    }
    return 0;
  }

public:
  static Tensor from_vector(const std::vector<float>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
  static Tensor from_vector(const std::vector<uint8_t>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
  static Tensor from_vector(const std::vector<int8_t>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
  static Tensor from_vector(const std::vector<uint16_t>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
  static Tensor from_vector(const std::vector<int16_t>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
  static Tensor from_vector(const std::vector<int32_t>& data, std::vector<int64_t> shape,
                            TensorMemory memory = TensorMemory::DSP);
};

/**
 * @brief What a Tensor carries besides its payload: its `Stamp`, for a record its fields, and the
 * media facts of a Tensor from a media stream (`Tensor::metadata`).
 *
 * Shared by every copy of the Tensor and immutable once shared. A record's fields are Tensors in
 * schema order, `names` the schema (one unique name per field).
 * @see Tensor::envelope
 * @ingroup tensors
 */
struct TensorEnvelope {
  Stamp stamp;                    ///< The Tensor's context.
  std::vector<Tensor> fields;     ///< A record's fields in schema order; empty for a leaf.
  std::vector<std::string> names; ///< A record's field names, one per field.
  std::optional<TensorMetadata::Media>
      media; ///< The media facts (`Tensor::metadata`); empty: none.
};

} // namespace simaai::neat
