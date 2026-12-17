#include <simaai/runtime/gstreamer/elements.h>
#include "InputStreamUtil.h"

#include "pipeline/GraphOptions.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorTransfer.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/TensorOpenCV.h"
#include "pipeline/TessellatedTensor.h"
#include "nodes/io/Input.h"
#include "pipeline/internal/SimaaiGstCompat.h"
#include "pipeline/internal/SampleTimingGstUtil.h"
#include <simaai/scheduler/client/dma_memory.h>

#include <glib.h>
#include <gst/allocators/gstdmabuf.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <nlohmann/json.hpp>
#include <opencv2/core/mat.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace simaai::neat {
using pipeline_internal::InputMemoryTarget;
using pipeline_internal::legacy_input_memory_target;
using pipeline_internal::upper_copy;
namespace {

size_t tensor_dense_bytes_tight(const simaai::neat::Tensor& input);

size_t dtype_bytes(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
    return 1;
  case TensorDType::Int8:
    return 1;
  case TensorDType::UInt16:
    return 2;
  case TensorDType::Int16:
    return 2;
  case TensorDType::Int32:
    return 4;
  case TensorDType::BFloat16:
    return 2;
  case TensorDType::Float32:
    return 4;
  case TensorDType::Float64:
    return 8;
  }
  return 1;
}

int shape_dim(const std::vector<int64_t>& shape, size_t idx) {
  if (shape.size() <= idx)
    return -1;
  const int64_t v = shape[idx];
  return (v > 0 && v <= std::numeric_limits<int>::max()) ? static_cast<int>(v) : -1;
}

std::string tensor_shape_csv_local(const std::vector<int64_t>& shape) {
  std::ostringstream oss;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i)
      oss << ",";
    oss << shape[i];
  }
  return oss.str();
}

std::vector<int64_t> tensor_shape_from_compat_dims_local(int width, int height, int depth,
                                                         TensorLayout layout) {
  if (width <= 0)
    return {};
  if (height <= 0)
    return {width};
  if (depth <= 0 || layout == TensorLayout::HW)
    return {height, width};
  if (layout == TensorLayout::CHW)
    return {depth, height, width};
  return {height, width, depth};
}

TensorCompatDims tensor_compat_dims_from_shape_local(std::span<const int64_t> shape,
                                                     TensorLayout layout) {
  TensorCompatDims out;
  if (shape.empty())
    return out;

  const auto dim_from_end = [&](size_t from_end) -> int {
    if (shape.size() < from_end)
      return -1;
    const int64_t v = shape[shape.size() - from_end];
    return v > 0 && v <= std::numeric_limits<int>::max() ? static_cast<int>(v) : -1;
  };

  if (layout == TensorLayout::HW) {
    if (shape.size() == 1U) {
      out.height = 1;
      out.width = dim_from_end(1);
      out.depth = (out.width > 0) ? 1 : -1;
      return out;
    }
    out.height = dim_from_end(2);
    out.width = dim_from_end(1);
    out.depth = (out.width > 0 && out.height > 0) ? 1 : -1;
    return out;
  }
  if (layout == TensorLayout::CHW) {
    out.depth = dim_from_end(3);
    out.height = dim_from_end(2);
    out.width = dim_from_end(1);
    return out;
  }
  if (layout == TensorLayout::HWC) {
    out.height = dim_from_end(3);
    out.width = dim_from_end(2);
    out.depth = dim_from_end(1);
    return out;
  }

  if (shape.size() >= 3U) {
    out.height = dim_from_end(3);
    out.width = dim_from_end(2);
    out.depth = dim_from_end(1);
  } else if (shape.size() == 2U) {
    out.height = dim_from_end(2);
    out.width = dim_from_end(1);
    out.depth = 1;
  } else if (shape.size() == 1U) {
    out.height = 1;
    out.width = dim_from_end(1);
    out.depth = 1;
  }
  return out;
}

bool gst_structure_set_int_vector_field_local(GstStructure* s, const char* field,
                                              const std::vector<int>& values) {
  if (!s || !field) {
    return false;
  }
  GValue list = G_VALUE_INIT;
  g_value_init(&list, GST_TYPE_LIST);
  for (const int value : values) {
    GValue item = G_VALUE_INIT;
    g_value_init(&item, G_TYPE_INT);
    g_value_set_int(&item, value);
    gst_value_list_append_value(&list, &item);
    g_value_unset(&item);
  }
  gst_structure_set_value(s, field, &list);
  g_value_unset(&list);
  return true;
}

bool gst_structure_get_int_vector_field_local(const GstStructure* s, const char* field,
                                              std::vector<int>* out) {
  if (!s || !field || !out) {
    return false;
  }
  const GValue* list = gst_structure_get_value(s, field);
  if (!list || !GST_VALUE_HOLDS_LIST(list)) {
    return false;
  }
  out->clear();
  const guint size = gst_value_list_get_size(list);
  out->reserve(size);
  for (guint i = 0; i < size; ++i) {
    const GValue* item = gst_value_list_get_value(list, i);
    if (!item || !G_VALUE_HOLDS_INT(item)) {
      return false;
    }
    out->push_back(g_value_get_int(item));
  }
  return true;
}

bool gst_structure_set_double_vector_field_local(GstStructure* s, const char* field,
                                                 const std::vector<double>& values) {
  if (!s || !field) {
    return false;
  }
  GValue list = G_VALUE_INIT;
  g_value_init(&list, GST_TYPE_LIST);
  for (const double value : values) {
    GValue item = G_VALUE_INIT;
    g_value_init(&item, G_TYPE_DOUBLE);
    g_value_set_double(&item, value);
    gst_value_list_append_value(&list, &item);
    g_value_unset(&item);
  }
  gst_structure_set_value(s, field, &list);
  g_value_unset(&list);
  return true;
}

bool gst_structure_get_double_vector_field_local(const GstStructure* s, const char* field,
                                                 std::vector<double>* out) {
  if (!s || !field || !out) {
    return false;
  }
  const GValue* list = gst_structure_get_value(s, field);
  if (!list || !GST_VALUE_HOLDS_LIST(list)) {
    return false;
  }
  out->clear();
  const guint size = gst_value_list_get_size(list);
  out->reserve(size);
  for (guint i = 0; i < size; ++i) {
    const GValue* item = gst_value_list_get_value(list, i);
    if (!item || !G_VALUE_HOLDS_DOUBLE(item)) {
      return false;
    }
    out->push_back(g_value_get_double(item));
  }
  return true;
}

void gst_structure_remove_preprocess_roi_fields_local(GstStructure* s) {
  if (!s) {
    return;
  }
  static constexpr const char* kFields[] = {
      "preproc_roi_list_enable",
      "preproc_roi_count",
      "preproc_roi_capacity",
      "preproc_valid_batch_count",
      "preproc_roi_batch_indices",
      "preproc_roi_rects",
      "preproc_roi_affines",
      "preproc_roi_input_batch_size",
      "preproc_roi_input_count",
      "preproc_roi_source_width",
      "preproc_roi_source_height",
      "preproc_roi_source_stride_bytes",
      "preproc_roi_pad_value",
      "preproc_roi_dropped_invalid",
      "preproc_roi_dropped_overflow",
      "preproc_roi_enable",
      "preproc_roi_batch_index",
      "preproc_roi_x",
      "preproc_roi_y",
      "preproc_roi_width",
      "preproc_roi_height",
  };
  for (const char* field : kFields) {
    gst_structure_remove_field(s, field);
  }
}

std::optional<std::string> validate_preprocess_roi_list_local(const PreprocessRuntimeMeta& meta) {
  if (!meta.has_roi_list()) {
    return std::nullopt;
  }
  if (meta.roi_input_batch_size < 0) {
    return std::string("invalid preprocess ROI metadata field 'preproc_roi_input_batch_size'");
  }
  if (meta.roi_source_width < 0 || meta.roi_source_height < 0 || meta.roi_source_stride_bytes < 0) {
    return std::string("invalid preprocess ROI metadata source geometry");
  }
  if (meta.roi_capacity < 0 || meta.roi_valid_count < 0 || meta.roi_input_count < 0 ||
      meta.roi_dropped_invalid < 0 || meta.roi_dropped_overflow < 0) {
    return std::string("invalid preprocess ROI metadata counters");
  }
  if (!meta.roi_affines.empty() && meta.roi_affines.size() != meta.rois.size()) {
    return std::string("invalid preprocess ROI metadata field 'preproc_roi_affines'");
  }
  const int input_batch_size = meta.roi_input_batch_size > 0 ? meta.roi_input_batch_size
                               : meta.original_width > 0     ? 1
                                                             : 0;
  for (const auto& roi : meta.rois) {
    if (roi.batch_index < 0) {
      return std::string("invalid preprocess ROI metadata field 'preproc_roi_batch_indices'");
    }
    if (input_batch_size > 0 && roi.batch_index >= input_batch_size) {
      return std::string("invalid preprocess ROI metadata field 'preproc_roi_batch_indices'");
    }
    if (roi.width <= 0 || roi.height <= 0) {
      return std::string("invalid preprocess ROI metadata field 'preproc_roi_rects'");
    }
  }
  return std::nullopt;
}

bool write_preprocess_roi_list_fields_local(GstStructure* s, const PreprocessRuntimeMeta& meta) {
  if (!s) {
    return false;
  }
  const bool has_roi_list = meta.has_roi_list();
  if (!has_roi_list) {
    gst_structure_remove_preprocess_roi_fields_local(s);
    const auto& r = meta.source_rect;
    if (r != std::array<int, 4>{})
      gst_structure_set(s, "preproc_roi_enable", G_TYPE_BOOLEAN, FALSE, "preproc_roi_x", G_TYPE_INT,
                        r[0], "preproc_roi_y", G_TYPE_INT, r[1], "preproc_roi_width", G_TYPE_INT,
                        r[2], "preproc_roi_height", G_TYPE_INT, r[3], nullptr);
    return true;
  }
  if (validate_preprocess_roi_list_local(meta).has_value()) {
    return false;
  }

  std::vector<int> batch_indices;
  std::vector<int> rects;
  std::vector<double> affines;
  batch_indices.reserve(meta.rois.size());
  rects.reserve(meta.rois.size() * 4U);
  affines.reserve(meta.roi_affines.size() * 6U);
  for (const auto& roi : meta.rois) {
    batch_indices.push_back(roi.batch_index);
    rects.push_back(roi.x);
    rects.push_back(roi.y);
    rects.push_back(roi.width);
    rects.push_back(roi.height);
  }
  for (const auto& affine : meta.roi_affines) {
    affines.push_back(affine.m00);
    affines.push_back(affine.m01);
    affines.push_back(affine.m02);
    affines.push_back(affine.m10);
    affines.push_back(affine.m11);
    affines.push_back(affine.m12);
  }

  gst_structure_set(
      s, "preproc_roi_list_enable", G_TYPE_BOOLEAN, TRUE, "preproc_roi_count", G_TYPE_INT,
      static_cast<int>(meta.rois.size()), "preproc_roi_capacity", G_TYPE_INT, meta.roi_capacity,
      "preproc_valid_batch_count", G_TYPE_INT, meta.roi_valid_count, "preproc_roi_input_batch_size",
      G_TYPE_INT, meta.roi_input_batch_size, "preproc_roi_input_count", G_TYPE_INT,
      meta.roi_input_count, "preproc_roi_dropped_invalid", G_TYPE_INT, meta.roi_dropped_invalid,
      "preproc_roi_dropped_overflow", G_TYPE_INT, meta.roi_dropped_overflow,
      "preproc_roi_source_width", G_TYPE_INT, meta.roi_source_width, "preproc_roi_source_height",
      G_TYPE_INT, meta.roi_source_height, "preproc_roi_source_stride_bytes", G_TYPE_INT,
      meta.roi_source_stride_bytes, "preproc_roi_pad_value", G_TYPE_INT, meta.roi_pad_value,
      nullptr);
  if (!gst_structure_set_int_vector_field_local(s, "preproc_roi_batch_indices", batch_indices) ||
      !gst_structure_set_int_vector_field_local(s, "preproc_roi_rects", rects)) {
    return false;
  }
  if (!affines.empty()) {
    if (!gst_structure_set_double_vector_field_local(s, "preproc_roi_affines", affines)) {
      return false;
    }
  } else {
    gst_structure_remove_field(s, "preproc_roi_affines");
  }

  if (meta.rois.size() == 1U) {
    const auto& roi = meta.rois.front();
    gst_structure_set(s, "preproc_roi_enable", G_TYPE_BOOLEAN, TRUE, "preproc_roi_batch_index",
                      G_TYPE_INT, roi.batch_index, "preproc_roi_x", G_TYPE_INT, roi.x,
                      "preproc_roi_y", G_TYPE_INT, roi.y, "preproc_roi_width", G_TYPE_INT,
                      roi.width, "preproc_roi_height", G_TYPE_INT, roi.height, nullptr);
  } else {
    gst_structure_remove_field(s, "preproc_roi_enable");
    gst_structure_remove_field(s, "preproc_roi_batch_index");
    gst_structure_remove_field(s, "preproc_roi_x");
    gst_structure_remove_field(s, "preproc_roi_y");
    gst_structure_remove_field(s, "preproc_roi_width");
    gst_structure_remove_field(s, "preproc_roi_height");
  }
  return true;
}

bool gst_structure_has_preprocess_roi_list_fields_local(const GstStructure* s) {
  return s && (gst_structure_has_field(s, "preproc_roi_list_enable") ||
               gst_structure_has_field(s, "preproc_roi_count") ||
               gst_structure_has_field(s, "preproc_roi_batch_indices") ||
               gst_structure_has_field(s, "preproc_roi_rects"));
}

bool gst_structure_read_preprocess_roi_list_fields_local(const GstStructure* s,
                                                         PreprocessRuntimeMeta* meta) {
  if (!s || !meta) {
    return false;
  }
  gboolean enabled = FALSE;
  const bool has_enable = gst_structure_get_boolean(s, "preproc_roi_list_enable", &enabled) == TRUE;
  if (has_enable && enabled == FALSE) {
    meta->roi_list_enabled = false;
    meta->rois.clear();
    return true;
  }

  int count = 0;
  if (!gst_structure_get_int(s, "preproc_roi_count", &count) || count < 0) {
    return false;
  }
  std::vector<int> batch_indices;
  std::vector<int> rects;
  if (!gst_structure_get_int_vector_field_local(s, "preproc_roi_batch_indices", &batch_indices) ||
      !gst_structure_get_int_vector_field_local(s, "preproc_roi_rects", &rects)) {
    return false;
  }
  if (batch_indices.size() != static_cast<size_t>(count) ||
      rects.size() != static_cast<size_t>(count) * 4U) {
    return false;
  }

  meta->roi_list_enabled = true;
  meta->rois.clear();
  meta->rois.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    PreprocessRoi roi;
    roi.batch_index = batch_indices[static_cast<size_t>(i)];
    const size_t rect_off = static_cast<size_t>(i) * 4U;
    roi.x = rects[rect_off + 0U];
    roi.y = rects[rect_off + 1U];
    roi.width = rects[rect_off + 2U];
    roi.height = rects[rect_off + 3U];
    meta->rois.push_back(roi);
  }
  (void)gst_structure_get_int(s, "preproc_roi_input_batch_size", &meta->roi_input_batch_size);
  const bool has_capacity =
      gst_structure_get_int(s, "preproc_roi_capacity", &meta->roi_capacity) == TRUE;
  const bool has_valid_count =
      gst_structure_get_int(s, "preproc_valid_batch_count", &meta->roi_valid_count) == TRUE;
  const bool has_input_count =
      gst_structure_get_int(s, "preproc_roi_input_count", &meta->roi_input_count) == TRUE;
  (void)gst_structure_get_int(s, "preproc_roi_dropped_invalid", &meta->roi_dropped_invalid);
  (void)gst_structure_get_int(s, "preproc_roi_dropped_overflow", &meta->roi_dropped_overflow);
  (void)gst_structure_get_int(s, "preproc_roi_source_width", &meta->roi_source_width);
  (void)gst_structure_get_int(s, "preproc_roi_source_height", &meta->roi_source_height);
  (void)gst_structure_get_int(s, "preproc_roi_source_stride_bytes", &meta->roi_source_stride_bytes);
  (void)gst_structure_get_int(s, "preproc_roi_pad_value", &meta->roi_pad_value);
  meta->roi_affines.clear();
  if (gst_structure_has_field(s, "preproc_roi_affines")) {
    std::vector<double> affines;
    if (!gst_structure_get_double_vector_field_local(s, "preproc_roi_affines", &affines) ||
        affines.size() != meta->rois.size() * 6U) {
      return false;
    }
    meta->roi_affines.reserve(meta->rois.size());
    for (std::size_t i = 0; i < meta->rois.size(); ++i) {
      const std::size_t off = i * 6U;
      PreprocessAffine affine;
      affine.m00 = affines[off + 0U];
      affine.m01 = affines[off + 1U];
      affine.m02 = affines[off + 2U];
      affine.m10 = affines[off + 3U];
      affine.m11 = affines[off + 4U];
      affine.m12 = affines[off + 5U];
      meta->roi_affines.push_back(affine);
    }
  }
  if (!has_capacity) {
    meta->roi_capacity = count;
  }
  if (!has_valid_count) {
    meta->roi_valid_count = count;
  }
  if (!has_input_count) {
    meta->roi_input_count = count;
  }
  return !validate_preprocess_roi_list_local(*meta).has_value();
}

bool gst_structure_read_legacy_preprocess_roi_fields_local(const GstStructure* s,
                                                           PreprocessRuntimeMeta* meta) {
  gboolean enabled = FALSE;
  if (gst_structure_has_field(s, "preproc_roi_enable") &&
      !gst_structure_get_boolean(s, "preproc_roi_enable", &enabled))
    return false;
  std::array<int, 4> rect{};
  if (!read_preprocess_source_rect(s, rect))
    return false;
  if (!enabled) {
    meta->source_rect = rect;
    return true;
  }
  PreprocessRoi roi{0, rect[0], rect[1], rect[2], rect[3]};
  (void)gst_structure_get_int(s, "preproc_roi_batch_index", &roi.batch_index);
  meta->roi_list_enabled = true;
  meta->rois = {roi};
  meta->roi_capacity = 1;
  meta->roi_valid_count = 1;
  meta->roi_input_count = 1;
  (void)gst_structure_get_int(s, "preproc_roi_source_width", &meta->roi_source_width);
  (void)gst_structure_get_int(s, "preproc_roi_source_height", &meta->roi_source_height);
  (void)gst_structure_get_int(s, "preproc_roi_source_stride_bytes", &meta->roi_source_stride_bytes);
  (void)gst_structure_get_int(s, "preproc_roi_pad_value", &meta->roi_pad_value);
  if (meta->roi_input_batch_size <= 0) {
    meta->roi_input_batch_size = roi.batch_index + 1;
  }
  return !validate_preprocess_roi_list_local(*meta).has_value();
}

// Legacy GstSimaMeta writers: materialise the compact frame header first, then
// edit the GstSimaMeta structure in place (added when missing).
GstStructure* sima_meta_structure_for_legacy_write(GstBuffer* buffer) {
  if (!buffer) {
    return nullptr;
  }
  // A legacy writer is an explicit representation boundary. Never add a
  // second current-frame authority alongside the compact immutable header.
  std::string error;
  const auto* frame = simaai::gst::tensor_buffer_frame_metadata(buffer, &error);
  if (!error.empty()) {
    throw std::runtime_error(error);
  }
  if (frame) {
    if (!gst_buffer_is_writable(buffer)) {
      return nullptr;
    }
    if (!simaai::gst::tensor_buffer_materialize_frame_metadata(buffer, &error)) {
      throw std::runtime_error(error);
    }
  }
  return sima_meta_structure_for_write(buffer, SimaMetaWrite::AddIfMissing);
}

std::optional<std::string> validate_axis_perm_vector_local(const std::vector<int>& perm,
                                                           const char* field) {
  std::vector<int> sorted = perm;
  for (const int axis : sorted) {
    if (axis < 0) {
      return std::string("invalid preprocess metadata field '") + field +
             "' (axis_perm must contain only non-negative indices)";
    }
  }
  std::sort(sorted.begin(), sorted.end());
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
    return std::string("invalid preprocess metadata field '") + field +
           "' (axis_perm must not contain duplicate indices)";
  }
  return std::nullopt;
}

bool sample_uses_single_tensor_envelope_transport(const Sample& sample) {
  const Tensor* tensor = nullptr;
  if (sample.kind == SampleKind::TensorSet) {
    if (sample.tensors.size() != 1U || !sample.fields.empty()) {
      return false;
    }
    tensor = &sample.tensors.front();
  } else if (sample.kind == SampleKind::Tensor) {
    if (!sample.tensor.has_value() || !sample.fields.empty()) {
      return false;
    }
    tensor = &*sample.tensor;
  } else {
    return false;
  }

  const bool runtime_tensor_backing =
      tensor->storage &&
      (tensor->storage->kind == StorageKind::GstSample || !tensor->storage->sima_segments.empty());

  const auto runtime_view_requires_envelope_transport = [&]() {
    if (!runtime_tensor_backing) {
      return false;
    }
    if (tensor->byte_offset != 0 || !tensor->planes.empty()) {
      return true;
    }
    const std::size_t tensor_bytes = tensor_dense_bytes_tight(*tensor);
    if (tensor_bytes == 0U || !tensor->storage) {
      return false;
    }
    int memory_index = tensor->route.memory_index;
    if (memory_index < 0) {
      memory_index = tensor->route.physical_index;
    }
    if (memory_index >= 0 &&
        static_cast<std::size_t>(memory_index) < tensor->storage->sima_segments.size()) {
      const auto& segment = tensor->storage->sima_segments[static_cast<std::size_t>(memory_index)];
      if (segment.size_bytes > 0U && segment.size_bytes != tensor_bytes) {
        return true;
      }
    }
    return tensor->storage->size_bytes > 0U && tensor->storage->size_bytes != tensor_bytes;
  };

  const auto is_plain_dtype_format = [](const std::string& fmt) {
    return fmt == "UINT8" || fmt == "INT8" || fmt == "UINT16" || fmt == "INT16" || fmt == "BF16" ||
           fmt == "BFLOAT16" || fmt == "FP32" || fmt == "FLOAT32" || fmt == "FP64" ||
           fmt == "FLOAT64" || fmt == "INT32" || fmt == "UINT32";
  };
  const auto packed_transport_format = [](const std::string& fmt) {
    const std::string up = upper_copy(fmt);
    return up == "BYTESTREAM" || up == "BYTE_STREAM" || up == "BYTE-STREAM" || up == "RAW_BYTES" ||
           up == "RAW-BYTES" || up == "OPAQUE_BYTES" || up == "OPAQUE-BYTES" || up == "MLA" ||
           up.find("TESS") != std::string::npos;
  };
  const auto caps_transport_format = [&sample]() -> std::string {
    if (sample.caps_string.empty()) {
      return {};
    }
    GstCaps* caps = gst_caps_from_string(sample.caps_string.c_str());
    if (!caps) {
      return {};
    }
    const GstStructure* s = gst_caps_get_structure(caps, 0);
    const char* caps_fmt = s ? gst_structure_get_string(s, "format") : nullptr;
    const std::string out = caps_fmt ? upper_copy(std::string_view(caps_fmt)) : std::string{};
    gst_caps_unref(caps);
    return out;
  };

  std::string fmt = !sample.payload_tag.empty() ? sample.payload_tag : sample.format;
  fmt = upper_copy(fmt);
  if (fmt.empty() && tensor->semantic.tess.has_value()) {
    fmt = upper_copy(tensor->semantic.tess->format);
  }
  const std::string caps_fmt = caps_transport_format();
  const bool raw_video_sample = sample_payload_type(sample) == PayloadType::Image;
  if (raw_video_sample && !tensor->semantic.tess.has_value()) {
    return false;
  }
  if (tensor->semantic.byte_stream.has_value()) {
    return true;
  }
  if ((fmt.empty() || is_plain_dtype_format(fmt)) && packed_transport_format(caps_fmt)) {
    fmt = caps_fmt;
  }
  if (tensor->semantic.tess.has_value()) {
    return true;
  }
  if (runtime_view_requires_envelope_transport()) {
    return true;
  }
  if (fmt.empty()) {
    return false;
  }
  if (!packed_transport_format(fmt) && !packed_transport_format(caps_fmt)) {
    return false;
  }
  return runtime_tensor_backing || packed_transport_format(caps_fmt);
}

bool sample_uses_joined_tensor_envelope_transport(const Sample& sample) {
  if (!sample_has_tensor_list(sample) || sample.tensors.size() <= 1U || !sample.fields.empty()) {
    return false;
  }

  const auto& first = sample.tensors.front();
  if (!first.storage) {
    return false;
  }

  const std::string segment_name =
      !first.route.segment_name.empty() ? first.route.segment_name : first.route.name;
  if (segment_name.empty()) {
    return false;
  }

  std::size_t running_offset = 0U;
  for (const auto& tensor : sample.tensors) {
    if (!tensor.storage || tensor.storage != first.storage) {
      return false;
    }
    const std::string tensor_segment_name =
        !tensor.route.segment_name.empty() ? tensor.route.segment_name : tensor.route.name;
    if (tensor_segment_name != segment_name) {
      return false;
    }
    const std::size_t tensor_bytes = tensor.dense_bytes_tight();
    if (tensor_bytes == 0U || tensor.byte_offset < 0) {
      return false;
    }
    if (static_cast<std::size_t>(tensor.byte_offset) != running_offset) {
      return false;
    }
    running_offset += tensor_bytes;
  }
  return running_offset > 0U;
}

bool sample_is_single_tensor_set_tensor_payload(const Sample& sample) {
  return sample.kind == SampleKind::TensorSet && sample.tensors.size() == 1U &&
         sample.fields.empty() && sample_payload_type(sample) == PayloadType::Tensor;
}

SampleSpec tensor_envelope_spec_from_sample_or_throw(const Sample& sample, const char* where) {
  const std::string tag = where ? where : "SampleSpec";
  const TensorList tensors = tensors_from_sample(sample, false);
  if (tensors.empty()) {
    throw std::invalid_argument(tag + ": tensor envelope transport missing tensor");
  }

  InputOptions first_tensor_opt;
  first_tensor_opt.payload_type = sample_payload_type(sample);
  if (first_tensor_opt.payload_type == PayloadType::Auto) {
    first_tensor_opt.payload_type = PayloadType::Tensor;
  }
  if (!sample.payload_tag.empty()) {
    first_tensor_opt.format = sample.payload_tag;
  } else if (!sample.format.empty()) {
    first_tensor_opt.format = sample.format;
  } else if (tensors.front().semantic.byte_stream.has_value()) {
    first_tensor_opt.format = FormatTag::ByteStream;
  } else if (tensors.size() == 1U && tensors.front().semantic.detection) {
    first_tensor_opt.format = tensors.front().semantic.detection->format;
  }

  SampleSpec spec = describe_tensor_spec_or_throw(tensors.front(), first_tensor_opt, tag.c_str());
  spec.tensor_envelope_transport = true;

  pipeline_internal::TensorBufferView view;
  std::string view_err;
  if (pipeline_internal::tensor_buffer_view_from_sample(sample, &view, &view_err) && view.buffer) {
    spec.required_bytes_actual = static_cast<std::size_t>(gst_buffer_get_size(view.buffer));
  }
  if (spec.required_bytes_actual == 0U) {
    std::unordered_set<int> seen_memory_indices;
    std::size_t total_bytes = 0U;
    for (const auto& tensor : tensors) {
      std::size_t segment_bytes = 0U;
      if (tensor.storage) {
        const int memory_index = (tensor.route.memory_index >= 0) ? tensor.route.memory_index
                                                                  : tensor.route.physical_index;
        if (!seen_memory_indices.insert(memory_index).second) {
          continue;
        }
        segment_bytes = tensor.storage->size_bytes;
        if (memory_index >= 0 &&
            static_cast<std::size_t>(memory_index) < tensor.storage->sima_segments.size() &&
            tensor.storage->sima_segments[static_cast<std::size_t>(memory_index)].size_bytes > 0U) {
          segment_bytes =
              tensor.storage->sima_segments[static_cast<std::size_t>(memory_index)].size_bytes;
        }
      } else {
        // Collapsed packed tensors can be CPU-owned but still represent transport bytes.
        segment_bytes = tensor.dense_bytes_tight();
      }
      if (segment_bytes == 0U) {
        throw std::invalid_argument(tag + ": tensor envelope transport has zero logical bytes");
      }
      total_bytes += segment_bytes;
    }
    spec.required_bytes_actual = total_bytes;
  }
  if (spec.required_bytes_actual == 0U) {
    throw std::invalid_argument(tag + ": tensor envelope transport has zero runtime bytes");
  }
  if (spec.required_bytes_actual > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(tag + ": tensor envelope transport exceeds transport size limit");
  }
  spec.caps_key = capkey_from_spec(spec);
  spec.caps_string = caps_string_from_spec(spec);
  return spec;
}

int limit_for_axis(const InputStreamOptions::ResolvedShapeLimits& limits, char axis) {
  switch (axis) {
  case 'w':
    return limits.max_width;
  case 'h':
    return limits.max_height;
  case 'd':
    return limits.max_depth;
  default:
    return -1;
  }
}

void validate_dim_with_effective_max(const std::string& tag, int value,
                                     const InputStreamOptions::ResolvedShapeLimits& limits,
                                     char axis) {
  const int limit = limit_for_axis(limits, axis);
  if (value <= 0 || limit <= 0 || value <= limit)
    return;

  const char* dimension = axis == 'w' ? "width" : (axis == 'h' ? "height" : "depth");
  throw std::invalid_argument(
      pipeline_internal::shape_limit_exceeded_message(tag, dimension, value, limit) +
      ". Fix: " + pipeline_internal::shape_limit_fix_hint(dimension, value));
}

const char* fmt_from_tensor_image(const simaai::neat::Tensor& input) {
  if (!input.semantic.image.has_value())
    return "";
  switch (input.semantic.image->format) {
  case simaai::neat::ImageSpec::PixelFormat::RGB:
    return "RGB";
  case simaai::neat::ImageSpec::PixelFormat::BGR:
    return "BGR";
  case simaai::neat::ImageSpec::PixelFormat::GRAY8:
    return "GRAY8";
  case simaai::neat::ImageSpec::PixelFormat::NV12:
    return "NV12";
  case simaai::neat::ImageSpec::PixelFormat::YUYV:
    return "YUY2";
  case simaai::neat::ImageSpec::PixelFormat::NV16:
    return "NV16";
  case simaai::neat::ImageSpec::PixelFormat::I420:
    return "I420";
  case simaai::neat::ImageSpec::PixelFormat::UNKNOWN:
    return "";
  }
  return "";
}

const char* fmt_from_dtype(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
    return "UINT8";
  case TensorDType::Int8:
    return "INT8";
  case TensorDType::UInt16:
    return "UINT16";
  case TensorDType::Int16:
    return "INT16";
  case TensorDType::Int32:
    return "INT32";
  case TensorDType::BFloat16:
    return "BF16";
  case TensorDType::Float32:
    return "FP32";
  case TensorDType::Float64:
    return "FP64";
  }
  return "";
}

std::string layout_caps_value(TensorLayout layout) {
  switch (layout) {
  case TensorLayout::HWC:
    return "HWC";
  case TensorLayout::CHW:
    return "CHW";
  case TensorLayout::HW:
    return "HW";
  case TensorLayout::Unknown:
    return {};
  }
  return {};
}

std::string caps_format_value_from_spec(const SampleSpec& spec) {
  return normalize_caps_format_for_media(spec.media_type, spec.format);
}

std::string dtype_caps_value_from_spec(const SampleSpec& spec) {
  const std::string format = caps_format_value_from_spec(spec);
  const std::string fmt_up = upper_copy(format);
  if (!fmt_up.empty()) {
    // Preserve EVXX and explicit dtype tokens when provided by the route/config.
    if (fmt_up.find("EVXX_") == 0 || fmt_up.find("INT") != std::string::npos ||
        fmt_up.find("UINT") != std::string::npos || fmt_up.find("FP") != std::string::npos ||
        fmt_up.find("FLOAT") != std::string::npos || fmt_up.find("BF16") != std::string::npos ||
        fmt_up.find("BFLOAT16") != std::string::npos) {
      return format;
    }
  }
  return fmt_from_dtype(spec.dtype);
}

uint16_t fp32_to_bf16_rne(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

bool tensor_plane_is_tight(const simaai::neat::Plane& plane, TensorDType dtype) {
  if (plane.shape.size() < 2)
    return false;
  if (plane.byte_offset < 0)
    return false;
  const int64_t h = plane.shape[0];
  const int64_t w = plane.shape[1];
  if (h <= 0 || w <= 0)
    return false;
  const size_t elem = dtype_bytes(dtype);
  const int64_t min_stride = static_cast<int64_t>(w * elem);
  const int64_t stride = !plane.strides_bytes.empty() ? plane.strides_bytes[0] : min_stride;
  if (stride < min_stride)
    return false;
  if (plane.strides_bytes.size() > 1 && plane.strides_bytes[1] != static_cast<int64_t>(elem)) {
    return false;
  }
  return true;
}

size_t tensor_plane_bytes_tight(const simaai::neat::Plane& plane, TensorDType dtype) {
  if (plane.shape.size() < 2)
    return 0;
  const int64_t h = plane.shape[0];
  const int64_t w = plane.shape[1];
  if (h <= 0 || w <= 0)
    return 0;
  const size_t elem = dtype_bytes(dtype);
  const int64_t min_stride = static_cast<int64_t>(w * elem);
  const int64_t stride = !plane.strides_bytes.empty() ? plane.strides_bytes[0] : min_stride;
  if (stride < min_stride)
    return 0;
  size_t bytes = 0;
  return pipeline_internal::safe_mul(static_cast<size_t>(stride), static_cast<size_t>(h), &bytes)
             ? bytes
             : 0;
}

size_t tensor_dense_bytes_tight(const simaai::neat::Tensor& input) {
  if (!input.is_dense() || input.shape.empty())
    return 0;
  size_t total = dtype_bytes(input.dtype);
  for (const auto dim : input.shape) {
    if (dim <= 0)
      return 0;
    if (!pipeline_internal::safe_mul(total, static_cast<size_t>(dim), &total))
      return 0;
  }
  return total;
}

int plane_dim(const simaai::neat::Plane& plane, size_t idx) {
  if (plane.shape.size() <= idx)
    return -1;
  const int64_t v = plane.shape[idx];
  return (v > 0 && v <= std::numeric_limits<int>::max()) ? static_cast<int>(v) : -1;
}

PlaneInfo plane_info_from_tight(const simaai::neat::Plane& plane, TensorDType dtype) {
  PlaneInfo info;
  info.role = plane.role;
  info.height = plane_dim(plane, 0);
  info.width = plane_dim(plane, 1);
  const int64_t min_stride =
      static_cast<int64_t>(info.width) * static_cast<int64_t>(dtype_bytes(dtype));
  const int64_t stride = !plane.strides_bytes.empty() ? plane.strides_bytes[0] : min_stride;
  info.stride_bytes = stride;
  info.offset_bytes = plane.byte_offset;
  info.size_bytes = tensor_plane_bytes_tight(plane, dtype);
  return info;
}

void debug_pool_log(const char* msg) {
  if (pipeline_internal::env_bool("SIMA_DEBUG_INPUT_POOL", false)) {
    std::fprintf(stderr, "%s\n", msg);
  }
}

void debug_pool_log_alloc_policy(const InputOptions& opt, bool tensor_media,
                                 const ResolvedInputMemoryPolicy& resolved) {
  if (!pipeline_internal::env_bool("SIMA_DEBUG_INPUT_POOL", false) &&
      !pipeline_internal::env_bool("SIMA_INPUTSTREAM_ALLOC_DEBUG", false)) {
    return;
  }
  std::fprintf(stderr,
               "[DBG] input_alloc_policy target=%s media=%s format=%s source=%s buffer_name=%s\n",
               pipeline_internal::input_memory_target_name(resolved.allocation),
               tensor_media ? "tensor" : "other", opt.format.str().c_str(), resolved.target_source,
               opt.buffer_name.empty() ? "<default>" : opt.buffer_name.c_str());
}

void warn_deprecated_use_simaai_pool_once() {
  static std::once_flag warned;
  std::call_once(warned, []() {
    std::fprintf(stderr, "[WARN] InputOptions::use_simaai_pool is deprecated. "
                         "Leave input allocation to Core in new graphs.\n");
  });
}

bool pool_stats_enabled() {
  return pipeline_internal::env_bool("SIMA_INPUTSTREAM_POOL_DEBUG", false) ||
         pipeline_internal::env_bool("SIMA_DEBUG_INPUT_POOL", false) ||
         pipeline_internal::env_bool("SIMA_INPUTSTREAM_ALLOC_DEBUG", false);
}

int pool_wait_log_ms() {
  return pipeline_internal::env_int("SIMA_INPUTSTREAM_POOL_WAIT_LOG_MS", 5);
}

GQuark pool_qdata_key() {
  static GQuark key = g_quark_from_static_string("sima.input_pool");
  return key;
}

struct PoolStats {
  std::uint64_t acquired_ok = 0;
  std::uint64_t acquired_fail = 0;
  std::uint64_t released = 0;
  std::int64_t inflight = 0;
  std::size_t last_bytes = 0;
};

std::mutex& pool_stats_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<GstBufferPool*, PoolStats>& pool_stats_map() {
  static std::unordered_map<GstBufferPool*, PoolStats> stats;
  return stats;
}

void log_pool_stats(const char* stage, GstBufferPool* pool, const PoolStats& stats,
                    std::size_t bytes, double wait_ms, bool ok) {
  if (!pool_stats_enabled())
    return;
  const int wait_thresh = pool_wait_log_ms();
  if (wait_thresh > 0 && wait_ms < static_cast<double>(wait_thresh) && ok) {
    return;
  }
  std::fprintf(stderr,
               "[POOL] %s pool=%p ok=%d wait_ms=%.3f bytes=%zu inflight=%lld "
               "acq_ok=%llu acq_fail=%llu rel=%llu\n",
               stage ? stage : "pool_event", static_cast<void*>(pool), ok ? 1 : 0, wait_ms, bytes,
               static_cast<long long>(stats.inflight),
               static_cast<unsigned long long>(stats.acquired_ok),
               static_cast<unsigned long long>(stats.acquired_fail),
               static_cast<unsigned long long>(stats.released));
}

} // namespace

ResolvedInputMemoryPolicy resolve_input_memory_policy(const InputOptions& opt,
                                                      InputMemoryTarget target) {
  if (!opt.use_simaai_pool) {
    warn_deprecated_use_simaai_pool_once();
  }
  if (target == InputMemoryTarget::Unspecified)
    target = legacy_input_memory_target(opt);
  if (target != InputMemoryTarget::Unspecified)
    return {target, "policy"};

  const std::string target_override =
      upper_copy(pipeline_internal::env_str("SIMA_INPUTSTREAM_TENSOR_TARGET", ""));
  if (target_override == "EV74")
    return {InputMemoryTarget::Cma, "env"};
  if (target_override == "DMS0")
    return {InputMemoryTarget::Dms0, "env"};

  const std::string media_type_up = upper_copy(resolve_input_media_type(opt));
  const std::string format_up = upper_copy(opt.format.str());
  const bool tensor_media = (media_type_up == "APPLICATION/VND.SIMAAI.TENSOR");
  const bool bf16_tensor = tensor_media && (format_up.find("BF16") != std::string::npos ||
                                            format_up.find("BFLOAT16") != std::string::npos);
  const bool ifm0_hint = upper_copy(opt.buffer_name) == "IFM0";

  return {(bf16_tensor || ifm0_hint) ? InputMemoryTarget::Dms0 : InputMemoryTarget::Cma,
          "heuristic"};
}

std::vector<int64_t> tensor_shape_from_compat_dims(int width, int height, int depth,
                                                   TensorLayout layout) {
  return tensor_shape_from_compat_dims_local(width, height, depth, layout);
}

TensorCompatDims tensor_compat_dims_from_shape(std::span<const int64_t> shape,
                                               TensorLayout layout) {
  return tensor_compat_dims_from_shape_local(shape, layout);
}

void track_input_pool_acquire(GstBufferPool* pool, GstBuffer* buffer, size_t bytes,
                              const char* where, double wait_ms, bool ok) {
  if (!pool || !pool_stats_enabled())
    return;
  PoolStats stats{};
  {
    std::lock_guard<std::mutex> lock(pool_stats_mu());
    auto& entry = pool_stats_map()[pool];
    if (ok) {
      entry.acquired_ok += 1;
      entry.inflight += 1;
    } else {
      entry.acquired_fail += 1;
    }
    entry.last_bytes = bytes;
    stats = entry;
  }
  if (buffer && ok) {
    gst_mini_object_set_qdata(GST_MINI_OBJECT(buffer), pool_qdata_key(), pool, nullptr);
  }
  log_pool_stats(where ? where : "pool_acquire", pool, stats, bytes, wait_ms, ok);
}

void track_input_pool_release(GstBuffer* buffer, const char* where) {
  if (!buffer || !pool_stats_enabled())
    return;
  auto* pool = static_cast<GstBufferPool*>(
      gst_mini_object_get_qdata(GST_MINI_OBJECT(buffer), pool_qdata_key()));
  if (!pool)
    return;
  PoolStats stats{};
  {
    std::lock_guard<std::mutex> lock(pool_stats_mu());
    auto& entry = pool_stats_map()[pool];
    entry.released += 1;
    if (entry.inflight > 0) {
      entry.inflight -= 1;
    }
    stats = entry;
  }
  log_pool_stats(where ? where : "pool_release", pool, stats,
                 static_cast<std::size_t>(gst_buffer_get_size(buffer)), 0.0, true);
}

namespace {

void debug_pool_state(const char* stage, GstBufferPool* pool, const InputOptions& opt,
                      size_t bytes) {
  if (!pipeline_internal::env_bool("SIMA_INPUTSTREAM_ALLOC_DEBUG", false))
    return;
  if (!pool) {
    std::fprintf(stderr, "[DBG] input_pool %s pool=null bytes=%zu min=%d max=%d\n",
                 stage ? stage : "unknown", bytes, opt.pool_min_buffers, opt.pool_max_buffers);
    return;
  }
  GstStructure* config = gst_buffer_pool_get_config(pool);
  guint min_buffers = 0;
  guint max_buffers = 0;
  guint pool_size = 0;
  GstCaps* caps = nullptr;
  if (config) {
    gst_buffer_pool_config_get_params(config, &caps, &pool_size, &min_buffers, &max_buffers);
  }
  std::fprintf(stderr,
               "[DBG] input_pool %s pool=%p active=%d bytes=%zu size=%zu min=%u max=%u opt_min=%d "
               "opt_max=%d\n",
               stage ? stage : "unknown", static_cast<void*>(pool),
               gst_buffer_pool_is_active(pool) ? 1 : 0, bytes, static_cast<size_t>(pool_size),
               min_buffers, max_buffers, opt.pool_min_buffers, opt.pool_max_buffers);
  if (config)
    gst_structure_free(config);
}

void debug_pool_timing(const char* stage, const InputOptions& opt, size_t bytes,
                       const std::chrono::steady_clock::time_point& start, bool ok,
                       bool used_pool) {
  if (!pipeline_internal::env_bool("SIMA_INPUTSTREAM_ALLOC_DEBUG", false))
    return;
  const auto end = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(end - start).count();
  std::fprintf(stderr, "[DBG] input_buffer %s bytes=%zu pool=%s ok=%d min=%d max=%d ms=%.3f\n",
               stage, bytes, used_pool ? "true" : "false", ok ? 1 : 0, opt.pool_min_buffers,
               opt.pool_max_buffers, ms);
}

void free_standard_dmabuf_pool(GstBufferPool* pool) {
  if (!pool)
    return;
  (void)gst_buffer_pool_set_active(pool, FALSE);
  gst_object_unref(pool);
}

} // namespace

namespace {

std::size_t hash_combine(std::size_t seed, std::size_t value) {
  return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

std::size_t hash_string(const std::string& s) {
  return std::hash<std::string>{}(s);
}

bool contains_launch_factory_token(std::string_view pipeline, std::string_view factory) {
  std::size_t position = 0;
  while ((position = pipeline.find(factory, position)) != std::string_view::npos) {
    const auto is_boundary = [](char value) {
      return std::isspace(static_cast<unsigned char>(value)) != 0 || value == '!' || value == '(' ||
             value == ')';
    };
    const std::size_t after = position + factory.size();
    const bool starts_token = position == 0 || is_boundary(pipeline[position - 1]);
    const bool ends_token = after == pipeline.size() || is_boundary(pipeline[after]);
    if (starts_token && ends_token) {
      return true;
    }
    position = after;
  }
  return false;
}

} // namespace

pipeline_internal::InputStreamTeardownPolicy
inputstream_pipeline_teardown_policy(std::string_view pipeline) {
  if (contains_launch_factory_token(pipeline, "neatprocessmla") ||
      contains_launch_factory_token(pipeline, "neatkernelrunner") ||
      contains_launch_factory_token(pipeline, "neatprocesscvu") ||
      contains_launch_factory_token(pipeline, "neatdecoder") ||
      contains_launch_factory_token(pipeline, "neatencoder")) {
    return pipeline_internal::InputStreamTeardownPolicy::MustReachNull;
  }
  return pipeline_internal::InputStreamTeardownPolicy::Deferred;
}

CapKey capkey_from_spec(const SampleSpec& spec) {
  CapKey key;
  key.kind = spec.kind;
  if (spec.kind == SampleMediaKind::RawVideo) {
    key.media_type = spec.media_type;
    key.format = spec.format;
    key.width = spec.width;
    key.height = spec.height;
    key.fps_n = spec.fps_n;
    key.fps_d = spec.fps_d;
    if (spec.video) {
      key.video = spec.video;
      // GStreamer defines omitted interlace mode and pixel aspect ratio as
      // progressive and 1/1. Explicitly spelling those defaults is not a caps
      // change. Color and chroma siting remain unspecified until supplied.
      if (key.video->interlace_mode.empty())
        key.video->interlace_mode = "progressive";
      if (key.video->par_n == 0) {
        key.video->par_n = 1;
        key.video->par_d = 1;
      }
      // A key that only spells those defaults equals one with no interpretation.
      if (key.video->colorimetry.empty() && key.video->chroma_site.empty() &&
          key.video->interlace_mode == "progressive" && key.video->par_n == 1 &&
          key.video->par_d == 1)
        key.video.reset();
    }
  } else if (spec.kind == SampleMediaKind::Tensor) {
    key.dtype = spec.dtype;
    key.layout = spec.layout;
    key.shape = spec.shape;
    key.tensor_envelope_transport = spec.tensor_envelope_transport;
  } else if (spec.kind == SampleMediaKind::Encoded) {
    key.caps_hash = hash_string(spec.caps_string);
  }
  return key;
}

namespace {
void apply_video_interpretation(GstCaps* caps, const RawVideoInterpretation& video) {
  if (!video.colorimetry.empty())
    gst_caps_set_simple(caps, "colorimetry", G_TYPE_STRING, video.colorimetry.c_str(), nullptr);
  if (!video.chroma_site.empty())
    gst_caps_set_simple(caps, "chroma-site", G_TYPE_STRING, video.chroma_site.c_str(), nullptr);
  if (!video.interlace_mode.empty())
    gst_caps_set_simple(caps, "interlace-mode", G_TYPE_STRING, video.interlace_mode.c_str(),
                        nullptr);
  if (video.par_n > 0 && video.par_d > 0)
    gst_caps_set_simple(caps, "pixel-aspect-ratio", GST_TYPE_FRACTION, video.par_n, video.par_d,
                        nullptr);
}
void read_video_interpretation(SampleSpec& spec, const GstCaps* caps) {
  if (!caps || !gst_caps_is_fixed(caps))
    throw std::invalid_argument("Raw video interpretation requires fixed caps");
  const auto* structure = gst_caps_get_structure(caps, 0);
  if (!gst_structure_has_name(structure, "video/x-raw"))
    throw std::invalid_argument("Raw video interpretation requires video/x-raw caps");
  const auto read = [&](const char* field, std::string& value) {
    if (!gst_structure_has_field(structure, field))
      return;
    const auto* text = gst_structure_get_string(structure, field);
    if (!text || !*text)
      throw std::invalid_argument(std::string("Invalid raw video ") + field);
    value = text;
  };
  auto& video = spec.video ? *spec.video : spec.video.emplace();
  read("colorimetry", video.colorimetry);
  read("chroma-site", video.chroma_site);
  read("interlace-mode", video.interlace_mode);
  if (gst_structure_has_field(structure, "pixel-aspect-ratio") &&
      (!gst_structure_get_fraction(structure, "pixel-aspect-ratio", &video.par_n, &video.par_d) ||
       video.par_n <= 0 || video.par_d <= 0))
    throw std::invalid_argument("Invalid raw video pixel-aspect-ratio");
}
void read_tensor_video_interpretation(SampleSpec& spec, const Tensor& input) {
  if (spec.kind != SampleMediaKind::RawVideo)
    return;
  GstVideoColorimetry colorimetry{};
  if (input.semantic.image && !input.semantic.image->color_space.empty() &&
      gst_video_colorimetry_from_string(&colorimetry, input.semantic.image->color_space.c_str()))
    spec.video.emplace().colorimetry = input.semantic.image->color_space;
  if (input.storage && input.storage->kind == StorageKind::GstSample && input.storage->holder) {
    auto* sample = static_cast<GstSample*>(input.storage->holder.get());
    if (const auto* caps = gst_sample_get_caps(sample))
      read_video_interpretation(spec, caps);
  }
}
} // namespace

std::string caps_string_from_spec(const SampleSpec& spec) {
  if (spec.kind == SampleMediaKind::Encoded) {
    if (spec.caps_string.empty()) {
      throw std::runtime_error("SampleSpec: missing caps_string for encoded payload");
    }
    return spec.caps_string;
  }

  if (spec.media_type == "video/x-raw") {
    if (spec.format.empty() || spec.width <= 0 || spec.height <= 0) {
      throw std::runtime_error("SampleSpec: missing raw video caps fields");
    }
    std::ostringstream oss;
    oss << "video/x-raw,format=" << spec.format << ",width=" << spec.width
        << ",height=" << spec.height;
    if (spec.fps_n > 0) {
      if (spec.fps_d <= 0) {
        throw std::runtime_error("SampleSpec: invalid framerate denominator");
      }
      oss << ",framerate=" << spec.fps_n << "/" << spec.fps_d;
    }
    if (!spec.video)
      return oss.str();
    const auto append = [&](const char* field, const std::string& value) {
      if (value.empty())
        return;
      // Use GStreamer's string escaping without constructing/parsing a caps
      // object on every frame. The object cache uses the same interpretation.
      GValue text = G_VALUE_INIT;
      g_value_init(&text, G_TYPE_STRING);
      g_value_set_static_string(&text, value.c_str());
      gchar* escaped = gst_value_serialize(&text);
      oss << ',' << field << "=(string)" << escaped;
      g_free(escaped);
      g_value_unset(&text);
    };
    append("colorimetry", spec.video->colorimetry);
    append("chroma-site", spec.video->chroma_site);
    append("interlace-mode", spec.video->interlace_mode);
    if (spec.video->par_n > 0 && spec.video->par_d > 0)
      oss << ",pixel-aspect-ratio=" << spec.video->par_n << '/' << spec.video->par_d;
    return oss.str();
  }

  if (spec.media_type == "application/vnd.simaai.tensor") {
    const std::vector<int64_t>& tensor_shape = spec.shape;
    if (spec.format.empty() || tensor_shape.empty()) {
      throw std::runtime_error("SampleSpec: missing tensor caps fields");
    }
    const std::string caps_format = caps_format_value_from_spec(spec);
    std::ostringstream oss;
    oss << "application/vnd.simaai.tensor,format=" << caps_format;
    if (spec.tensor_envelope_transport) {
      oss << ",representation=(string)tensor-set,storage=(string)tensorbuffer";
    }
    oss << ",rank=" << tensor_shape.size();
    for (size_t i = 0; i < tensor_shape.size(); ++i) {
      oss << ",dim" << i << "=" << tensor_shape[i];
    }
    const std::string shape_csv = tensor_shape_csv_local(tensor_shape);
    if (!shape_csv.empty()) {
      // Keep the legacy rank/dimN fields and the canonical shape field in
      // lockstep.  ProcessCVU's fixed sink caps carry both representations;
      // omitting shape here makes otherwise identical fixed caps fail
      // GStreamer's accept-caps check.
      oss << ",shape=(string)\"" << shape_csv << "\"";
    }
    const std::string dtype = dtype_caps_value_from_spec(spec);
    if (!dtype.empty()) {
      oss << ",dtype=" << dtype;
    }
    return oss.str();
  }

  throw std::runtime_error("SampleSpec: unsupported media_type for caps");
}

std::string CapKey::to_string() const {
  std::ostringstream oss;
  switch (kind) {
  case SampleMediaKind::RawVideo:
    oss << "raw{media_type=" << media_type << ",format=" << format << ",width=" << width
        << ",height=" << height << ",fps=" << fps_n << "/" << fps_d << "}";
    break;
  case SampleMediaKind::Tensor:
    oss << "tensor{dtype=" << static_cast<int>(dtype) << ",layout=" << static_cast<int>(layout)
        << ",shape=[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i)
        oss << ",";
      oss << shape[i];
    }
    oss << "],envelope=" << (tensor_envelope_transport ? 1 : 0) << "}";
    break;
  case SampleMediaKind::Encoded:
    oss << "encoded{caps_hash=" << caps_hash << "}";
    break;
  }
  return oss.str();
}

std::size_t CapKeyHash::operator()(const CapKey& key) const {
  std::size_t seed = 0;
  seed = hash_combine(seed, std::hash<int>{}(static_cast<int>(key.kind)));
  switch (key.kind) {
  case SampleMediaKind::RawVideo:
    seed = hash_combine(seed, hash_string(key.media_type));
    seed = hash_combine(seed, hash_string(key.format));
    seed = hash_combine(seed, std::hash<int>{}(key.width));
    seed = hash_combine(seed, std::hash<int>{}(key.height));
    seed = hash_combine(seed, std::hash<int>{}(key.fps_n));
    seed = hash_combine(seed, std::hash<int>{}(key.fps_d));
    if (!key.video)
      break;
    seed = hash_combine(seed, hash_string(key.video->colorimetry));
    seed = hash_combine(seed, hash_string(key.video->chroma_site));
    seed = hash_combine(seed, hash_string(key.video->interlace_mode));
    seed = hash_combine(seed, std::hash<int>{}(key.video->par_n));
    seed = hash_combine(seed, std::hash<int>{}(key.video->par_d));
    break;
  case SampleMediaKind::Tensor:
    seed = hash_combine(seed, std::hash<int>{}(static_cast<int>(key.dtype)));
    for (const auto& dim : key.shape) {
      seed = hash_combine(seed, std::hash<std::int64_t>{}(dim));
    }
    seed = hash_combine(seed, std::hash<bool>{}(key.tensor_envelope_transport));
    break;
  case SampleMediaKind::Encoded:
    seed = hash_combine(seed, key.caps_hash);
    break;
  }
  return seed;
}

namespace {
// Check metadata-only access bounds, including non-contiguous views. The later
// custom mapping/provider check remains authoritative for its actual extent.
void validate_declared_tensor_storage(const Tensor& input, const char* where) {
  const auto fail = [&](const char* detail) {
    throw std::invalid_argument(std::string(where) + ": " + detail);
  };
  if (!input.storage)
    fail("tensor missing storage");
  if (input.byte_offset < 0)
    fail("negative tensor byte offset");
  const auto check_extent = [&](std::size_t offset, std::size_t bytes) {
    std::size_t end = 0;
    if (!bytes || !pipeline_internal::safe_add(offset, bytes, &end))
      fail("tensor extent is empty or overflows");
    if (input.storage->size_bytes && end > input.storage->size_bytes)
      fail("storage too small for tensor input");
  };
  if (input.planes.empty()) {
    const auto dense = tensor_dense_bytes_tight(input);
    if (!dense)
      fail("tensor shape is empty, nonpositive or overflows");
    std::size_t span = dtype_bytes(input.dtype);
    if (input.strides_bytes.empty()) {
      span = dense;
    } else {
      if (input.strides_bytes.size() != input.shape.size())
        fail("tensor stride rank mismatch");
      for (std::size_t axis = 0; axis < input.shape.size(); ++axis) {
        if (input.strides_bytes[axis] <= 0)
          fail("tensor strides must be positive");
        std::size_t term = 0;
        if (!pipeline_internal::safe_mul(std::size_t(input.shape[axis] - 1),
                                         std::size_t(input.strides_bytes[axis]), &term) ||
            !pipeline_internal::safe_add(span, term, &span))
          fail("strided tensor extent overflows");
      }
    }
    check_extent(std::size_t(input.byte_offset), span);
  } else {
    if (input.byte_offset != 0)
      fail("composite tensor must have byte_offset == 0");
    for (const auto& plane : input.planes) {
      if (plane.byte_offset < 0)
        fail("negative plane byte offset");
      check_extent(std::size_t(plane.byte_offset),
                   pipeline_internal::plane_span_bytes_checked(plane.shape, plane.strides_bytes,
                                                               dtype_bytes(input.dtype)));
    }
  }
}
} // namespace

InputGeometry describe_tensor_geometry_or_throw(const simaai::neat::Tensor& input,
                                                const InputOptions& opt, const char* where) {
  const char* tag = where ? where : "derive_tensor_spec";
  if (!input.storage) {
    throw std::invalid_argument(std::string(tag) + ": simaai::neat::Tensor missing storage");
  }
  validate_declared_tensor_storage(input, tag);
  if (input.device.type != simaai::neat::DeviceType::CPU &&
      input.storage->kind != simaai::neat::StorageKind::GstSample) {
    throw std::invalid_argument(std::string(tag) +
                                ": non-CPU tensors must be backed by GstSample storage");
  }
  if (input.semantic.encoded.has_value()) {
    throw std::invalid_argument(std::string(tag) + ": encoded tensors require Sample caps_string");
  }

  if (input.byte_offset < 0)
    throw std::invalid_argument(std::string(tag) + ": negative tensor byte offset");
  InputGeometry spec;
  spec.dtype = input.dtype;
  spec.layout = input.layout;
  spec.shape = input.shape;

  std::string_view media = opt.payload_type == PayloadType::Image ? "video/x-raw"
                           : opt.payload_type == PayloadType::Tensor
                               ? "application/vnd.simaai.tensor"
                           : opt.payload_type == PayloadType::Encoded ? "encoded"
                                                                      : "";
  if (media.empty()) {
    media = input.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  }
  spec.media_type = media;

  if (spec.media_type == "video/x-raw") {
    spec.kind = SampleMediaKind::RawVideo;

    std::string_view fmt = format_tag_name(opt.format.tag);
    std::string_view semantic_fmt = fmt_from_tensor_image(input);
    if (fmt.empty())
      fmt = semantic_fmt;
    if (fmt == "GRAY")
      fmt = "GRAY8";
    if (fmt == "YUYV")
      fmt = "YUY2";
    if (fmt.empty()) {
      throw std::invalid_argument(std::string(tag) +
                                  ": simaai::neat::Tensor video input missing format");
    }
    if (fmt != "RGB" && fmt != "BGR" && fmt != "GRAY8" && fmt != "NV12" && fmt != "NV16" &&
        fmt != "I420" && fmt != "YUY2") {
      throw std::invalid_argument(std::string(tag) +
                                  ": unsupported video format: " + std::string(fmt));
    }
    if (input.dtype != TensorDType::UInt8) {
      throw std::invalid_argument(std::string(tag) +
                                  ": simaai::neat::Tensor video input must be UInt8");
    }
    if (!input.semantic.image.has_value()) {
      if (opt.format.empty()) {
        throw std::invalid_argument(std::string(tag) +
                                    ": simaai::neat::Tensor video input missing ImageSpec and "
                                    "InputOptions.format");
      }
    } else if (!semantic_fmt.empty() && semantic_fmt != fmt) {
      throw std::invalid_argument(std::string(tag) +
                                  ": simaai::neat::Tensor image format mismatch");
    }

    int packed_batch = 1;
    int packed_h_index = 0;
    int packed_w_index = 1;
    int packed_c_index = 2;
    const bool packed_video_has_batch = input.shape.size() == 4U;
    if (packed_video_has_batch && fmt != "NV12" && fmt != "NV16" && fmt != "I420") {
      const bool has_nhwc_axis_semantics = input.axis_semantics.size() == 4U &&
                                           input.axis_semantics[0] == TensorAxisSemantic::N &&
                                           input.axis_semantics[1] == TensorAxisSemantic::H &&
                                           input.axis_semantics[2] == TensorAxisSemantic::W &&
                                           input.axis_semantics[3] == TensorAxisSemantic::C;
      if (input.layout != TensorLayout::HWC && !has_nhwc_axis_semantics) {
        throw std::invalid_argument(std::string(tag) +
                                    ": batched packed video must use HWC layout or N/H/W/C axis "
                                    "semantics");
      }
      packed_batch = shape_dim(input.shape, 0);
      packed_h_index = 1;
      packed_w_index = 2;
      packed_c_index = 3;
      if (packed_batch <= 0) {
        throw std::invalid_argument(std::string(tag) +
                                    ": batched packed video has invalid batch dimension");
      }
    }

    int h = shape_dim(input.shape, static_cast<size_t>(packed_h_index));
    int w = shape_dim(input.shape, static_cast<size_t>(packed_w_index));

    if (fmt == "YUY2") {
      if (input.is_composite() || input.layout != TensorLayout::HWC || input.shape.size() != 3 ||
          input.shape[2] != 2 || h <= 0 || w <= 0 || (w & 1))
        throw std::invalid_argument(std::string(tag) + ": YUYV requires even-width packed HWC2");
      const std::size_t row = std::size_t(w) * 2;
      const auto stride = input.strides_bytes.empty() ? std::int64_t(row) : input.strides_bytes[0];
      if (stride < std::int64_t(row) || stride > std::numeric_limits<gint>::max() ||
          (!input.strides_bytes.empty() &&
           (input.strides_bytes.size() != 3 || input.strides_bytes[1] != 2 ||
            input.strides_bytes[2] != 1)))
        throw std::invalid_argument(std::string(tag) + ": invalid YUYV packed strides");
      std::size_t span = 0, end = 0;
      if (!pipeline_internal::safe_mul(std::size_t(stride), std::size_t(h - 1), &span) ||
          !pipeline_internal::safe_add(span, row, &span) ||
          !pipeline_internal::safe_add(std::size_t(input.byte_offset), span, &end) ||
          (input.storage && input.storage->size_bytes && end > input.storage->size_bytes))
        throw std::invalid_argument(std::string(tag) + ": YUYV active extent exceeds storage");
      spec.width = w;
      spec.height = h;
      spec.depth = 2;
      spec.planes.push_back({PlaneRole::Unknown, w, h, stride, input.byte_offset, span});
      // Retain the original GstBuffer view, including its allocation tail. A
      // frame need not contain the last row's inactive padding.
      spec.required_bytes_actual = input.storage && input.storage->kind == StorageKind::GstSample
                                       ? input.storage->size_bytes
                                       : end;
    } else if (fmt == "NV12" || fmt == "NV16" || fmt == "I420") {
      if (input.byte_offset != 0) {
        throw std::invalid_argument(std::string(tag) +
                                    ": composite tensor must have byte_offset == 0");
      }
      if (((fmt == "NV12" || fmt == "NV16") && input.planes.size() != 2) ||
          (fmt == "I420" && input.planes.size() != 3)) {
        throw std::invalid_argument(std::string(tag) + ": invalid plane count for format");
      }
      const simaai::neat::Plane* y = input.try_plane(simaai::neat::PlaneRole::Y);
      if (!y) {
        throw std::invalid_argument(std::string(tag) + ": missing Y plane");
      }
      if (!tensor_plane_is_tight(*y, input.dtype)) {
        throw std::invalid_argument(std::string(tag) + ": Y plane is not tightly packed");
      }
      const int y_h = plane_dim(*y, 0);
      const int y_w = plane_dim(*y, 1);
      if (y_h <= 0 || y_w <= 0) {
        throw std::invalid_argument(std::string(tag) + ": Y plane missing width/height");
      }
      if (h > 0 && h != y_h) {
        throw std::invalid_argument(std::string(tag) + ": height does not match Y plane");
      }
      if (w > 0 && w != y_w) {
        throw std::invalid_argument(std::string(tag) + ": width does not match Y plane");
      }
      h = y_h;
      w = y_w;
      if ((w % 2) != 0 || (fmt != "NV16" && (h % 2) != 0)) {
        throw std::invalid_argument(
            std::string(tag) + ": NV12/I420 require even width/height; NV16 requires even width");
      }

      spec.planes.clear();
      size_t max_end = 0;
      auto add_plane = [&](const simaai::neat::Plane& plane, const char* label) {
        if (!tensor_plane_is_tight(plane, input.dtype)) {
          throw std::invalid_argument(std::string(tag) + ": " + std::string(label) +
                                      " plane stride is invalid");
        }
        PlaneInfo info = plane_info_from_tight(plane, input.dtype);
        if (info.size_bytes == 0) {
          throw std::invalid_argument(std::string(tag) + ": " + std::string(label) +
                                      " plane has invalid size");
        }
        spec.planes.push_back(info);
        size_t end = 0;
        if (!pipeline_internal::safe_add(static_cast<size_t>(info.offset_bytes), info.size_bytes,
                                         &end))
          throw std::invalid_argument(std::string(tag) + ": plane extent overflows");
        if (end > max_end)
          max_end = end;
      };

      add_plane(*y, "Y");

      if (fmt == "NV12" || fmt == "NV16") {
        const simaai::neat::Plane* uv = input.try_plane(simaai::neat::PlaneRole::UV);
        if (!uv) {
          throw std::invalid_argument(std::string(tag) + ": missing UV plane");
        }
        const int uv_h = plane_dim(*uv, 0);
        const int uv_w = plane_dim(*uv, 1);
        if (uv_h != (fmt == "NV16" ? h : h / 2) || uv_w != w) {
          throw std::invalid_argument(std::string(tag) + ": UV plane shape mismatch");
        }
        add_plane(*uv, "UV");
      } else {
        const simaai::neat::Plane* u = input.try_plane(simaai::neat::PlaneRole::U);
        const simaai::neat::Plane* v = input.try_plane(simaai::neat::PlaneRole::V);
        if (!u || !v) {
          throw std::invalid_argument(std::string(tag) + ": missing U/V planes");
        }
        const int u_h = plane_dim(*u, 0);
        const int u_w = plane_dim(*u, 1);
        const int v_h = plane_dim(*v, 0);
        const int v_w = plane_dim(*v, 1);
        if (u_h != h / 2 || v_h != h / 2 || u_w != w / 2 || v_w != w / 2) {
          throw std::invalid_argument(std::string(tag) + ": U/V plane shape mismatch");
        }
        add_plane(*u, "U");
        add_plane(*v, "V");
      }

      spec.width = w;
      spec.height = h;
      spec.depth = -1;
      spec.required_bytes_actual = max_end;
      if (input.storage && input.storage->kind == StorageKind::GstSample &&
          input.storage->size_bytes > spec.required_bytes_actual) {
        /*
         * GstVideoMeta describes visible rows through per-plane shape/stride/offset, but decoder
         * buffers can include padded plane tails (for example 720p NV12 commonly uses a 768-line
         * physical luma plane).  Preserve the GstBuffer's logical transport span so re-wrapping a
         * zero-copy decoded frame across Branch/Combine does not shrink the view and force
         * downstream preproc to rediscover the physical frame stride from a packed parent buffer.
         */
        spec.required_bytes_actual = input.storage->size_bytes;
      }
    } else {
      if (input.is_composite()) {
        throw std::invalid_argument(std::string(tag) + ": packed video must not use planes");
      }
      if (input.byte_offset != 0) {
        throw std::invalid_argument(std::string(tag) + ": packed video must have byte_offset == 0");
      }
      if (h <= 0 || w <= 0) {
        throw std::invalid_argument(std::string(tag) + ": video input missing width/height");
      }
      const int expected_depth = (fmt == "GRAY8") ? 1 : 3;
      const int shape_d = shape_dim(input.shape, static_cast<size_t>(packed_c_index));
      if ((fmt == "RGB" || fmt == "BGR") && shape_d <= 0) {
        throw std::invalid_argument(std::string(tag) + ": video depth is required for RGB/BGR");
      }
      if (shape_d > 0 && shape_d != expected_depth) {
        throw std::invalid_argument(std::string(tag) + ": video depth does not match format");
      }
      spec.width = w;
      spec.height = h;
      spec.depth = expected_depth;
      spec.planes.clear();
      PlaneInfo plane;
      plane.role = simaai::neat::PlaneRole::Unknown;
      plane.width = w;
      plane.height = h;
      const int64_t expected_stride =
          static_cast<int64_t>(w) * static_cast<int64_t>(expected_depth);
      const int64_t stride = !input.strides_bytes.empty()
                                 ? input.strides_bytes[static_cast<size_t>(packed_h_index)]
                                 : expected_stride;
      if (stride < expected_stride) {
        throw std::invalid_argument(std::string(tag) + ": packed video stride too small");
      }
      if (input.strides_bytes.size() > 1 &&
          input.strides_bytes.back() != static_cast<int64_t>(dtype_bytes(input.dtype))) {
        throw std::invalid_argument(std::string(tag) + ": packed video element stride mismatch");
      }
      if (packed_video_has_batch) {
        const int64_t expected_frame_stride = expected_stride * static_cast<int64_t>(h);
        if (input.strides_bytes.empty()) {
          // Empty strides denote compact row-major storage.
        } else if (input.strides_bytes.size() != 4U ||
                   input.strides_bytes[0] != expected_frame_stride ||
                   input.strides_bytes[1] != expected_stride ||
                   input.strides_bytes[2] != static_cast<int64_t>(expected_depth) ||
                   input.strides_bytes[3] != static_cast<int64_t>(dtype_bytes(input.dtype))) {
          throw std::invalid_argument(std::string(tag) +
                                      ": batched packed video must be tightly contiguous NHWC");
        }
      }
      plane.stride_bytes = stride;
      plane.offset_bytes = input.byte_offset;
      size_t frame_bytes = 0;
      if (!pipeline_internal::safe_mul(static_cast<size_t>(stride), static_cast<size_t>(h),
                                       &frame_bytes))
        throw std::invalid_argument(std::string(tag) + ": video extent overflows");
      if (packed_batch > 0 &&
          frame_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(packed_batch)) {
        throw std::invalid_argument(std::string(tag) + ": batched packed video byte size overflow");
      }
      const size_t bytes = frame_bytes * static_cast<size_t>(packed_batch);
      if (frame_bytes == 0 || bytes == 0) {
        throw std::invalid_argument(std::string(tag) + ": video input has invalid byte size");
      }
      plane.size_bytes = frame_bytes;
      spec.planes.push_back(plane);
      spec.required_bytes_actual = bytes;
    }

    if (fmt != "YUY2" && input.storage && input.storage->size_bytes > 0) {
      if (static_cast<size_t>(input.byte_offset) > input.storage->size_bytes ||
          spec.required_bytes_actual >
              input.storage->size_bytes - static_cast<size_t>(input.byte_offset)) {
        throw std::invalid_argument(std::string(tag) + ": storage too small for video input");
      }
    }
    spec.format = fmt;
  } else if (spec.media_type == "application/vnd.simaai.tensor") {
    spec.kind = SampleMediaKind::Tensor;
    if (!input.is_dense()) {
      throw std::invalid_argument(std::string(tag) + ": tensor input must be dense");
    }
    std::span<const int64_t> normalized_shape = input.shape;
    const bool allow_batch_one_shorthand = input.layout != TensorLayout::Unknown;
    const size_t expected_rank = (input.layout == TensorLayout::HW) ? 2u : 3u;
    const bool has_explicit_leading_batch_axis =
        input.axis_semantics.size() == normalized_shape.size() && !input.axis_semantics.empty() &&
        input.axis_semantics.front() == TensorAxisSemantic::N;
    if (allow_batch_one_shorthand && normalized_shape.size() == expected_rank + 1 &&
        !has_explicit_leading_batch_axis) {
      const int64_t batch = normalized_shape.front();
      if (batch <= 0) {
        throw std::invalid_argument(std::string(tag) + ": invalid leading batch dimension");
      }
      if (batch == 1) {
        normalized_shape = normalized_shape.subspan(1);
      }
    }

    const TensorCompatDims compat = tensor_compat_dims_from_shape(normalized_shape, input.layout);
    if (input.layout == TensorLayout::HWC) {
      if (normalized_shape.size() != 3 && normalized_shape.size() != 4) {
        throw std::invalid_argument(std::string(tag) +
                                    ": HWC tensor must have shape [H,W,C] or [N,H,W,C]");
      }
    } else if (input.layout == TensorLayout::CHW) {
      if (normalized_shape.size() != 3 && normalized_shape.size() != 4) {
        throw std::invalid_argument(std::string(tag) +
                                    ": CHW tensor must have shape [C,H,W] or [N,C,H,W]");
      }
    } else if (input.layout == TensorLayout::HW) {
      if (normalized_shape.size() != 1 && normalized_shape.size() != 2 &&
          normalized_shape.size() != 3) {
        throw std::invalid_argument(std::string(tag) +
                                    ": HW tensor must have shape [N], [H,W], or [B,H,W]");
      }
    }

    if (compat.width <= 0 || compat.height <= 0 || compat.depth <= 0) {
      throw std::invalid_argument(std::string(tag) + ": tensor input missing canonical shape");
    }
    std::string_view fmt = format_tag_name(opt.format.tag);
    const std::string_view dtype_fmt = fmt_from_dtype(input.dtype);
    if (fmt.empty() && input.semantic.byte_stream.has_value()) {
      fmt = "BYTESTREAM";
    }
    if (fmt.empty())
      fmt = dtype_fmt;
    if (fmt.empty()) {
      throw std::invalid_argument(std::string(tag) + ": tensor input missing format");
    }
    if (!opt.format.empty() && !dtype_fmt.empty()) {
      const bool fmt_is_dtype = fmt == "UINT8" || fmt == "INT8" || fmt == "UINT16" ||
                                fmt == "INT16" || fmt == "INT32" || fmt == "BF16" ||
                                fmt == "FP32" || fmt == "FP64";
      const bool fmt_is_mla = fmt == "MLA";
      const bool fmt_is_tess_i8 =
          opt.format.tag == FormatTag::INT8 || opt.format.tag == FormatTag::EVXX_INT8;
      const bool fmt_is_tess_bf16 =
          opt.format.tag == FormatTag::BF16 || opt.format.tag == FormatTag::EVXX_BFLOAT16;
      if ((fmt_is_dtype && fmt != dtype_fmt) ||
          (fmt_is_mla && input.dtype != TensorDType::Int8 && input.dtype != TensorDType::UInt8 &&
           input.dtype != TensorDType::BFloat16) ||
          (fmt_is_tess_i8 && input.dtype != TensorDType::Int8 &&
           input.dtype != TensorDType::UInt8) ||
          (fmt_is_tess_bf16 && input.dtype != TensorDType::BFloat16)) {
        throw std::invalid_argument(std::string(tag) + ": tensor format " + std::string(fmt) +
                                    " does not match dtype " + std::string(dtype_fmt));
      }
    }
    if (input.semantic.byte_stream.has_value()) {
      if (input.dtype != TensorDType::UInt8 && input.dtype != TensorDType::Int8) {
        throw std::invalid_argument(std::string(tag) +
                                    ": byte_stream tensor must be UInt8 or Int8");
      }
      if (input.layout != TensorLayout::Unknown) {
        throw std::invalid_argument(std::string(tag) +
                                    ": byte_stream tensor layout must be Unknown");
      }
      if (input.shape.size() != 1U || input.shape[0] <= 0) {
        throw std::invalid_argument(std::string(tag) +
                                    ": byte_stream tensor must have shape [num_bytes]");
      }
    }

    const size_t bytes = tensor_dense_bytes_tight(input);
    if (bytes == 0) {
      throw std::invalid_argument(std::string(tag) + ": tensor input has invalid byte size");
    }
    if (input.storage && input.storage->size_bytes > 0) {
      if (static_cast<size_t>(input.byte_offset) > input.storage->size_bytes ||
          bytes > input.storage->size_bytes - static_cast<size_t>(input.byte_offset)) {
        throw std::invalid_argument(std::string(tag) + ": storage too small for tensor input");
      }
    }
    spec.shape = std::move(normalized_shape);
    spec.format = fmt;
    spec.tensor_view_bytes_actual = bytes;
    spec.required_bytes_actual = bytes;
  } else {
    throw std::invalid_argument(std::string(tag) +
                                ": unsupported media_type: " + std::string(spec.media_type));
  }

  return spec;
}

SampleSpec describe_tensor_spec_or_throw(const Tensor& input, const InputOptions& opt,
                                         const char* where) {
  const auto geometry = describe_tensor_geometry_or_throw(input, opt, where);
  const auto limits = pipeline_internal::resolve_shape_limits(opt, SampleSpec{});
  const auto dims = geometry.kind == SampleMediaKind::Tensor && !geometry.shape.empty()
                        ? tensor_compat_dims_from_shape(geometry.shape, geometry.layout)
                        : TensorCompatDims{geometry.width, geometry.height, geometry.depth};
  validate_dim_with_effective_max(where ? where : "describe_tensor_spec", dims.width, limits, 'w');
  validate_dim_with_effective_max(where ? where : "describe_tensor_spec", dims.height, limits, 'h');
  validate_dim_with_effective_max(where ? where : "describe_tensor_spec", dims.depth, limits, 'd');
  SampleSpec spec;
  spec.kind = geometry.kind;
  spec.media_type = geometry.media_type;
  spec.format = geometry.format;
  spec.dtype = geometry.dtype;
  spec.layout = geometry.layout;
  spec.shape.assign(geometry.shape.begin(), geometry.shape.end());
  spec.width = geometry.width;
  spec.height = geometry.height;
  spec.depth = geometry.depth;
  spec.planes.assign(geometry.planes.begin(), geometry.planes.end());
  spec.tensor_view_bytes_actual = geometry.tensor_view_bytes_actual;
  spec.required_bytes_actual = geometry.required_bytes_actual;
  spec.fps_n = opt.fps_n;
  spec.fps_d = opt.fps_d;
  read_tensor_video_interpretation(spec, input);
  spec.caps_key = capkey_from_spec(spec);
  spec.caps_string = caps_string_from_spec(spec);
  return spec;
}

void project_model_input_spec(SampleSpec& spec, std::span<const std::int64_t> model_shape) {
  if (spec.kind != SampleMediaKind::Tensor || model_shape.size() != 3U || spec.shape.size() != 4U ||
      spec.shape.front() != 1 ||
      !std::equal(model_shape.begin(), model_shape.end(), spec.shape.begin() + 1)) {
    return;
  }
  spec.shape.erase(spec.shape.begin());
  spec.caps_key = capkey_from_spec(spec);
  spec.caps_string = caps_string_from_spec(spec);
}

SampleSpec derive_tensor_spec_or_throw(const simaai::neat::Tensor& input, const InputOptions& opt,
                                       const char* where) {
  SampleSpec spec = describe_tensor_spec_or_throw(input, opt, where);
  if (spec.kind == SampleMediaKind::Tensor && !input.is_contiguous()) {
    const std::string tag = where ? where : "derive_tensor_spec";
    throw std::invalid_argument(tag + ": tensor input must be contiguous");
  }
  return spec;
}

bool input_geometry_matches_logical_shape(const InputGeometry& geometry,
                                          std::span<const std::int64_t> expected,
                                          TensorLayout expected_layout) noexcept {
  std::array<std::int64_t, 4> mat_shape{geometry.height, geometry.width, geometry.depth, 0};
  auto actual = geometry.shape;
  if (actual.empty())
    actual = std::span<const std::int64_t>(mat_shape.data(),
                                           geometry.layout == TensorLayout::HW ? 2U : 3U);
  std::array<std::int64_t, 4> projected_actual{}, projected_expected{};
  const auto remove_unit_channel = [](std::span<const std::int64_t> shape, TensorLayout layout,
                                      std::array<std::int64_t, 4>& storage) {
    if ((layout != TensorLayout::HWC && layout != TensorLayout::CHW) || shape.size() < 3 ||
        shape.size() > 4)
      return shape;
    const auto channel = layout == TensorLayout::HWC ? shape.size() - 1 : shape.size() - 3;
    if (shape[channel] != 1)
      return shape;
    std::size_t count = 0;
    for (std::size_t i = 0; i < shape.size(); ++i)
      if (i != channel)
        storage[count++] = shape[i];
    return std::span<const std::int64_t>(storage.data(), count);
  };
  if (geometry.layout == TensorLayout::HW)
    expected = remove_unit_channel(expected, expected_layout, projected_expected);
  if (expected_layout == TensorLayout::HW)
    actual = remove_unit_channel(actual, geometry.layout, projected_actual);
  while (actual.size() > expected.size() && actual.front() == 1)
    actual = actual.subspan(1);
  while (expected.size() > actual.size() && expected.front() == 1)
    expected = expected.subspan(1);
  return !actual.empty() &&
         std::equal(actual.begin(), actual.end(), expected.begin(), expected.end());
}

InputGeometry describe_mat_geometry_or_throw(const cv::Mat& input, const InputOptions& opt,
                                             const char* where) {
  const auto fail = [&](const char* detail) {
    throw std::invalid_argument(std::string(where ? where : "Mat input") + ": " + detail);
  };
  if (input.empty() || !input.data || input.dims != 2)
    fail("input must be a nonempty 2D matrix");
  InputGeometry geometry;
  geometry.width = input.cols;
  geometry.height = input.rows;
  geometry.depth = input.channels();
  geometry.layout = input.channels() == 1 ? TensorLayout::HW : TensorLayout::HWC;
  const bool tensor = opt.payload_type == PayloadType::Tensor ||
                      (opt.payload_type == PayloadType::Auto && input.depth() == CV_32F);
  if (opt.payload_type == PayloadType::Encoded)
    fail("encoded input requires a Sample");
  if (tensor) {
    if (input.depth() != CV_32F || input.channels() <= 0)
      fail("tensor input must already be CV_32F; implicit numeric conversion is disabled");
    if (opt.format.tag != FormatTag::Auto && opt.format.tag != FormatTag::FP32 &&
        opt.format.tag != FormatTag::EVXX_FLOAT32)
      fail("cv::Mat tensor input supports FP32/EVXX_FLOAT32 only; use Tensor for other types");
    geometry.kind = SampleMediaKind::Tensor;
    geometry.media_type = "application/vnd.simaai.tensor";
    geometry.format = opt.format.empty() ? "FP32" : format_tag_name(opt.format.tag);
    geometry.dtype = TensorDType::Float32;
  } else {
    if (input.depth() != CV_8U || (input.channels() != 1 && input.channels() != 3))
      fail("video input must be CV_8UC1 or CV_8UC3");
    auto format = opt.format.tag;
    if (format == FormatTag::Auto)
      format = input.channels() == 1 ? FormatTag::GRAY8 : FormatTag::BGR;
    if ((format != FormatTag::RGB && format != FormatTag::BGR && format != FormatTag::GRAY8) ||
        (format == FormatTag::GRAY8 ? input.channels() != 1 : input.channels() != 3))
      fail("video format does not match matrix channels; planar input requires Tensor planes");
    geometry.kind = SampleMediaKind::RawVideo;
    geometry.media_type = "video/x-raw";
    geometry.format = format_tag_name(format);
    geometry.dtype = TensorDType::UInt8;
  }
  std::size_t row_bytes = 0, span = 0;
  if (!pipeline_internal::safe_mul(std::size_t(input.cols), input.elemSize(), &row_bytes) ||
      input.step[0] < row_bytes ||
      !pipeline_internal::safe_mul(input.step[0], std::size_t(input.rows - 1), &span) ||
      !pipeline_internal::safe_add(span, row_bytes, &span) ||
      !pipeline_internal::safe_mul(row_bytes, std::size_t(input.rows),
                                   &geometry.required_bytes_actual))
    fail("matrix byte extent/stride is invalid or overflows");
  if (input.dataend &&
      (input.dataend < input.data || std::size_t(input.dataend - input.data) < span))
    fail("matrix backing is shorter than its declared geometry");
  if (!tensor)
    geometry.planes.push_back({PlaneRole::Unknown, input.cols, input.rows, std::int64_t(row_bytes),
                               0, geometry.required_bytes_actual});
  return geometry;
}

SampleSpec derive_mat_spec_or_throw(const cv::Mat& input, const InputOptions& opt) {
  const auto geometry = describe_mat_geometry_or_throw(input, opt, "InputStream::try_push(mat)");
  SampleSpec spec;
  spec.kind = geometry.kind;
  spec.media_type = geometry.media_type;
  spec.format = geometry.format;
  spec.dtype = geometry.dtype;
  spec.width = geometry.width;
  spec.height = geometry.height;
  spec.depth = geometry.depth;
  spec.required_bytes_actual = geometry.required_bytes_actual;
  spec.planes.assign(geometry.planes.begin(), geometry.planes.end());
  if (spec.kind == SampleMediaKind::Tensor) {
    spec.shape = spec.depth > 1 ? std::vector<int64_t>{spec.height, spec.width, spec.depth}
                                : std::vector<int64_t>{spec.height, spec.width};
  }
  spec.fps_n = opt.fps_n;
  spec.fps_d = opt.fps_d;
  spec.caps_key = capkey_from_spec(spec);
  spec.caps_string = caps_string_from_spec(spec);
  return spec;
}

simaai::neat::Tensor tensor_from_cv_mat(const cv::Mat& mat, const InputOptions& opt,
                                        const char* where, InputMemoryTarget target) {
  const auto geometry = describe_mat_geometry_or_throw(mat, opt, where);
  const std::string tag = where ? where : "tensor_from_cv_mat";

  // An unspecified cv::Mat input follows the Tensor creators' CMA default.
  if (target == InputMemoryTarget::Unspecified)
    target = legacy_input_memory_target(opt);
  if (target == InputMemoryTarget::Unspecified)
    target = InputMemoryTarget::Cma;

  if (geometry.kind == SampleMediaKind::RawVideo) {
    const auto& fmt = geometry.format;
    simaai::neat::ImageSpec::PixelFormat pf = simaai::neat::ImageSpec::PixelFormat::BGR;
    if (fmt == "RGB")
      pf = simaai::neat::ImageSpec::PixelFormat::RGB;
    if (fmt == "GRAY8")
      pf = simaai::neat::ImageSpec::PixelFormat::GRAY8;
    if (target == InputMemoryTarget::Cma) {
      return simaai::neat::from_cv_mat(mat, pf, simaai::neat::TensorMemory::DSP);
    }
    if (target == InputMemoryTarget::Dms0) {
      return simaai::neat::from_cv_mat(mat, pf, simaai::neat::TensorMemory::MLA);
    }
    return simaai::neat::from_cv_mat_view(mat, pf, /*read_only=*/true);
  }

  if (geometry.kind == SampleMediaKind::Tensor) {
    auto holder = std::make_shared<cv::Mat>(mat);
    const std::size_t bytes = holder->step * static_cast<std::size_t>(holder->rows);
    simaai::neat::Tensor out;
    out.storage = simaai::neat::make_cpu_external_storage(holder->data, bytes, holder, true);
    out.dtype = geometry.dtype;
    out.device = {simaai::neat::DeviceType::CPU, 0};
    out.byte_offset = 0;
    out.read_only = true;

    const int rows = geometry.height;
    const int cols = geometry.width;
    const int channels = geometry.depth;
    if (channels == 1) {
      out.layout = TensorLayout::HW;
      out.shape = {rows, cols};
      out.strides_bytes = {static_cast<int64_t>(holder->step),
                           static_cast<int64_t>(holder->elemSize1())};
    } else {
      out.layout = TensorLayout::HWC;
      out.shape = {rows, cols, channels};
      out.strides_bytes = {static_cast<int64_t>(holder->step),
                           static_cast<int64_t>(holder->elemSize()),
                           static_cast<int64_t>(holder->elemSize1())};
    }
    if (pipeline_internal::is_device_input_memory(target)) {
      const Device device = target == InputMemoryTarget::Cma ? Device{DeviceType::DSP, 0}
                                                             : Device{DeviceType::MLA, 0};
      const std::size_t device_bytes = out.dense_bytes_tight();
      if (device_bytes == 0U) {
        throw std::runtime_error(tag + ": unable to determine dense byte size for device tensor");
      }
      std::vector<Segment> segments{{"ifm0", device_bytes}};
      return pipeline_internal::transfer_to_device(out, device, &segments);
    }
    return out;
  }

  throw std::invalid_argument(tag +
                              ": unsupported media_type: " + std::string(geometry.media_type));
}

namespace {
void validate_public_geometry(const InputGeometry& geometry, const InputOptions& opt,
                              const InputStreamOptions& stream, const char* where,
                              bool envelope = false) {
  const auto explicit_limits = pipeline_internal::resolve_shape_limits(opt, SampleSpec{});
  const auto& limits = stream.shape_limits;
  const auto dims = geometry.kind == SampleMediaKind::Tensor && !geometry.shape.empty()
                        ? tensor_compat_dims_from_shape(geometry.shape, geometry.layout)
                        : TensorCompatDims{geometry.width, geometry.height, geometry.depth};
  const auto limit = [](int resolved, int declared) { return resolved > 0 ? resolved : declared; };
  const auto check = [&](const char* axis, int actual, int bound) {
    if (actual <= 0 || bound <= 0 || actual <= bound)
      return;
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputCapacity,
        pipeline_internal::shape_limit_exceeded_message(where, axis, actual, bound), {},
        pipeline_internal::shape_limit_fix_hint(axis, actual));
  };
  if (!envelope && geometry.kind != SampleMediaKind::Encoded) {
    check("width", dims.width, limit(limits.max_width, explicit_limits.max_width));
    check("height", dims.height, limit(limits.max_height, explicit_limits.max_height));
    check("depth", dims.depth, limit(limits.max_depth, explicit_limits.max_depth));
  }
  if (stream.max_input_bytes && geometry.required_bytes_actual > stream.max_input_bytes)
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputCapacity,
        std::string(where) + ": input exceeds max_input_bytes (required=" +
            std::to_string(geometry.required_bytes_actual) +
            ", max_input_bytes=" + std::to_string(stream.max_input_bytes) + ")",
        {}, "Increase the declared input byte capacity.");
}
template <class Describe>
void validate_public_metadata(Describe describe, const InputOptions& opt,
                              const InputStreamOptions& stream, const char* where) {
  try {
    validate_public_geometry(describe(), opt, stream, where);
  } catch (const NeatError&) {
    throw;
  } catch (const std::invalid_argument& error) {
    pipeline_internal::error_util::throw_session_error(error_codes::kInputShape, error.what());
  }
}
} // namespace

void validate_sample_attributes(const Sample& sample, const char* where) {
  for (const auto& [key, value] : sample.attributes) {
    const auto validate = [&](const std::string& text, const char* field) {
      if (g_utf8_validate(text.data(), static_cast<gssize>(text.size()), nullptr))
        return;
      const auto name =
          nlohmann::json(key).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
      const char* reason =
          text.find('\0') != std::string::npos ? " contains a NUL byte" : " is not valid UTF-8";
      pipeline_internal::error_util::throw_session_error(
          error_codes::kSampleAttributes,
          std::string(where) + ": sample attribute " + field + " " + name + reason);
    };
    validate(key, "key");
    validate(value, "value for key");
  }
}

void validate_public_input(const cv::Mat& input, const InputOptions& opt,
                           const InputStreamOptions& stream, const char* where) {
  validate_public_metadata([&] { return describe_mat_geometry_or_throw(input, opt, where); }, opt,
                           stream, where);
}
void validate_public_input(const Tensor& input, const InputOptions& opt,
                           const InputStreamOptions& stream, const char* where) {
  validate_public_metadata([&] { return describe_tensor_geometry_or_throw(input, opt, where); },
                           opt, stream, where);
}
void validate_public_input(const Sample& input, const InputOptions& opt,
                           const InputStreamOptions& stream, const char* where) {
  // Match tensors_from_sample's representative order without copying its list:
  // tensor list, single Tensor, then Bundle fields. The declaration describes
  // one envelope, not every independently typed/strided member inside it.
  bool representative = true;
  const auto validate_tensor = [&](const Tensor& tensor, const Sample& owner) {
    const bool first = std::exchange(representative, false);
    const bool opaque =
        tensor.semantic.encoded || tensor.semantic.byte_stream || tensor.semantic.tess;
    if (!first || opaque) {
      try {
        validate_declared_tensor_storage(tensor, where);
      } catch (const std::invalid_argument& error) {
        pipeline_internal::error_util::throw_session_error(error_codes::kInputShape, error.what());
      }
      if (tensor.semantic.encoded &&
          (owner.caps_string.empty() || tensor.dtype != TensorDType::UInt8 || !tensor.is_dense() ||
           tensor.shape.size() != 1)) {
        pipeline_internal::error_util::throw_session_error(
            error_codes::kInputShape,
            std::string(where) + ": encoded sample requires UInt8 vector storage and caps");
      }
      if (first) {
        InputGeometry geometry;
        // Check the representative view only. Actual carrier byte capacity
        // remains with transport binding; logical views may alias storage.
        geometry.required_bytes_actual = tensor_dense_bytes_tight(tensor);
        validate_public_geometry(geometry, opt, stream, where, true);
      }
      return;
    }
    validate_public_input(tensor, opt, stream, where);
  };
  const auto visit = [&](auto&& self, const Sample& sample) -> void {
    validate_sample_attributes(sample, where);
    if (sample_has_tensor_list(sample) && !sample.tensors.empty()) {
      for (const auto& tensor : sample.tensors) {
        validate_tensor(tensor, sample);
      }
      return;
    }
    if (sample.kind == SampleKind::Tensor && sample.tensor) {
      validate_tensor(*sample.tensor, sample);
      return;
    }
    if (sample.kind == SampleKind::Bundle && !sample.fields.empty()) {
      for (const auto& field : sample.fields) {
        self(self, field);
      }
      return;
    }
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape, std::string(where) + ": sample has no tensor metadata");
  };
  visit(visit, input);
}

namespace {
SampleSpec sample_tensor_spec(const Sample& sample, const Tensor& tensor, const InputOptions& opt) {
  auto spec = derive_tensor_spec_or_throw(tensor, opt, "SampleSpec");
  // GstSample caps are authoritative when retained. Public CPU-backed samples
  // may instead carry it in a fixed video/x-raw Sample::caps_string; any other
  // caps_string is ignored.
  if (spec.kind == SampleMediaKind::RawVideo && !sample.caps_string.empty() &&
      (!tensor.storage || tensor.storage->kind != StorageKind::GstSample ||
       !tensor.storage->holder)) {
    auto caps = std::unique_ptr<GstCaps, decltype(&gst_caps_unref)>(
        gst_caps_from_string(sample.caps_string.c_str()), gst_caps_unref);
    if (caps && gst_caps_is_fixed(caps.get()) &&
        gst_structure_has_name(gst_caps_get_structure(caps.get(), 0), "video/x-raw")) {
      read_video_interpretation(spec, caps.get());
      spec.caps_key = capkey_from_spec(spec);
      spec.caps_string = caps_string_from_spec(spec);
    }
  }
  return spec;
}
} // namespace

SampleSpec derive_sample_spec_or_throw(const Sample& sample, int fps_n, int fps_d) {
  if (sample.kind == SampleKind::Tensor && sample.tensor.has_value()) {
    if (sample_uses_single_tensor_envelope_transport(sample)) {
      return tensor_envelope_spec_from_sample_or_throw(sample, "SampleSpec");
    }

    const simaai::neat::Tensor& input = *sample.tensor;
    if (input.semantic.encoded.has_value()) {
      if (sample.caps_string.empty()) {
        throw std::invalid_argument("SampleSpec: encoded sample requires caps_string");
      }
      if (input.dtype != TensorDType::UInt8) {
        throw std::invalid_argument("SampleSpec: encoded simaai::neat::Tensor must be UInt8");
      }
      if (!input.is_dense() || !input.planes.empty()) {
        throw std::invalid_argument("SampleSpec: encoded simaai::neat::Tensor must be dense");
      }
      if (input.shape.size() != 1 || input.shape[0] <= 0) {
        throw std::invalid_argument(
            "SampleSpec: encoded simaai::neat::Tensor must have shape [num_bytes]");
      }
      SampleSpec spec;
      spec.kind = SampleMediaKind::Encoded;
      if (!sample.media_type.empty()) {
        spec.media_type = sample.media_type;
      } else {
        GstCaps* caps = gst_caps_from_string(sample.caps_string.c_str());
        if (!caps) {
          throw std::invalid_argument("SampleSpec: invalid caps_string");
        }
        const GstStructure* s = gst_caps_get_structure(caps, 0);
        const char* name = s ? gst_structure_get_name(s) : nullptr;
        if (name) {
          spec.media_type = name;
        }
        gst_caps_unref(caps);
        if (spec.media_type.empty()) {
          throw std::invalid_argument("SampleSpec: encoded caps missing media_type");
        }
      }
      spec.format = "ENCODED";
      spec.dtype = input.dtype;
      spec.layout = input.layout;
      spec.shape = input.shape;
      spec.required_bytes_actual = tensor_dense_bytes_tight(input);
      if (spec.required_bytes_actual == 0) {
        spec.required_bytes_actual = static_cast<size_t>(input.shape[0]);
      }
      spec.caps_string = sample.caps_string;
      spec.caps_key = capkey_from_spec(spec);
      return spec;
    }

    InputOptions opt;
    opt.payload_type = sample_payload_type(sample);
    if (!sample.payload_tag.empty()) {
      opt.format = sample.payload_tag;
    } else if (!sample.format.empty()) {
      opt.format = sample.format;
    }
    opt.fps_n = fps_n;
    opt.fps_d = fps_d;
    return sample_tensor_spec(sample, input, opt);
  }

  if (sample_has_tensor_list(sample)) {
    if (sample.tensors.size() > 1U || sample_is_single_tensor_set_tensor_payload(sample) ||
        sample_uses_single_tensor_envelope_transport(sample) ||
        sample_uses_joined_tensor_envelope_transport(sample)) {
      return tensor_envelope_spec_from_sample_or_throw(sample, "SampleSpec");
    }
    if (sample.tensors.size() > 1U) {
      // TensorSet transport still pushes a single envelope buffer, but the
      // logical appsrc caps must match the representative tensor contract used
      // by downstream stages. The real envelope bytes are tracked separately.
      InputOptions first_tensor_opt;
      first_tensor_opt.payload_type = sample_payload_type(sample);
      if (first_tensor_opt.payload_type == PayloadType::Auto) {
        first_tensor_opt.payload_type = PayloadType::Tensor;
      }
      if (!sample.payload_tag.empty()) {
        first_tensor_opt.format = sample.payload_tag;
      } else if (!sample.format.empty()) {
        first_tensor_opt.format = sample.format;
      }
      SampleSpec spec =
          derive_tensor_spec_or_throw(sample.tensors.front(), first_tensor_opt, "SampleSpec");
      spec.tensor_envelope_transport = true;

      pipeline_internal::TensorBufferView view;
      std::string view_err;
      if (pipeline_internal::tensor_buffer_view_from_sample(sample, &view, &view_err) &&
          view.buffer) {
        spec.required_bytes_actual = static_cast<std::size_t>(gst_buffer_get_size(view.buffer));
      }
      if (spec.required_bytes_actual == 0U) {
        std::unordered_set<int> seen_memory_indices;
        std::size_t total_bytes = 0U;
        for (const auto& tensor : sample.tensors) {
          if (!tensor.storage) {
            throw std::invalid_argument(
                "SampleSpec: tensor-set transport missing storage for runtime segment sizing");
          }
          const int memory_index = (tensor.route.memory_index >= 0) ? tensor.route.memory_index
                                                                    : tensor.route.physical_index;
          if (!seen_memory_indices.insert(memory_index).second) {
            continue;
          }
          std::size_t segment_bytes = tensor.storage->size_bytes;
          if (memory_index >= 0 &&
              static_cast<std::size_t>(memory_index) < tensor.storage->sima_segments.size() &&
              tensor.storage->sima_segments[static_cast<std::size_t>(memory_index)].size_bytes >
                  0U) {
            segment_bytes =
                tensor.storage->sima_segments[static_cast<std::size_t>(memory_index)].size_bytes;
          }
          if (segment_bytes == 0U) {
            throw std::invalid_argument(
                "SampleSpec: tensor-set transport missing runtime segment size");
          }
          total_bytes += segment_bytes;
        }
        spec.required_bytes_actual = total_bytes;
      }
      if (spec.required_bytes_actual == 0U) {
        throw std::invalid_argument("SampleSpec: tensor-set envelope has zero runtime bytes");
      }
      if (spec.required_bytes_actual > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("SampleSpec: tensor-set envelope exceeds transport size limit");
      }
      spec.caps_key = capkey_from_spec(spec);
      spec.caps_string = caps_string_from_spec(spec);
      return spec;
    }
    const simaai::neat::Tensor& input = sample.tensors.front();
    if (input.semantic.encoded.has_value()) {
      if (sample.caps_string.empty()) {
        throw std::invalid_argument("SampleSpec: encoded sample requires caps_string");
      }
      if (input.dtype != TensorDType::UInt8) {
        throw std::invalid_argument("SampleSpec: encoded simaai::neat::Tensor must be UInt8");
      }
      if (!input.is_dense() || !input.planes.empty()) {
        throw std::invalid_argument("SampleSpec: encoded simaai::neat::Tensor must be dense");
      }
      if (input.shape.size() != 1 || input.shape[0] <= 0) {
        throw std::invalid_argument(
            "SampleSpec: encoded simaai::neat::Tensor must have shape [num_bytes]");
      }
      SampleSpec spec;
      spec.kind = SampleMediaKind::Encoded;
      if (!sample.media_type.empty()) {
        spec.media_type = sample.media_type;
      } else {
        GstCaps* caps = gst_caps_from_string(sample.caps_string.c_str());
        if (!caps) {
          throw std::invalid_argument("SampleSpec: invalid caps_string");
        }
        const GstStructure* s = gst_caps_get_structure(caps, 0);
        const char* name = s ? gst_structure_get_name(s) : nullptr;
        if (name) {
          spec.media_type = name;
        }
        gst_caps_unref(caps);
        if (spec.media_type.empty()) {
          throw std::invalid_argument("SampleSpec: encoded caps missing media_type");
        }
      }
      spec.format = "ENCODED";
      spec.dtype = input.dtype;
      spec.layout = input.layout;
      spec.shape = input.shape;
      spec.required_bytes_actual = tensor_dense_bytes_tight(input);
      if (spec.required_bytes_actual == 0) {
        spec.required_bytes_actual = static_cast<size_t>(input.shape[0]);
      }
      spec.caps_string = sample.caps_string;
      spec.caps_key = capkey_from_spec(spec);
      return spec;
    }

    InputOptions opt;
    opt.payload_type = sample_payload_type(sample);
    if (!sample.payload_tag.empty()) {
      opt.format = sample.payload_tag;
    } else if (!sample.format.empty()) {
      opt.format = sample.format;
    }
    opt.fps_n = fps_n;
    opt.fps_d = fps_d;
    return sample_tensor_spec(sample, input, opt);
  }
  if (sample.kind == SampleKind::Bundle) {
    if (sample.fields.empty()) {
      throw std::invalid_argument("SampleSpec: bundle sample is empty");
    }
    return tensor_envelope_spec_from_sample_or_throw(sample, "SampleSpec");
  }
  throw std::invalid_argument("SampleSpec: tensor payload must be TensorSet");
}

Expected<SampleSpec, Status> derive_sample_spec_or_error(const Sample& sample) {
  try {
    return Expected<SampleSpec, Status>(derive_sample_spec_or_throw(sample));
  } catch (const std::exception& e) {
    Status st;
    st.message = e.what();
    return Expected<SampleSpec, Status>(std::move(st));
  }
}

GstCaps* caps_from_spec(const SampleSpec& spec) {
  static std::unordered_map<CapKey, GstCaps*, CapKeyHash> cache;
  static std::mutex cache_mu;

  CapKey key = capkey_from_spec(spec);
  if (spec.caps_key != key) {
    throw std::runtime_error("caps_from_spec: caps_key mismatch");
  }

  {
    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return gst_caps_ref(it->second);
    }
  }

  GstCaps* caps = nullptr;
  if (spec.kind == SampleMediaKind::Encoded) {
    if (spec.caps_string.empty()) {
      throw std::runtime_error("caps_from_spec: encoded caps_string missing");
    }
    caps = gst_caps_from_string(spec.caps_string.c_str());
    if (!caps) {
      throw std::runtime_error("caps_from_spec: encoded caps parse failed");
    }
  } else if (spec.media_type == "video/x-raw") {
    if (spec.format.empty() || spec.width <= 0 || spec.height <= 0) {
      throw std::runtime_error("caps_from_spec: invalid raw video spec");
    }
    caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, spec.format.c_str(), "width",
                               G_TYPE_INT, spec.width, "height", G_TYPE_INT, spec.height, nullptr);
    if (!caps) {
      throw std::runtime_error("caps_from_spec: failed to create video caps");
    }
    if (spec.fps_n > 0) {
      if (spec.fps_d <= 0) {
        gst_caps_unref(caps);
        throw std::runtime_error("caps_from_spec: invalid framerate denominator");
      }
      gst_caps_set_simple(caps, "framerate", GST_TYPE_FRACTION, spec.fps_n, spec.fps_d, nullptr);
    }
    if (spec.video)
      apply_video_interpretation(caps, *spec.video);
  } else if (spec.media_type == "application/vnd.simaai.tensor") {
    const std::vector<int64_t>& tensor_shape = spec.shape;
    if (spec.format.empty() || tensor_shape.empty()) {
      throw std::runtime_error("caps_from_spec: invalid tensor spec");
    }
    const std::string caps_format = caps_format_value_from_spec(spec);
    caps = gst_caps_new_empty_simple("application/vnd.simaai.tensor");
    if (!caps) {
      throw std::runtime_error("caps_from_spec: failed to create tensor caps");
    }
    GstStructure* st = gst_caps_get_structure(caps, 0);
    gst_structure_set(st, "format", G_TYPE_STRING, caps_format.c_str(), nullptr);
    if (spec.tensor_envelope_transport) {
      gst_structure_set(st, "representation", G_TYPE_STRING, "tensor-set", "storage", G_TYPE_STRING,
                        "tensorbuffer", nullptr);
    }
    gst_structure_set(st, "rank", G_TYPE_INT, static_cast<int>(tensor_shape.size()), nullptr);
    for (size_t i = 0; i < tensor_shape.size(); ++i) {
      const std::string key = "dim" + std::to_string(i);
      gst_structure_set(st, key.c_str(), G_TYPE_INT, static_cast<int>(tensor_shape[i]), nullptr);
    }
    const std::string shape_csv = tensor_shape_csv_local(tensor_shape);
    if (!shape_csv.empty()) {
      gst_structure_set(st, "shape", G_TYPE_STRING, shape_csv.c_str(), nullptr);
    }
    const std::string dtype = dtype_caps_value_from_spec(spec);
    if (!dtype.empty()) {
      gst_caps_set_simple(caps, "dtype", G_TYPE_STRING, dtype.c_str(), nullptr);
    }
  } else {
    throw std::runtime_error("caps_from_spec: unsupported media_type");
  }

  {
    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
      cache.emplace(key, gst_caps_ref(caps));
    }
  }

  return caps;
}

GstBuffer* allocate_input_buffer(size_t bytes, const InputOptions& opt, InputBufferPoolGuard& guard,
                                 InputMemoryTarget target) {
  const std::string media_type_up = upper_copy(resolve_input_media_type(opt));
  const bool tensor_media = (media_type_up == "APPLICATION/VND.SIMAAI.TENSOR");
  const ResolvedInputMemoryPolicy resolved = resolve_input_memory_policy(opt, target);
  debug_pool_log_alloc_policy(opt, tensor_media, resolved);

  if (pipeline_internal::is_device_input_memory(resolved.allocation)) {
    if (opt.pool_min_buffers <= 0)
      pipeline_internal::error_util::throw_session_error(
          error_codes::kOptionOutOfRange,
          "InputOptions.pool_min_buffers must be positive for a DMA pool");
    if (opt.pool_max_buffers > 0 && opt.pool_min_buffers > opt.pool_max_buffers)
      pipeline_internal::error_util::throw_session_error(
          error_codes::kOptionOutOfRange, "InputOptions.pool_min_buffers exceeds pool_max_buffers");
    GstBufferPool* pool = guard.pool.get();
    if (!pool) {
      const auto t_create_start = std::chrono::steady_clock::now();
      ::simaai::scheduler::client::dma::Error error;
      const auto heap = resolved.allocation == InputMemoryTarget::Dms0
                            ? ::simaai::scheduler::client::dma::HeapKind::MlaDms
                            : ::simaai::scheduler::client::dma::HeapKind::Cma;
      GstBufferPool* new_pool = ::simaai::scheduler::client::dma::createDmaBufPool(
          heap, bytes, static_cast<unsigned int>(opt.pool_min_buffers),
          static_cast<unsigned int>(opt.pool_max_buffers), {}, &error);
      if (new_pool) {
        guard.pool = std::unique_ptr<GstBufferPool, void (*)(GstBufferPool*)>(
            new_pool, free_standard_dmabuf_pool);
        pool = new_pool;
      } else {
        debug_pool_log(
            (std::string("Input: DMA-BUF pool creation failed: ") + error.message()).c_str());
      }
      debug_pool_state("pool_create", pool, opt, bytes);
      debug_pool_timing("pool_create", opt, bytes, t_create_start, pool != nullptr, true);
    }

    if (!pool) {
      return nullptr;
    }
    debug_pool_state("pool_before_acquire", pool, opt, bytes);
    const auto t_acquire_start = std::chrono::steady_clock::now();
    GstBuffer* buf = nullptr;
    const GstFlowReturn ret = gst_buffer_pool_acquire_buffer(pool, &buf, nullptr);
    const auto t_acquire_end = std::chrono::steady_clock::now();
    const double wait_ms =
        std::chrono::duration<double, std::milli>(t_acquire_end - t_acquire_start).count();
    const bool ok = (ret == GST_FLOW_OK && buf);
    track_input_pool_acquire(pool, buf, bytes, "pool_acquire", wait_ms, ok);
    debug_pool_timing("pool_acquire", opt, bytes, t_acquire_start, ok, true);
    debug_pool_state(ok ? "pool_after_acquire_ok" : "pool_after_acquire_fail", pool, opt, bytes);
    if (!ok) {
      if (buf) {
        gst_buffer_unref(buf);
      }
      debug_pool_log("Input: required DMA-BUF pool acquisition failed.");
      return nullptr;
    }
    return buf;
  }

  const auto t_alloc_start = std::chrono::steady_clock::now();
  GstBuffer* buf = gst_buffer_new_allocate(nullptr, bytes, nullptr);
  debug_pool_timing("system_alloc", opt, bytes, t_alloc_start, buf != nullptr, false);
  return buf;
}

int64_t next_input_frame_id() {
  return simaai::runtime::gstreamer::next_input_frame_id();
}

namespace {
// Scheduler can register GstSimaMeta after gst_init(); look it up lazily.
// Cache only a valid custom registration so an early miss cannot hide it.
const GstMetaInfo* sima_meta_info() {
  static std::atomic<const GstMetaInfo*> cached{nullptr};
  const GstMetaInfo* info = cached.load(std::memory_order_acquire);
  if (info) {
    return info;
  }
  info = gst_meta_get_info("GstSimaMeta");
  if (!info || !gst_meta_info_is_custom(info)) {
    return nullptr;
  }
  cached.store(info, std::memory_order_release);
  return info;
}
} // namespace

GstCustomMeta* sima_meta_find(GstBuffer* buffer) {
  const GstMetaInfo* info = buffer ? sima_meta_info() : nullptr;
  return info ? reinterpret_cast<GstCustomMeta*>(gst_buffer_get_meta(buffer, info->api)) : nullptr;
}

GstStructure* sima_meta_structure_for_write(GstBuffer* buffer, SimaMetaWrite mode) {
  if (!buffer || !gst_buffer_is_writable(buffer)) {
    return nullptr;
  }
  const GstMetaInfo* info = sima_meta_info();
  if (!info) {
    return nullptr;
  }
  auto* meta = reinterpret_cast<GstCustomMeta*>(gst_buffer_get_meta(buffer, info->api));
  if (!meta && mode == SimaMetaWrite::AddIfMissing) {
    meta = reinterpret_cast<GstCustomMeta*>(gst_buffer_add_meta(buffer, info, nullptr));
  }
  return meta ? gst_custom_meta_get_structure(meta) : nullptr;
}

GstStructure* ensure_sima_meta_fields(GstBuffer* buffer, const Sample& bundle, const Sample* field,
                                      const char* buffer_name) {
  if (!buffer || !gst_buffer_is_writable(buffer)) {
    return nullptr;
  }
  // Only a field that already had legacy metadata inherits its name as stage origin.
  const bool update_origin = field && sima_meta_find(buffer);
  GstStructure* s = sima_meta_structure_for_legacy_write(buffer);
  if (!s) {
    return nullptr;
  }

  gint64 frame = bundle.frame_id;
  if (frame >= 0) {
    gst_structure_set(s, "frame-id", G_TYPE_INT64, frame, nullptr);
  } else if (!gst_structure_get_int64(s, "frame-id", &frame) || frame < 0) {
    frame = next_input_frame_id();
    gst_structure_set(s, "frame-id", G_TYPE_INT64, frame, nullptr);
  }
  const gint64 input_seq = field && bundle.input_seq < 0 ? field->input_seq : bundle.input_seq;
  gint64 orig_input_seq =
      field && bundle.orig_input_seq < 0 ? field->orig_input_seq : bundle.orig_input_seq;
  if (orig_input_seq < 0) {
    orig_input_seq = input_seq;
  }
  if (input_seq >= 0 || !gst_structure_has_field(s, "input-seq")) {
    gst_structure_set(s, "input-seq", G_TYPE_INT64, input_seq >= 0 ? input_seq : frame, nullptr);
  }
  if (orig_input_seq >= 0 || !gst_structure_has_field(s, "orig-input-seq")) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64,
                      orig_input_seq >= 0 ? orig_input_seq : frame, nullptr);
  }
  if (!bundle.stream_id.empty()) {
    gst_structure_set(s, "stream-id", G_TYPE_STRING, bundle.stream_id.c_str(), "orig-stream-id",
                      G_TYPE_STRING, bundle.stream_id.c_str(), nullptr);
  } else {
    const gchar* stream = gst_structure_get_string(s, "stream-id");
    if (!stream || !*stream) {
      gst_structure_set(s, "stream-id", G_TYPE_STRING, "0", "orig-stream-id", G_TYPE_STRING, "0",
                        nullptr);
    } else if (!gst_structure_has_field(s, "orig-stream-id")) {
      gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, stream, nullptr);
    }
  }
  if (update_origin) {
    gst_structure_set(s, "origin_stage_id", G_TYPE_STRING, buffer_name, nullptr);
  }
  // The retained GstMemory, not a physical address, identifies the allocation.
  gst_structure_set(s, "buffer-name", G_TYPE_STRING, buffer_name, "buffer-id", G_TYPE_INT64,
                    gint64(0), nullptr);
  if (!gst_structure_has_field_typed(s, "buffer-offset", G_TYPE_INT64)) {
    gst_structure_set(s, "buffer-offset", G_TYPE_INT64, gint64(0), nullptr);
  }
  if (!gst_structure_has_field_typed(s, "timestamp", G_TYPE_UINT64)) {
    gst_structure_set(s, "timestamp", G_TYPE_UINT64, guint64(0), nullptr);
  }
  return s;
}

bool maybe_add_simaai_meta(GstBuffer* buffer, int64_t frame_id, const InputOptions& opt) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return false;
  dump_sima_meta(buffer, "maybe_add_simaai_meta(before)");
  GstStructure* s = sima_meta_structure_for_write(buffer, SimaMetaWrite::AddIfMissing);
  if (!s) {
    if (pipeline_internal::inputstream_meta_debug_enabled()) {
      std::fprintf(stderr, "[DBG] GstSimaMeta not writable (buffer=%p writable=%d)\n",
                   static_cast<void*>(buffer), gst_buffer_is_writable(buffer) ? 1 : 0);
    }
    return false;
  }
  const std::string name = opt.buffer_name;
  // DMA-BUF ownership travels with GstMemory; buffer-id is not a physical address.
  gst_structure_set(s, "buffer-id", G_TYPE_INT64, static_cast<gint64>(0), "buffer-name",
                    G_TYPE_STRING, name.c_str(), "buffer-offset", G_TYPE_INT64,
                    static_cast<gint64>(0), "frame-id", G_TYPE_INT64, static_cast<gint64>(frame_id),
                    "orig-input-seq", G_TYPE_INT64, static_cast<gint64>(frame_id), "stream-id",
                    G_TYPE_STRING, "0", "origin_stage_id", G_TYPE_STRING, name.c_str(),
                    "origin_output_slot", G_TYPE_INT, 0, "timestamp", G_TYPE_UINT64,
                    static_cast<guint64>(0), nullptr);
  if (pipeline_internal::inputstream_meta_debug_enabled()) {
    std::fprintf(stderr, "[DBG] GstSimaMeta set name=%s frame=%lld\n", name.c_str(),
                 static_cast<long long>(frame_id));
  }
  dump_sima_meta(buffer, "maybe_add_simaai_meta(after)");
  return true;
#else
  (void)buffer;
  (void)frame_id;
  (void)opt;
  return false;
#endif
}

void dump_buffer_memories(GstBuffer* buffer, const char* label) {
  if (!pipeline_internal::inputstream_meta_debug_enabled())
    return;
  const char* tag = label ? label : "buffer";
  if (!buffer) {
    std::fprintf(stderr, "[DBG] %s mem_count=0 (null buffer)\n", tag);
    return;
  }
  const guint n_mems = gst_buffer_n_memory(buffer);
  std::fprintf(stderr, "[DBG] %s mem_count=%u\n", tag, n_mems);
  for (guint i = 0; i < n_mems; ++i) {
    GstMemory* mem = gst_buffer_peek_memory(buffer, i);
    if (!mem) {
      std::fprintf(stderr, "[DBG] %s mem[%u]=null\n", tag, i);
      continue;
    }
    gsize offset = 0;
    gsize maxsize = 0;
    const gsize size = gst_memory_get_sizes(mem, &offset, &maxsize);
    std::fprintf(stderr, "[DBG] %s mem[%u] size=%zu offset=%zu max=%zu\n", tag, i,
                 static_cast<size_t>(size), static_cast<size_t>(offset),
                 static_cast<size_t>(maxsize));
  }
}

void dump_sima_meta(GstBuffer* buffer, const char* label) {
  if (!pipeline_internal::inputstream_meta_debug_enabled())
    return;
#if SIMA_HAS_SIMAAI_POOL
  const char* tag = label ? label : "buffer";
  if (!buffer) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing (null buffer)\n", tag);
    return;
  }
  GstCustomMeta* meta = sima_meta_find(buffer);
  if (!meta) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing\n", tag);
    return;
  }
  GstStructure* s = gst_custom_meta_get_structure(meta);
  if (!s) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing-structure\n", tag);
    return;
  }
  // GstCustomMeta structures are writable exactly when their buffer is.
  const bool writable = gst_buffer_is_writable(buffer);
  const char* name = gst_structure_get_string(s, "buffer-name");
  gint64 frame_id = 0;
  gint64 phys_addr = 0;
  gst_structure_get_int64(s, "frame-id", &frame_id);
  gst_structure_get_int64(s, "buffer-id", &phys_addr);
  std::fprintf(stderr, "[DBG] %s GstSimaMeta present=1 writable=%d name=%s frame=%lld phys=%lld\n",
               tag, writable ? 1 : 0, name ? name : "", static_cast<long long>(frame_id),
               static_cast<long long>(phys_addr));
#else
  (void)buffer;
  (void)label;
#endif
}

void dump_sima_meta_full(GstBuffer* buffer, const char* label) {
  if (!pipeline_internal::inputstream_meta_debug_enabled())
    return;
#if SIMA_HAS_SIMAAI_POOL
  const char* tag = label ? label : "buffer";
  if (!buffer) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing (null buffer)\n", tag);
    return;
  }
  GstCustomMeta* meta = sima_meta_find(buffer);
  if (!meta) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing\n", tag);
    return;
  }
  GstStructure* s = gst_custom_meta_get_structure(meta);
  if (!s) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta=missing-structure\n", tag);
    return;
  }
  // GstCustomMeta structures are writable exactly when their buffer is.
  const bool writable = gst_buffer_is_writable(buffer);
  const char* name = gst_structure_get_string(s, "buffer-name");
  const char* stream_id = gst_structure_get_string(s, "stream-id");
  gint64 frame_id = 0;
  gint64 buffer_id = 0;
  gint64 buffer_offset = 0;
  gint64 input_seq = 0;
  gint64 orig_input_seq = 0;
  guint64 timestamp = 0;
  gint64 pcie_buffer_id = 0;
  const bool has_frame = gst_structure_get_int64(s, "frame-id", &frame_id);
  const bool has_input_seq = gst_structure_get_int64(s, "input-seq", &input_seq);
  const bool has_orig_input_seq = gst_structure_get_int64(s, "orig-input-seq", &orig_input_seq);
  const bool has_buf = gst_structure_get_int64(s, "buffer-id", &buffer_id);
  const bool has_off = gst_structure_get_int64(s, "buffer-offset", &buffer_offset);
  const bool has_ts = gst_structure_get_uint64(s, "timestamp", &timestamp);
  const bool has_pcie = gst_structure_get_int64(s, "pcie-buffer-id", &pcie_buffer_id);

  gchar* raw = gst_structure_to_string(s);
  std::fprintf(
      stderr,
      "[DBG] %s GstSimaMeta present=1 writable=%d name=%s stream_id=%s frame=%s input_seq=%s "
      "orig_input_seq=%s buffer_id=%s buffer_offset=%s timestamp=%s pcie_buffer_id=%s raw=%s\n",
      tag, writable ? 1 : 0, name ? name : "", stream_id ? stream_id : "",
      has_frame ? std::to_string(static_cast<long long>(frame_id)).c_str() : "missing",
      has_input_seq ? std::to_string(static_cast<long long>(input_seq)).c_str() : "missing",
      has_orig_input_seq ? std::to_string(static_cast<long long>(orig_input_seq)).c_str()
                         : "missing",
      has_buf ? std::to_string(static_cast<long long>(buffer_id)).c_str() : "missing",
      has_off ? std::to_string(static_cast<long long>(buffer_offset)).c_str() : "missing",
      has_ts ? std::to_string(static_cast<unsigned long long>(timestamp)).c_str() : "missing",
      has_pcie ? std::to_string(static_cast<long long>(pcie_buffer_id)).c_str() : "missing",
      raw ? raw : "");
  if (raw)
    g_free(raw);
#else
  (void)buffer;
  (void)label;
#endif
}

void debug_input_buffer_release(GstBuffer* buffer, const char* where) {
  if (!buffer)
    return;
  if (!pipeline_internal::env_bool("SIMA_DEBUG_INPUT_POOL", false) &&
      !pipeline_internal::env_bool("SIMA_INPUTSTREAM_ALLOC_DEBUG", false) &&
      !pipeline_internal::inputstream_meta_debug_enabled()) {
    return;
  }
  GstMemory* mem0 = gst_buffer_peek_memory(buffer, 0);
  const char* alloc_name = "unknown";
  if (mem0 && mem0->allocator) {
    alloc_name = GST_OBJECT_NAME(mem0->allocator);
  }
  std::fprintf(stderr, "[DBG] input_buffer release where=%s buf=%p size=%zu mem0=%p alloc=%s\n",
               where ? where : "unknown", static_cast<void*>(buffer),
               static_cast<size_t>(gst_buffer_get_size(buffer)), static_cast<void*>(mem0),
               alloc_name);
  dump_sima_meta(buffer, "input_buffer_release");
}

bool update_simaai_meta_fields(GstBuffer* buffer, const std::optional<int64_t>& frame_id_override,
                               const std::optional<int64_t>& input_seq_override,
                               const std::optional<int64_t>& orig_input_seq_override,
                               const std::optional<std::string>& stream_id_override,
                               const std::optional<std::string>& buffer_name_override,
                               const std::optional<uint64_t>& timestamp_override,
                               const std::optional<std::string>& origin_stage_id_override,
                               const std::optional<int>& origin_output_slot_override) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return false;
  GstStructure* s = sima_meta_structure_for_write(buffer, SimaMetaWrite::Existing);
  if (!s)
    return false;
  if (frame_id_override.has_value()) {
    gst_structure_set(s, "frame-id", G_TYPE_INT64, static_cast<gint64>(*frame_id_override),
                      nullptr);
  }
  if (input_seq_override.has_value()) {
    gst_structure_set(s, "input-seq", G_TYPE_INT64, static_cast<gint64>(*input_seq_override),
                      nullptr);
  }
  if (orig_input_seq_override.has_value()) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64,
                      static_cast<gint64>(*orig_input_seq_override), nullptr);
  } else if (input_seq_override.has_value()) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64, static_cast<gint64>(*input_seq_override),
                      nullptr);
  }
  if (stream_id_override.has_value()) {
    if (!stream_id_override->empty()) {
      gst_structure_set(s, "stream-id", G_TYPE_STRING, stream_id_override->c_str(), nullptr);
      gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, stream_id_override->c_str(), nullptr);
    } else {
      const gchar* existing_stream_id = gst_structure_get_string(s, "stream-id");
      const gchar* existing_orig_stream_id = gst_structure_get_string(s, "orig-stream-id");
      if (existing_stream_id && *existing_stream_id &&
          (!existing_orig_stream_id || !*existing_orig_stream_id)) {
        gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, existing_stream_id, nullptr);
      }
    }
  }
  if (buffer_name_override.has_value()) {
    gst_structure_set(s, "buffer-name", G_TYPE_STRING, buffer_name_override->c_str(), nullptr);
  }
  if (timestamp_override.has_value()) {
    gst_structure_set(s, "timestamp", G_TYPE_UINT64, static_cast<guint64>(*timestamp_override),
                      nullptr);
  }
  if (origin_stage_id_override.has_value()) {
    gst_structure_set(s, "origin_stage_id", G_TYPE_STRING, origin_stage_id_override->c_str(),
                      nullptr);
  } else if (buffer_name_override.has_value()) {
    gst_structure_set(s, "origin_stage_id", G_TYPE_STRING, buffer_name_override->c_str(), nullptr);
  }
  if (origin_output_slot_override.has_value()) {
    gst_structure_set(s, "origin_output_slot", G_TYPE_INT,
                      static_cast<gint>(*origin_output_slot_override), nullptr);
  }
  return true;
#else
  (void)buffer;
  (void)frame_id_override;
  (void)input_seq_override;
  (void)orig_input_seq_override;
  (void)stream_id_override;
  (void)buffer_name_override;
  (void)timestamp_override;
  (void)origin_stage_id_override;
  (void)origin_output_slot_override;
  return false;
#endif
}

SampleTimingOverrides sample_timing_overrides_from_sample(const Sample& sample) {
  SampleTimingOverrides out;
  if (sample.frame_id >= 0) {
    out.frame_id = sample.frame_id;
  }
  if (sample.pts_ns >= 0) {
    out.pts_ns = static_cast<uint64_t>(sample.pts_ns);
  }
  if (sample.dts_ns >= 0) {
    out.dts_ns = static_cast<uint64_t>(sample.dts_ns);
  }
  if (sample.duration_ns >= 0) {
    out.duration_ns = static_cast<uint64_t>(sample.duration_ns);
  }
  return out;
}

bool write_sample_timing_to_gst_buffer(GstBuffer* buffer, const SampleTimingOverrides& timing) {
  if (!buffer) {
    return false;
  }

#if SIMA_HAS_SIMAAI_POOL
  if (auto* s = sima_meta_structure_for_legacy_write(buffer)) {
    (void)pipeline_internal::sample_timing_gst_detail::apply_to_buffer_header(buffer, timing);
    return pipeline_internal::sample_timing_gst_detail::write_to_structure(s, timing);
  }
#endif
  if (!gst_buffer_is_writable(buffer)) {
    return timing.empty();
  }
  // Keep the writable header-only behavior when GstSimaMeta is not registered.
  (void)pipeline_internal::sample_timing_gst_detail::apply_to_buffer_header(buffer, timing);
#if SIMA_HAS_SIMAAI_POOL
  return timing.empty();
#else
  return true;
#endif
}

void restore_sample_timing_from_gst_buffer(GstBuffer* buffer, Sample* out) {
  if (!buffer || !out) {
    return;
  }

  const bool debug_timing = pipeline_internal::sample_timing_debug_enabled();
  const GstClockTime pts = GST_BUFFER_PTS(buffer);
  const GstClockTime dts = GST_BUFFER_DTS(buffer);
  const GstClockTime dur = GST_BUFFER_DURATION(buffer);
  if (pts != GST_CLOCK_TIME_NONE) {
    out->pts_ns = static_cast<int64_t>(pts);
  }
  if (dts != GST_CLOCK_TIME_NONE) {
    out->dts_ns = static_cast<int64_t>(dts);
  }
  if (dur != GST_CLOCK_TIME_NONE) {
    out->duration_ns = static_cast<int64_t>(dur);
  }

  int64_t restored_pts = out->pts_ns;
  int64_t restored_dts = out->dts_ns;
  int64_t restored_dur = out->duration_ns;

#if SIMA_HAS_SIMAAI_POOL
  simaai::gst::TensorBufferSourceValues source;
  std::string source_error;
  if (!simaai::gst::tensor_buffer_read_source_values(buffer, &source, &source_error))
    throw std::runtime_error("Sample source metadata: " + source_error);
  using Values = simaai::gst::TensorBufferSourceValues;
  if (source.has(Values::FrameIdValid)) {
    // Match the existing public frame-ID policy; timing validity alone does
    // not replace stage sequence/correlation.
    out->frame_id =
        source.is_valid(Values::FrameIdValid) && source.has(Values::FrameId) && source.frame_id >= 0
            ? source.frame_id
            : -1;
  }
  const auto restore_time = [&](Values::Field validity, Values::Field field, std::uint64_t value,
                                std::int64_t& destination) {
    if (!source.has(validity))
      return;
    if (!source.is_valid(validity))
      destination = -1;
    else if (source.has(field) && value <= std::uint64_t(std::numeric_limits<int64_t>::max()))
      destination = static_cast<std::int64_t>(value);
    // Existing malformed valid timestamps retain their transport fallback.
  };
  restore_time(Values::PtsValid, Values::Pts, source.pts_ns, out->pts_ns);
  restore_time(Values::DtsValid, Values::Dts, source.dts_ns, out->dts_ns);
  restore_time(Values::DurationValid, Values::Duration, source.duration_ns, out->duration_ns);

#endif
  if (debug_timing) {
    std::fprintf(stderr,
                 "[SAMPLE_TIMING] restore buffer=%p meta=1 gst_pts=%llu pre_meta_pts=%lld "
                 "sample_pts=%lld gst_dts=%llu pre_meta_dts=%lld sample_dts=%lld gst_dur=%llu "
                 "pre_meta_dur=%lld sample_dur=%lld\n",
                 static_cast<void*>(buffer), static_cast<unsigned long long>(pts),
                 static_cast<long long>(restored_pts), static_cast<long long>(out->pts_ns),
                 static_cast<unsigned long long>(dts), static_cast<long long>(restored_dts),
                 static_cast<long long>(out->dts_ns), static_cast<unsigned long long>(dur),
                 static_cast<long long>(restored_dur), static_cast<long long>(out->duration_ns));
  }
}

namespace {
// An unused encoding is zero-filled, not an implicit identity. Never combine
// coefficients from different encodings to repair a partial transform.
const char* normalize_affine(const std::array<double, 6>& coefficients,
                             const std::array<double, 4>& alias,
                             std::optional<std::array<double, 6>>& matrix) {
  matrix.reset();
  if (coefficients != std::array<double, 6>{})
    matrix = coefficients;
  if (alias != std::array<double, 4>{}) {
    const std::array<double, 6> expanded{alias[0], 0., alias[2], 0., alias[1], alias[3]};
    if (matrix && *matrix != expanded)
      return "preprocess affine matrix and aliases disagree";
    matrix = expanded;
  }
  if (matrix &&
      (!std::all_of(matrix->begin(), matrix->end(), [](double v) { return std::isfinite(v); }) ||
       (*matrix)[0] <= 0 || (*matrix)[4] <= 0 || (*matrix)[1] != 0 || (*matrix)[3] != 0))
    return "preprocess affine requires finite positive axis-aligned scales without shear";
  return nullptr;
}
} // namespace

bool read_preprocess_source_rect(const GstStructure* fields, std::array<int, 4>& rect) {
  constexpr std::array names{"preproc_roi_x", "preproc_roi_y", "preproc_roi_width",
                             "preproc_roi_height"};
  int count = 0;
  rect = {};
  for (size_t i = 0; i < names.size(); ++i) {
    const auto* value = gst_structure_get_value(fields, names[i]);
    if (!value)
      continue;
    if (!G_VALUE_HOLDS_INT(value))
      return false;
    rect[i] = g_value_get_int(value);
    ++count;
  }
  return count == 0 ||
         (count == 4 && (rect == std::array<int, 4>{} || (rect[2] > 0 && rect[3] > 0)));
}

const char* read_preprocess_affine(const PreprocessRuntimeMeta& meta,
                                   std::optional<std::array<double, 6>>& matrix) {
  return normalize_affine(
      {meta.affine_m00, meta.affine_m01, meta.affine_m02, meta.affine_m10, meta.affine_m11,
       meta.affine_m12},
      {meta.affine_scale_x, meta.affine_scale_y, meta.affine_offset_x, meta.affine_offset_y},
      matrix);
}

bool write_simaai_preprocess_meta(GstBuffer* buffer, const PreprocessRuntimeMeta& meta) {
#if SIMA_HAS_SIMAAI_POOL
  const bool trace = pipeline_internal::preproc_meta_trace_enabled();
  if (!buffer)
    return false;
  if (const auto perm_error = validate_axis_perm_vector_local(meta.axis_perm, "preproc_axis_perm");
      perm_error.has_value()) {
    if (trace) {
      std::fprintf(stderr, "[PREPROC_META_TRACE] write failed: %s\n", perm_error->c_str());
    }
    return false;
  }
  if (const auto roi_error = validate_preprocess_roi_list_local(meta); roi_error.has_value()) {
    if (trace) {
      std::fprintf(stderr, "[PREPROC_META_TRACE] write failed: %s\n", roi_error->c_str());
    }
    return false;
  }
  std::optional<std::array<double, 6>> matrix;
  if (meta.source_rect != std::array<int, 4>{} &&
      (meta.has_roi_list() || meta.source_rect[2] <= 0 || meta.source_rect[3] <= 0))
    return false;
  if (read_preprocess_affine(meta, matrix))
    return false;
  const auto affine = matrix.value_or(std::array<double, 6>{});
  GstStructure* s = sima_meta_structure_for_legacy_write(buffer);
  if (!s) {
    if (trace) {
      std::fprintf(stderr,
                   "[PREPROC_META_TRACE] write failed: GstSimaMeta is not mutable "
                   "buffer=%p writable=%d has_meta=%d\n",
                   static_cast<void*>(buffer), gst_buffer_is_writable(buffer) ? 1 : 0,
                   sima_meta_find(buffer) ? 1 : 0);
    }
    return false;
  }
  // A direct write describes applied facts; only the ingress-template wrapper
  // below marks a prospective transform.
  gst_structure_remove_field(s, "preproc_ingress_template");
  gst_structure_set(
      s, "preproc_original_width", G_TYPE_INT, meta.original_width, "preproc_original_height",
      G_TYPE_INT, meta.original_height, "preproc_resized_width", G_TYPE_INT, meta.resized_width,
      "preproc_resized_height", G_TYPE_INT, meta.resized_height, "preproc_scaled_width", G_TYPE_INT,
      meta.scaled_width, "preproc_scaled_height", G_TYPE_INT, meta.scaled_height,
      "preproc_pad_left", G_TYPE_INT, meta.pad_left, "preproc_pad_right", G_TYPE_INT,
      meta.pad_right, "preproc_pad_top", G_TYPE_INT, meta.pad_top, "preproc_pad_bottom", G_TYPE_INT,
      meta.pad_bottom, "preproc_resize_mode", G_TYPE_STRING, meta.resize_mode.c_str(),
      "preproc_color_in", G_TYPE_STRING, meta.color_in.c_str(), "preproc_color_out", G_TYPE_STRING,
      meta.color_out.c_str(), "preproc_normalize", G_TYPE_BOOLEAN, meta.normalize,
      "preproc_quantize", G_TYPE_BOOLEAN, meta.quantize, "preproc_tessellate", G_TYPE_BOOLEAN,
      meta.tessellate, "preproc_affine_m00", G_TYPE_DOUBLE, affine[0], "preproc_affine_m01",
      G_TYPE_DOUBLE, affine[1], "preproc_affine_m02", G_TYPE_DOUBLE, affine[2],
      "preproc_affine_m10", G_TYPE_DOUBLE, affine[3], "preproc_affine_m11", G_TYPE_DOUBLE,
      affine[4], "preproc_affine_m12", G_TYPE_DOUBLE, affine[5], "preproc_affine_scale_x",
      G_TYPE_DOUBLE, affine[0], "preproc_affine_scale_y", G_TYPE_DOUBLE, affine[4],
      "preproc_affine_offset_x", G_TYPE_DOUBLE, affine[2], "preproc_affine_offset_y", G_TYPE_DOUBLE,
      affine[5], nullptr);
  if (!gst_structure_set_int_vector_field_local(s, "preproc_axis_perm", meta.axis_perm)) {
    if (trace) {
      std::fprintf(stderr, "[PREPROC_META_TRACE] write failed: axis_perm vector write failed\n");
    }
    return false;
  }
  if (!write_preprocess_roi_list_fields_local(s, meta)) {
    if (trace) {
      std::fprintf(stderr, "[PREPROC_META_TRACE] write failed: ROI field write failed\n");
    }
    return false;
  }
  return true;
#else
  (void)buffer;
  (void)meta;
  return false;
#endif
}

bool merge_simaai_preprocess_axis_perm(GstBuffer* buffer, const std::vector<int>& axis_perm) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return false;
  if (const auto perm_error = validate_axis_perm_vector_local(axis_perm, "preproc_axis_perm");
      perm_error.has_value()) {
    return false;
  }
  GstStructure* s = sima_meta_structure_for_legacy_write(buffer);
  if (!s) {
    return false;
  }
  return gst_structure_set_int_vector_field_local(s, "preproc_axis_perm", axis_perm);
#else
  (void)buffer;
  (void)axis_perm;
  return false;
#endif
}

namespace {
PreprocessRuntimeMeta
preprocess_from_compact_facts(const simaai::gst::TensorBufferPreprocessFacts& facts) {
  auto integer = [](std::int64_t value) {
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
      throw std::runtime_error("compact preprocess fact exceeds Core integer range");
    return static_cast<int>(value);
  };
  auto count = [&](std::uint64_t value) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("compact preprocess count exceeds Core integer range");
    return static_cast<int>(value);
  };
  PreprocessRuntimeMeta meta;
  meta.original_width = integer(facts.original_width);
  meta.original_height = integer(facts.original_height);
  meta.resized_width = integer(facts.resized_width);
  meta.resized_height = integer(facts.resized_height);
  meta.scaled_width = integer(facts.placed[2]);
  meta.scaled_height = integer(facts.placed[3]);
  meta.pad_left = integer(facts.placed[0]);
  meta.pad_top = integer(facts.placed[1]);
  meta.pad_right = integer(facts.resized_width - facts.placed[0] - facts.placed[2]);
  meta.pad_bottom = integer(facts.resized_height - facts.placed[1] - facts.placed[3]);
  meta.resize_mode = facts.resize_mode;
  meta.color_in = facts.color_in;
  meta.color_out = facts.color_out;
  meta.normalize = facts.normalize;
  meta.quantize = facts.quantize;
  meta.tessellate = facts.tessellate;
  meta.affine_m00 = meta.affine_scale_x = facts.affine[0];
  meta.affine_m01 = facts.affine[1];
  meta.affine_m02 = meta.affine_offset_x = facts.affine[2];
  meta.affine_m10 = facts.affine[3];
  meta.affine_m11 = meta.affine_scale_y = facts.affine[4];
  meta.affine_m12 = meta.affine_offset_y = facts.affine[5];
  if (facts.roi_list) {
    meta.roi_list_enabled = true;
    meta.roi_input_batch_size = integer(facts.input_batch);
    meta.roi_capacity = integer(facts.capacity);
    meta.roi_valid_count = count(facts.counts[1]);
    meta.roi_input_count = count(facts.counts[0]);
    meta.roi_dropped_invalid = count(facts.counts[2]);
    meta.roi_dropped_overflow = count(facts.counts[3]);
    meta.roi_source_stride_bytes = integer(facts.source_stride);
    meta.roi_pad_value = facts.pad;
    const auto n = facts.roi_batch_indices.size();
    if (facts.roi_rects.size() != n * 4 || facts.roi_affines.size() != n * 6)
      throw std::runtime_error("compact preprocess ROI list has inconsistent extents");
    meta.rois.reserve(n);
    meta.roi_affines.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      meta.rois.push_back({integer(facts.roi_batch_indices[i]), integer(facts.roi_rects[i * 4]),
                           integer(facts.roi_rects[i * 4 + 1]), integer(facts.roi_rects[i * 4 + 2]),
                           integer(facts.roi_rects[i * 4 + 3])});
      meta.roi_affines.push_back({facts.roi_affines[i * 6], facts.roi_affines[i * 6 + 1],
                                  facts.roi_affines[i * 6 + 2], facts.roi_affines[i * 6 + 3],
                                  facts.roi_affines[i * 6 + 4], facts.roi_affines[i * 6 + 5]});
    }
  } else if (facts.has_roi) {
    meta.roi_list_enabled = true;
    meta.rois.push_back({integer(facts.source_index), integer(facts.primary[0]),
                         integer(facts.primary[1]), integer(facts.primary[2]),
                         integer(facts.primary[3])});
    meta.roi_capacity = meta.roi_valid_count = meta.roi_input_count = 1;
    meta.roi_input_batch_size = integer(facts.source_index + 1);
  }
  if (!facts.roi_list && !facts.has_roi)
    std::transform(facts.primary.begin(), facts.primary.end(), meta.source_rect.begin(), integer);
  if (facts.roi_list || facts.has_roi) {
    meta.roi_source_width = meta.original_width;
    meta.roi_source_height = meta.original_height;
    if (auto error = validate_preprocess_roi_list_local(meta))
      throw std::runtime_error("compact preprocess ROI facts: " + *error);
  }
  return meta;
}
} // namespace

const char* read_preprocess_affine(const GstStructure* fields,
                                   std::optional<std::array<double, 6>>& matrix) {
  constexpr std::array affine_matrix_names{"preproc_affine_m00", "preproc_affine_m01",
                                           "preproc_affine_m02", "preproc_affine_m10",
                                           "preproc_affine_m11", "preproc_affine_m12"};
  constexpr std::array affine_alias_names{"preproc_affine_scale_x", "preproc_affine_scale_y",
                                          "preproc_affine_offset_x", "preproc_affine_offset_y"};
  // Some producers only provide scale and offset. Read each field once and
  // accept either complete encoding, never a mixture of values and defaults.
  const auto read = [&](const auto& names, auto& values, bool& present) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
      const auto* field = gst_structure_get_value(fields, names[i]);
      if (!field)
        continue;
      if (!G_VALUE_HOLDS_DOUBLE(field))
        return false;
      values[i] = g_value_get_double(field);
      ++count;
    }
    present = count != 0;
    return !present || count == names.size();
  };

  matrix.reset();
  std::array<double, 6> coefficients{};
  std::array<double, 4> alias{};
  bool has_matrix = false, has_alias = false;
  if (!read(affine_matrix_names, coefficients, has_matrix))
    return "preprocess affine matrix is partial or has invalid field types";
  if (!read(affine_alias_names, alias, has_alias))
    return "preprocess affine aliases are partial or have invalid field types";
  return normalize_affine(coefficients, alias, matrix);
}

namespace {
// A malformed affine is still present. Never hide it by attaching a template.
bool has_frame_geometry(const GstStructure* fields) {
  if (!fields)
    return false;
  if (gst_structure_has_field(fields, "preproc_original_width") ||
      gst_structure_has_field(fields, "preproc_original_height"))
    return true;
  for (int i = 0; i < gst_structure_n_fields(fields); ++i) {
    const std::string_view field = gst_structure_nth_field_name(fields, i);
    if (field.starts_with("preproc_affine_"))
      return true;
  }
  return false;
}
} // namespace

std::optional<PreprocessRuntimeMeta> read_simaai_preprocess_meta(GstBuffer* buffer) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return std::nullopt;
  std::string compact_error;
  const auto* frame = simaai::gst::tensor_buffer_frame_metadata(buffer, &compact_error);
  if (!compact_error.empty())
    throw std::runtime_error("compact frame metadata: " + compact_error);
  if (frame) {
    const auto* facts = simaai::gst::tensor_buffer_preprocess_facts(frame->preprocess);
    return facts ? std::optional<PreprocessRuntimeMeta>(preprocess_from_compact_facts(*facts))
                 : std::nullopt;
  }
  GstCustomMeta* custom = sima_meta_find(buffer);
  GstStructure* s = custom ? gst_custom_meta_get_structure(custom) : nullptr;
  if (!has_frame_geometry(s))
    return std::nullopt;

  PreprocessRuntimeMeta meta;
  if (!gst_structure_get_int(s, "preproc_original_width", &meta.original_width) ||
      !gst_structure_get_int(s, "preproc_original_height", &meta.original_height) ||
      meta.original_width <= 0 || meta.original_height <= 0)
    throw std::runtime_error("preprocess geometry requires positive original dimensions");

  gst_structure_get_int(s, "preproc_resized_width", &meta.resized_width);
  gst_structure_get_int(s, "preproc_resized_height", &meta.resized_height);
  gst_structure_get_int(s, "preproc_scaled_width", &meta.scaled_width);
  gst_structure_get_int(s, "preproc_scaled_height", &meta.scaled_height);
  gst_structure_get_int(s, "preproc_pad_left", &meta.pad_left);
  gst_structure_get_int(s, "preproc_pad_right", &meta.pad_right);
  gst_structure_get_int(s, "preproc_pad_top", &meta.pad_top);
  gst_structure_get_int(s, "preproc_pad_bottom", &meta.pad_bottom);

  const char* resize_mode = gst_structure_get_string(s, "preproc_resize_mode");
  const char* color_in = gst_structure_get_string(s, "preproc_color_in");
  const char* color_out = gst_structure_get_string(s, "preproc_color_out");
  if (resize_mode)
    meta.resize_mode = resize_mode;
  if (color_in)
    meta.color_in = color_in;
  if (color_out)
    meta.color_out = color_out;
  if (!gst_structure_has_field(s, "preproc_axis_perm")) {
    meta.axis_perm.clear();
  } else {
    if (!gst_structure_get_int_vector_field_local(s, "preproc_axis_perm", &meta.axis_perm)) {
      return std::nullopt;
    }
    if (const auto perm_error =
            validate_axis_perm_vector_local(meta.axis_perm, "preproc_axis_perm");
        perm_error.has_value()) {
      return std::nullopt;
    }
  }

  gboolean normalize = FALSE;
  gboolean quantize = FALSE;
  gboolean tessellate = FALSE;
  if (gst_structure_get_boolean(s, "preproc_normalize", &normalize)) {
    meta.normalize = normalize == TRUE;
  }
  if (gst_structure_get_boolean(s, "preproc_quantize", &quantize)) {
    meta.quantize = quantize == TRUE;
  }
  if (gst_structure_get_boolean(s, "preproc_tessellate", &tessellate)) {
    meta.tessellate = tessellate == TRUE;
  }

  std::optional<std::array<double, 6>> matrix;
  if (const char* error = read_preprocess_affine(s, matrix))
    throw std::runtime_error(error);
  if (matrix) {
    meta.affine_m00 = meta.affine_scale_x = (*matrix)[0];
    meta.affine_m01 = (*matrix)[1];
    meta.affine_m02 = meta.affine_offset_x = (*matrix)[2];
    meta.affine_m10 = (*matrix)[3];
    meta.affine_m11 = meta.affine_scale_y = (*matrix)[4];
    meta.affine_m12 = meta.affine_offset_y = (*matrix)[5];
  }
  if (gst_structure_has_preprocess_roi_list_fields_local(s)) {
    if (!gst_structure_read_preprocess_roi_list_fields_local(s, &meta)) {
      throw std::runtime_error("invalid preprocess ROI list");
    }
  }
  if (!meta.roi_list_enabled && !gst_structure_read_legacy_preprocess_roi_fields_local(s, &meta)) {
    throw std::runtime_error("invalid preprocess source rectangle");
  }
  return meta;
#else
  (void)buffer;
  return std::nullopt;
#endif
}

bool has_simaai_preprocess_meta(GstBuffer* buffer) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return false;
  std::string error;
  if (const auto* frame = simaai::gst::tensor_buffer_frame_metadata(buffer, &error))
    return simaai::gst::tensor_buffer_preprocess_facts(frame->preprocess) != nullptr;
  if (!error.empty())
    return true;
  auto* custom = sima_meta_find(buffer);
  const auto* fields = custom ? gst_custom_meta_get_structure(custom) : nullptr;
  return has_frame_geometry(fields);
#else
  (void)buffer;
  return false;
#endif
}

bool preprocess_affine_covers_image(const std::array<double, 6>& a, int original_width,
                                    int original_height, const std::array<std::int64_t, 4>& placed,
                                    double tolerance) {
  if (!std::all_of(a.begin(), a.end(), [](double value) { return std::isfinite(value); }) ||
      a[1] != 0. || a[3] != 0. || a[0] <= 0. || a[4] <= 0. || placed[2] < 1 || placed[3] < 1)
    return false;
  // Where an original image edge lands on the canvas, against the placed rectangle's edge.
  const auto lands = [tolerance](double scale, double offset, double edge, std::int64_t expected) {
    return std::abs((edge - offset) / scale - double(expected)) <= tolerance + 1e-6;
  };
  return lands(a[0], a[2], 0., placed[0]) &&
         lands(a[0], a[2], original_width, placed[0] + placed[2]) &&
         lands(a[4], a[5], 0., placed[1]) &&
         lands(a[4], a[5], original_height, placed[1] + placed[3]);
}
bool PreprocessHeads::add(int w, int h, const std::array<std::int64_t, 4>& placement,
                          const std::optional<std::array<double, 6>>& affine, bool is_partial) {
  if (width && (width != w || height != h))
    return false;
  width = w;
  height = h;
  if (placement[2] > 0 && placement[3] > 0) {
    if (placed[2] && placed != placement)
      return false;
    placed = placement;
  }
  if (matrix && affine && matrix != affine)
    return false;
  if (affine)
    matrix = affine;
  else
    missing = true;
  partial |= is_partial;
  return true;
}

bool PreprocessHeads::consistent(bool requires_affine) const {
  if (!missing || !matrix)
    return true;
  // Placement and affine can come from different heads. Check coverage only
  // after merging, so no permutation of three or more heads hides a crop.
  return !requires_affine && !partial &&
         (!placed[2] || preprocess_affine_covers_image(*matrix, width, height, placed, 1.5));
}

const char* PreprocessHeads::collect(std::optional<PreprocessRuntimeMeta>& merged,
                                     const PreprocessRuntimeMeta& head) {
  std::optional<std::array<double, 6>> mapping;
  if (const char* error = read_preprocess_affine(head, mapping))
    return error;
  const bool window =
      head.source_rect != std::array<int, 4>{} &&
      head.source_rect != std::array<int, 4>{0, 0, head.original_width, head.original_height};
  const bool off_center = head.resize_mode == "letterbox" &&
                          (std::abs(std::int64_t(head.pad_left) - head.pad_right) > 1 ||
                           std::abs(std::int64_t(head.pad_top) - head.pad_bottom) > 1);
  const bool had_mapping = matrix.has_value();
  if (!add(head.original_width, head.original_height,
           {head.pad_left, head.pad_top,
            head.scaled_width > 0 ? head.scaled_width : head.resized_width,
            head.scaled_height > 0 ? head.scaled_height : head.resized_height},
           mapping, window || head.has_roi_list() || head.resize_mode == "crop" || off_center))
    return "tensor heads disagree on preprocess geometry";
  if (!merged) {
    merged = head;
    return nullptr;
  }
  auto& image = *merged;
  if (!image.resize_mode.empty() && !head.resize_mode.empty() &&
      image.resize_mode != head.resize_mode)
    return "tensor heads disagree on resize mode";
  if (!had_mapping && mapping) {
    image.affine_m00 = image.affine_scale_x = (*mapping)[0];
    image.affine_m02 = image.affine_offset_x = (*mapping)[2];
    image.affine_m11 = image.affine_scale_y = (*mapping)[4];
    image.affine_m12 = image.affine_offset_y = (*mapping)[5];
  }
  if (image.resize_mode.empty())
    image.resize_mode = head.resize_mode;
  if (image.source_rect == std::array<int, 4>{})
    image.source_rect = head.source_rect;
  if (head.source_rect != std::array<int, 4>{} && image.source_rect != head.source_rect)
    return "tensor heads disagree on source rectangle";
  if (!image.scaled_width && !image.resized_width) {
    image.resized_width = head.resized_width;
    image.resized_height = head.resized_height;
    image.scaled_width = head.scaled_width;
    image.scaled_height = head.scaled_height;
  }
  // A head may publish padding without scaled dimensions. Do not let an
  // otherwise empty head clear that evidence when packing the tensor set.
  const auto padding = [](const PreprocessRuntimeMeta& m) {
    return std::array{m.pad_left, m.pad_top, m.pad_right, m.pad_bottom};
  };
  if (padding(head) != std::array<int, 4>{}) {
    if (padding(image) != std::array<int, 4>{} && padding(image) != padding(head))
      return "tensor heads disagree on padding";
    image.pad_left = head.pad_left;
    image.pad_top = head.pad_top;
    image.pad_right = head.pad_right;
    image.pad_bottom = head.pad_bottom;
  }
  return nullptr;
}

bool copy_simaai_preprocess_meta(GstBuffer* dst, GstBuffer* src, std::string* err) {
#if SIMA_HAS_SIMAAI_POOL
  if (!dst || !src) {
    if (err)
      *err = "copy preprocess metadata: missing source/destination buffer";
    return false;
  }
  std::optional<PreprocessRuntimeMeta> meta;
  try {
    meta = read_simaai_preprocess_meta(src);
  } catch (const std::runtime_error& error) {
    if (err)
      *err = error.what();
    return false;
  }
  if (!meta.has_value()) {
    if (err)
      *err = "copy preprocess metadata: source buffer has no valid preprocess metadata";
    return false;
  }
  // Snapshot origin before writing: source and destination may be the same envelope.
  auto* source = sima_meta_find(src);
  gboolean prospective = FALSE;
  if (source)
    gst_structure_get_boolean(gst_custom_meta_get_structure(source), "preproc_ingress_template",
                              &prospective);
  if (!write_simaai_preprocess_meta(dst, *meta)) {
    if (err)
      *err = "copy preprocess metadata: failed to write GstSimaMeta fields";
    return false;
  }
  // Copying metadata does not execute its prospective preprocessing policy.
  if (prospective) {
    auto* target = sima_meta_find(dst);
    gst_structure_set(gst_custom_meta_get_structure(target), "preproc_ingress_template",
                      G_TYPE_BOOLEAN, TRUE, nullptr);
  }
  return true;
#else
  (void)dst;
  (void)src;
  if (err)
    *err = "copy preprocess metadata: GstSimaMeta is unavailable in this build";
  return false;
#endif
}

std::optional<std::string>
validate_simaai_preprocess_meta_required_fields(GstBuffer* buffer,
                                                const std::vector<std::string>& required_fields,
                                                PreprocessRuntimeMeta* out_meta) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer) {
    return std::string("missing GstBuffer while reading preprocess metadata");
  }
  GstCustomMeta* custom = sima_meta_find(buffer);
  GstStructure* s = custom ? gst_custom_meta_get_structure(custom) : nullptr;
  if (!s) {
    return std::string("missing GstSimaMeta on input buffer");
  }

  auto require_int = [&](const char* field, bool positive) -> std::optional<std::string> {
    int value = 0;
    if (!gst_structure_get_int(s, field, &value)) {
      return std::string("missing or invalid int preprocess metadata field '") + field + "'";
    }
    if (positive && value <= 0) {
      return std::string("invalid preprocess metadata field '") + field + "' (must be > 0)";
    }
    return std::nullopt;
  };
  auto require_bool = [&](const char* field) -> std::optional<std::string> {
    gboolean value = FALSE;
    if (!gst_structure_get_boolean(s, field, &value)) {
      return std::string("missing or invalid bool preprocess metadata field '") + field + "'";
    }
    return std::nullopt;
  };
  auto require_string = [&](const char* field) -> std::optional<std::string> {
    const char* value = gst_structure_get_string(s, field);
    if (!value) {
      return std::string("missing or invalid string preprocess metadata field '") + field + "'";
    }
    return std::nullopt;
  };
  auto require_int_list = [&](const char* field) -> std::optional<std::string> {
    std::vector<int> values;
    if (!gst_structure_get_int_vector_field_local(s, field, &values)) {
      return std::string("missing or invalid int-list preprocess metadata field '") + field + "'";
    }
    if (std::string(field) == "preproc_axis_perm") {
      return validate_axis_perm_vector_local(values, field);
    }
    return std::nullopt;
  };
  auto require_double_list = [&](const char* field) -> std::optional<std::string> {
    std::vector<double> values;
    if (!gst_structure_get_double_vector_field_local(s, field, &values)) {
      return std::string("missing or invalid double-list preprocess metadata field '") + field +
             "'";
    }
    return std::nullopt;
  };

  bool affine_checked = false;
  for (const auto& field : required_fields) {
    if (field.starts_with("preproc_affine_")) {
      if (!affine_checked) {
        std::optional<std::array<double, 6>> matrix;
        if (const char* error = read_preprocess_affine(s, matrix))
          return error;
        if (!matrix)
          return "missing required preprocess affine";
        affine_checked = true;
      }
      continue;
    }
    if (field.empty())
      continue;
    if (!gst_structure_has_field(s, field.c_str())) {
      return std::string("missing required preprocess metadata field '") + field + "'";
    }

    std::optional<std::string> err;
    if (field == "preproc_original_width" || field == "preproc_original_height" ||
        field == "preproc_resized_width" || field == "preproc_resized_height" ||
        field == "preproc_scaled_width" || field == "preproc_scaled_height") {
      err = require_int(field.c_str(), /*positive=*/true);
    } else if (field == "preproc_pad_left" || field == "preproc_pad_right" ||
               field == "preproc_pad_top" || field == "preproc_pad_bottom") {
      err = require_int(field.c_str(), /*positive=*/false);
    } else if (field == "preproc_resize_mode" || field == "preproc_color_in" ||
               field == "preproc_color_out") {
      err = require_string(field.c_str());
    } else if (field == "preproc_axis_perm") {
      err = require_int_list(field.c_str());
    } else if (field == "preproc_normalize" || field == "preproc_quantize" ||
               field == "preproc_tessellate") {
      err = require_bool(field.c_str());
    } else if (field == "preproc_roi_list_enable" || field == "preproc_roi_enable") {
      err = require_bool(field.c_str());
    } else if (field == "preproc_roi_batch_indices" || field == "preproc_roi_rects") {
      err = require_int_list(field.c_str());
    } else if (field == "preproc_roi_affines") {
      err = require_double_list(field.c_str());
    } else if (field == "preproc_roi_count" || field == "preproc_roi_batch_index" ||
               field == "preproc_roi_x" || field == "preproc_roi_y" ||
               field == "preproc_roi_width" || field == "preproc_roi_height" ||
               field == "preproc_roi_input_batch_size" || field == "preproc_roi_capacity" ||
               field == "preproc_valid_batch_count" || field == "preproc_roi_input_count" ||
               field == "preproc_roi_dropped_invalid" || field == "preproc_roi_dropped_overflow" ||
               field == "preproc_roi_source_width" || field == "preproc_roi_source_height" ||
               field == "preproc_roi_source_stride_bytes" || field == "preproc_roi_pad_value") {
      const bool positive = field == "preproc_roi_width" || field == "preproc_roi_height" ||
                            field == "preproc_roi_source_width" ||
                            field == "preproc_roi_source_height" ||
                            field == "preproc_roi_source_stride_bytes";
      err = require_int(field.c_str(), positive);
    }

    if (err.has_value()) {
      return err;
    }
  }

  std::optional<PreprocessRuntimeMeta> parsed;
  try {
    parsed = read_simaai_preprocess_meta(buffer);
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  if (!parsed.has_value()) {
    return std::string("preprocess metadata exists but failed semantic validation");
  }
  if (out_meta) {
    *out_meta = *parsed;
  }
  return std::nullopt;
#else
  (void)buffer;
  (void)required_fields;
  (void)out_meta;
  return std::string("GstSimaMeta is unavailable in this build");
#endif
}

std::optional<PreprocessRuntimeMeta>
make_simaai_preprocess_meta_from_template(const InputOptions& opt, int input_width,
                                          int input_height) {
  if (!opt.preprocess_meta.has_value() || !opt.preprocess_meta->enabled)
    return std::nullopt;
  if (input_width <= 0 || input_height <= 0)
    return std::nullopt;

  const PreprocessMetaTemplate& tmpl = *opt.preprocess_meta;
  PreprocessRuntimeMeta meta;
  meta.original_width = input_width;
  meta.original_height = input_height;
  meta.color_in = tmpl.color_in;
  meta.color_out = tmpl.color_out;
  meta.axis_perm = tmpl.axis_perm;
  meta.normalize = tmpl.normalize;
  meta.quantize = tmpl.quantize;
  meta.tessellate = tmpl.tessellate;
  meta.roi_list_enabled = tmpl.roi_list_enabled;
  meta.rois = tmpl.rois;
  meta.roi_input_batch_size = tmpl.roi_input_batch_size;
  meta.roi_source_width = tmpl.roi_source_width > 0 ? tmpl.roi_source_width : input_width;
  meta.roi_source_height = tmpl.roi_source_height > 0 ? tmpl.roi_source_height : input_height;
  const int input_depth = opt.depth > 0 ? opt.depth : 1;
  meta.roi_source_stride_bytes =
      tmpl.roi_source_stride_bytes > 0 ? tmpl.roi_source_stride_bytes : input_width * input_depth;
  meta.roi_pad_value = tmpl.roi_pad_value;
  if (meta.has_roi_list()) {
    meta.roi_capacity = static_cast<int>(meta.rois.size());
    meta.roi_valid_count = static_cast<int>(meta.rois.size());
    meta.roi_input_count = static_cast<int>(meta.rois.size());
  }

  const int target_w = (tmpl.target_width > 0) ? tmpl.target_width : input_width;
  const int target_h = (tmpl.target_height > 0) ? tmpl.target_height : input_height;
  meta.resized_width = target_w;
  meta.resized_height = target_h;
  meta.scaled_width = (tmpl.scaled_width > 0) ? tmpl.scaled_width : target_w;
  meta.scaled_height = (tmpl.scaled_height > 0) ? tmpl.scaled_height : target_h;
  meta.resize_mode = tmpl.resize_mode.empty() ? "none" : tmpl.resize_mode;

  const std::string mode = upper_copy(meta.resize_mode);
  if (mode == "LETTERBOX") {
    const double sx = static_cast<double>(target_w) / static_cast<double>(input_width);
    const double sy = static_cast<double>(target_h) / static_cast<double>(input_height);
    const double scale = std::min(sx, sy);
    meta.scaled_width = std::max(1, static_cast<int>(std::llround(input_width * scale)));
    meta.scaled_height = std::max(1, static_cast<int>(std::llround(input_height * scale)));
    meta.pad_left = std::max(0, (target_w - meta.scaled_width) / 2);
    meta.pad_top = std::max(0, (target_h - meta.scaled_height) / 2);
    meta.pad_right = std::max(0, target_w - meta.scaled_width - meta.pad_left);
    meta.pad_bottom = std::max(0, target_h - meta.scaled_height - meta.pad_top);
    const double inv = (scale > 0.0) ? (1.0 / scale) : 1.0;
    meta.affine_m00 = inv;
    meta.affine_m01 = 0.0;
    meta.affine_m02 = -static_cast<double>(meta.pad_left) * inv;
    meta.affine_m10 = 0.0;
    meta.affine_m11 = inv;
    meta.affine_m12 = -static_cast<double>(meta.pad_top) * inv;
    meta.affine_scale_x = inv;
    meta.affine_scale_y = inv;
    meta.affine_offset_x = meta.affine_m02;
    meta.affine_offset_y = meta.affine_m12;
  } else if (mode == "STRETCH") {
    const double sx = static_cast<double>(target_w) / static_cast<double>(input_width);
    const double sy = static_cast<double>(target_h) / static_cast<double>(input_height);
    const double inv_x = (sx > 0.0) ? (1.0 / sx) : 1.0;
    const double inv_y = (sy > 0.0) ? (1.0 / sy) : 1.0;
    meta.pad_left = meta.pad_right = meta.pad_top = meta.pad_bottom = 0;
    meta.affine_m00 = inv_x;
    meta.affine_m01 = 0.0;
    meta.affine_m02 = 0.0;
    meta.affine_m10 = 0.0;
    meta.affine_m11 = inv_y;
    meta.affine_m12 = 0.0;
    meta.affine_scale_x = inv_x;
    meta.affine_scale_y = inv_y;
    meta.affine_offset_x = 0.0;
    meta.affine_offset_y = 0.0;
  } else if (mode == "CROP") {
    const double sx = static_cast<double>(target_w) / static_cast<double>(input_width);
    const double sy = static_cast<double>(target_h) / static_cast<double>(input_height);
    const double scale = std::max(sx, sy);
    const int scaled_w = std::max(1, static_cast<int>(std::llround(input_width * scale)));
    const int scaled_h = std::max(1, static_cast<int>(std::llround(input_height * scale)));
    const int crop_left = std::max(0, (scaled_w - target_w) / 2);
    const int crop_top = std::max(0, (scaled_h - target_h) / 2);
    const double inv = (scale > 0.0) ? (1.0 / scale) : 1.0;
    meta.scaled_width = scaled_w;
    meta.scaled_height = scaled_h;
    meta.pad_left = meta.pad_right = meta.pad_top = meta.pad_bottom = 0;
    meta.affine_m00 = inv;
    meta.affine_m01 = 0.0;
    meta.affine_m02 = static_cast<double>(crop_left) * inv;
    meta.affine_m10 = 0.0;
    meta.affine_m11 = inv;
    meta.affine_m12 = static_cast<double>(crop_top) * inv;
    meta.affine_scale_x = inv;
    meta.affine_scale_y = inv;
    meta.affine_offset_x = meta.affine_m02;
    meta.affine_offset_y = meta.affine_m12;
  } else {
    meta.pad_left = meta.pad_right = meta.pad_top = meta.pad_bottom = 0;
    meta.affine_m00 = 1.0;
    meta.affine_m01 = 0.0;
    meta.affine_m02 = 0.0;
    meta.affine_m10 = 0.0;
    meta.affine_m11 = 1.0;
    meta.affine_m12 = 0.0;
    meta.affine_scale_x = 1.0;
    meta.affine_scale_y = 1.0;
    meta.affine_offset_x = 0.0;
    meta.affine_offset_y = 0.0;
  }

  return meta;
}

bool apply_simaai_preprocess_meta_template(GstBuffer* buffer, const InputOptions& opt,
                                           int input_width, int input_height) {
  if (!buffer)
    return false;
  const auto meta = make_simaai_preprocess_meta_from_template(opt, input_width, input_height);
  if (!meta.has_value())
    return false;
  if (!write_simaai_preprocess_meta(buffer, *meta))
    return false;
  auto* custom = sima_meta_find(buffer);
  if (!custom)
    return false;
  // Model/Stage ingress templates describe work still to execute, not spatial
  // provenance of the raw pixels. Never compose their affine a second time.
  gst_structure_set(gst_custom_meta_get_structure(custom), "preproc_ingress_template",
                    G_TYPE_BOOLEAN, TRUE, nullptr);
  return true;
}

GstBuffer* attach_simaai_meta_inplace(GstBuffer* buffer, const InputOptions& opt,
                                      InputBufferPoolGuard& guard, const char* label,
                                      const std::optional<int64_t>& frame_id_override,
                                      const StreamIdOverride& stream_id_override,
                                      const BufferNameOverride& buffer_name_override) {
#if SIMA_HAS_SIMAAI_POOL
  if (!buffer)
    return nullptr;
  buffer = gst_buffer_make_writable(buffer);
  if (!buffer)
    return nullptr;
  const std::string name = buffer_name_override.value.value_or(opt.buffer_name);
  dump_sima_meta(buffer, label);

  // GstCustomMeta ties structure writability to its containing GstBuffer.
  // make_writable above already copies a shared envelope; retain its metadata
  // here instead of snapshotting and copying every field a second time.
  GstStructure* s = sima_meta_structure_for_write(buffer, SimaMetaWrite::AddIfMissing);
  if (!s) {
    std::fprintf(stderr, "[DBG] %s GstSimaMeta add failed\n", label ? label : "buffer");
    return buffer;
  }
  const gint64 frame_id = frame_id_override.has_value()
                              ? static_cast<gint64>(*frame_id_override)
                              : static_cast<gint64>(next_input_frame_id());
  gst_structure_set(s, "buffer-id", G_TYPE_INT64, static_cast<gint64>(0), "buffer-name",
                    G_TYPE_STRING, name.c_str(), "buffer-offset", G_TYPE_INT64,
                    static_cast<gint64>(0), "frame-id", G_TYPE_INT64, frame_id, "orig-input-seq",
                    G_TYPE_INT64, frame_id, "timestamp", G_TYPE_UINT64, static_cast<guint64>(0),
                    nullptr);
  if (stream_id_override.value.has_value()) {
    if (!stream_id_override.value->empty()) {
      gst_structure_set(s, "stream-id", G_TYPE_STRING, stream_id_override.value->c_str(),
                        "orig-stream-id", G_TYPE_STRING, stream_id_override.value->c_str(),
                        nullptr);
    } else {
      const gchar* existing_stream_id = gst_structure_get_string(s, "stream-id");
      const gchar* existing_orig_stream_id = gst_structure_get_string(s, "orig-stream-id");
      if (existing_stream_id && *existing_stream_id &&
          (!existing_orig_stream_id || !*existing_orig_stream_id)) {
        gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, existing_stream_id, nullptr);
      }
    }
  } else {
    const gchar* existing_stream_id = gst_structure_get_string(s, "stream-id");
    const gchar* existing_orig_stream_id = gst_structure_get_string(s, "orig-stream-id");
    if (existing_stream_id && *existing_stream_id) {
      if (!existing_orig_stream_id || !*existing_orig_stream_id) {
        gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, existing_stream_id, nullptr);
      }
    } else {
      gst_structure_set(s, "stream-id", G_TYPE_STRING, "0", "orig-stream-id", G_TYPE_STRING, "0",
                        nullptr);
    }
  }
  dump_sima_meta(buffer, label);
  return buffer;
#else
  (void)buffer;
  (void)opt;
  (void)guard;
  (void)label;
  return buffer;
#endif
}

} // namespace simaai::neat
