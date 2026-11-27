#include <simaai/scheduler/client/tensor_buffer.h>
#include <simaai/scheduler/client/memory_access.h>
// src/pipeline/internal/SampleUtil.cpp
#include "pipeline/internal/SampleUtil.h"
#include "gst/GstSampleAttributes.h"

#include "InputStreamUtil.h"
#include "pipeline/internal/GstDataAdapter.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/HolderLoanGate.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/SimaaiGstCompat.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/TensorUtil.h"

#include <gst/gst.h>
#include <gst/allocators/gstdmabuf.h>
#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace simaai::neat::pipeline_internal {

const char* storage_kind_name(simaai::neat::StorageKind kind);

namespace {

constexpr const char* kSampleMetaName = "GstSimaSampleMeta";

const char* plane_role_name(simaai::neat::PlaneRole role) {
  switch (role) {
  case simaai::neat::PlaneRole::Y:
    return "Y";
  case simaai::neat::PlaneRole::U:
    return "U";
  case simaai::neat::PlaneRole::V:
    return "V";
  case simaai::neat::PlaneRole::UV:
    return "UV";
  case simaai::neat::PlaneRole::Unknown:
  default:
    return "Unknown";
  }
}

std::string join_dims(const std::vector<int64_t>& dims, char sep) {
  std::ostringstream ss;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i)
      ss << sep;
    ss << dims[i];
  }
  return ss.str();
}

bool sample_debug_enabled() {
  return env_bool("SIMA_SAMPLE_DEBUG", false);
}

bool sample_bytes_enabled() {
  return env_bool("SIMA_SAMPLE_BYTES", false);
}

struct TensorBufferRuntimeSidecar {
  std::weak_ptr<const TensorBuffer> owner;
  bool has_producer_stream_lifetime = false;
  std::weak_ptr<void> producer_stream_lifetime;
  bool holder_loan_release_attached = false;
  std::weak_ptr<void> zero_copy_loan;
  std::vector<RealtimeFrameCredit> realtime_frame_credits;
};

std::mutex& tensor_buffer_sidecar_mutex() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<const TensorBuffer*, TensorBufferRuntimeSidecar>& tensor_buffer_sidecars() {
  static std::unordered_map<const TensorBuffer*, TensorBufferRuntimeSidecar> sidecars;
  return sidecars;
}

void prune_expired_tensor_buffer_sidecars_locked() {
  auto& sidecars = tensor_buffer_sidecars();
  for (auto it = sidecars.begin(); it != sidecars.end();) {
    const auto owner = it->second.owner.lock();
    if (!owner || owner.get() != it->first) {
      it = sidecars.erase(it);
    } else {
      ++it;
    }
  }
}

void maybe_prune_expired_tensor_buffer_sidecars_locked() {
  static std::size_t insertions_since_prune = 0;
  constexpr std::size_t kPruneInterval = 512;
  constexpr std::size_t kPruneSizeFloor = 1024;
  auto& sidecars = tensor_buffer_sidecars();
  ++insertions_since_prune;
  if (sidecars.size() < kPruneSizeFloor && insertions_since_prune < kPruneInterval) {
    return;
  }
  if (sidecars.size() < (4 * kPruneSizeFloor) && insertions_since_prune < kPruneInterval) {
    return;
  }
  insertions_since_prune = 0;
  prune_expired_tensor_buffer_sidecars_locked();
}

TensorBufferRuntimeSidecar*
tensor_buffer_sidecar_locked(const std::shared_ptr<TensorBuffer>& storage, bool create) {
  if (!storage) {
    return nullptr;
  }
  auto& sidecars = tensor_buffer_sidecars();
  const TensorBuffer* key = storage.get();
  auto it = sidecars.find(key);
  if (it != sidecars.end()) {
    const auto owner = it->second.owner.lock();
    if (!owner || owner.get() != key) {
      sidecars.erase(it);
      it = sidecars.end();
    }
  }
  if (it == sidecars.end()) {
    if (!create) {
      return nullptr;
    }
    maybe_prune_expired_tensor_buffer_sidecars_locked();
    TensorBufferRuntimeSidecar sidecar;
    sidecar.owner = storage;
    it = sidecars.emplace(key, std::move(sidecar)).first;
  }
  return &it->second;
}

void mark_tensor_producer_lifetime(const Tensor& tensor, const std::shared_ptr<void>& lifetime) {
  if (!tensor.storage || tensor.storage->kind != simaai::neat::StorageKind::GstSample ||
      !lifetime) {
    return;
  }
  std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
  auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/true);
  if (!sidecar) {
    return;
  }
  sidecar->has_producer_stream_lifetime = true;
  sidecar->producer_stream_lifetime = lifetime;
}

bool tensor_has_device_gstsample_holder_local(const Tensor& tensor);

bool holder_uses_simaai_segment_memory(const std::shared_ptr<void>& holder) {
  auto* sample = static_cast<GstSample*>(holder.get());
  GstBuffer* buffer = sample ? gst_sample_get_buffer(sample) : nullptr;
  if (!buffer) {
    return false;
  }
  const guint memory_count = gst_buffer_n_memory(buffer);
  for (guint i = 0; i < memory_count; ++i) {
    GstMemory* memory = gst_buffer_peek_memory(buffer, i);
    const char* memory_type = memory && memory->allocator ? memory->allocator->mem_type : nullptr;
    if (memory_type && (std::strcmp(memory_type, "SimaaiSegmentMemory") == 0 ||
                        std::strcmp(memory_type, "NeatSimaaiSegmentMemory") == 0)) {
      return true;
    }
  }
  return false;
}

bool tensor_has_device_gstsample_producer_lifetime_local(const Tensor& tensor,
                                                         bool require_expired) {
  if (!tensor.storage || tensor.storage->kind != simaai::neat::StorageKind::GstSample ||
      !tensor_has_device_gstsample_holder_local(tensor)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
  const auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/false);
  if (!sidecar || !sidecar->has_producer_stream_lifetime) {
    return false;
  }
  return !require_expired || sidecar->producer_stream_lifetime.expired();
}

bool tensor_has_device_gstsample_holder_local(const Tensor& tensor) {
  if (!tensor.storage || tensor.storage->kind != simaai::neat::StorageKind::GstSample ||
      !tensor.storage->holder) {
    return false;
  }
  return tensor.device.type != simaai::neat::DeviceType::CPU ||
         tensor.storage->device.type != simaai::neat::DeviceType::CPU ||
         tensor.storage->sima_mem_target_flags != 0 || tensor_has_dmabuf_memory(tensor) ||
         tensor_has_certified_terminal_host_memory(tensor) ||
         holder_uses_simaai_segment_memory(tensor.storage->holder);
}

struct ZeroCopyLoanToken {
  ZeroCopyLoanToken(HolderLoanGatePtr gate_in, std::shared_ptr<void> producer_lifetime_in)
      : gate(std::move(gate_in)), producer_lifetime(std::move(producer_lifetime_in)) {}
  ~ZeroCopyLoanToken() {
    release_once();
  }

  void release_once() noexcept {
    bool expected = false;
    if (released.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                         std::memory_order_relaxed)) {
      if (gate) {
        gate->release();
      }
    }
  }

  HolderLoanGatePtr gate;
  std::shared_ptr<void> producer_lifetime;
  std::atomic<bool> released{false};
};

struct GstBufferLoanKeepalive {
  // The same producer GstSample can be fanned out to multiple graph edges. One edge may be
  // attaching a loan marker while another edge probes/transfers it into a downstream appsrc, so
  // protect the marker vectors. Without this, vector reallocation can race with shared_ptr/weak_ptr
  // iteration and corrupt the holder-loan bookkeeping under high stream counts.
  std::mutex mu;
  std::vector<std::shared_ptr<void>> loans;
  std::vector<std::weak_ptr<void>> weak_loans;
};

GQuark zero_copy_loan_quark() {
  static GQuark quark = g_quark_from_static_string("simaai-neat-zero-copy-loans");
  return quark;
}

std::mutex& zero_copy_loan_qdata_mutex() {
  static std::mutex mu;
  return mu;
}

void destroy_gst_buffer_loan_keepalive(gpointer data) {
  delete static_cast<GstBufferLoanKeepalive*>(data);
}

GstBufferLoanKeepalive* loan_keepalive_for_mini_object(GstMiniObject* object, bool create) {
  if (!object) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(zero_copy_loan_qdata_mutex());
  auto* keepalive = static_cast<GstBufferLoanKeepalive*>(
      gst_mini_object_get_qdata(object, zero_copy_loan_quark()));
  if (!keepalive && create) {
    keepalive = new GstBufferLoanKeepalive();
    gst_mini_object_set_qdata(object, zero_copy_loan_quark(), keepalive,
                              destroy_gst_buffer_loan_keepalive);
  }
  return keepalive;
}

void attach_zero_copy_loan_to_mini_object_local(GstMiniObject* object,
                                                const std::shared_ptr<void>& loan) {
  if (!object || !loan) {
    return;
  }
  auto* keepalive = loan_keepalive_for_mini_object(object, /*create=*/true);
  if (!keepalive) {
    return;
  }
  std::lock_guard<std::mutex> lock(keepalive->mu);
  const auto found =
      std::find_if(keepalive->loans.begin(), keepalive->loans.end(),
                   [&](const std::shared_ptr<void>& v) { return v.get() == loan.get(); });
  if (found == keepalive->loans.end()) {
    keepalive->loans.push_back(loan);
  }
}

void attach_zero_copy_loan_weak_to_mini_object_local(GstMiniObject* object,
                                                     const std::shared_ptr<void>& loan) {
  if (!object || !loan) {
    return;
  }
  auto* keepalive = loan_keepalive_for_mini_object(object, /*create=*/true);
  if (!keepalive) {
    return;
  }
  std::lock_guard<std::mutex> lock(keepalive->mu);
  keepalive->weak_loans.erase(
      std::remove_if(keepalive->weak_loans.begin(), keepalive->weak_loans.end(),
                     [](const std::weak_ptr<void>& v) { return v.expired(); }),
      keepalive->weak_loans.end());
  const auto duplicate = std::find_if(keepalive->weak_loans.begin(), keepalive->weak_loans.end(),
                                      [&](const std::weak_ptr<void>& v) {
                                        auto existing = v.lock();
                                        return existing && existing.get() == loan.get();
                                      });
  if (duplicate == keepalive->weak_loans.end()) {
    keepalive->weak_loans.push_back(loan);
  }
}

void attach_zero_copy_loan_to_gst_buffer_local(GstBuffer* buffer,
                                               const std::shared_ptr<void>& loan) {
  attach_zero_copy_loan_to_mini_object_local(buffer ? GST_MINI_OBJECT(buffer) : nullptr, loan);
}

void attach_zero_copy_loan_to_gst_sample_local(GstSample* sample,
                                               const std::shared_ptr<void>& loan) {
  attach_zero_copy_loan_to_mini_object_local(sample ? GST_MINI_OBJECT(sample) : nullptr, loan);
}

void attach_zero_copy_loan_weak_to_gst_sample_local(GstSample* sample,
                                                    const std::shared_ptr<void>& loan) {
  attach_zero_copy_loan_weak_to_mini_object_local(sample ? GST_MINI_OBJECT(sample) : nullptr, loan);
}

void collect_zero_copy_loans_from_mini_object(GstMiniObject* object,
                                              std::vector<std::shared_ptr<void>>* out) {
  if (!object || !out) {
    return;
  }
  auto* keepalive = loan_keepalive_for_mini_object(object, /*create=*/false);
  if (!keepalive) {
    return;
  }
  std::lock_guard<std::mutex> lock(keepalive->mu);
  for (const auto& loan : keepalive->loans) {
    if (!loan) {
      continue;
    }
    const auto found = std::find_if(out->begin(), out->end(), [&](const std::shared_ptr<void>& v) {
      return v.get() == loan.get();
    });
    if (found == out->end()) {
      out->push_back(loan);
    }
  }
  for (auto it = keepalive->weak_loans.begin(); it != keepalive->weak_loans.end();) {
    auto loan = it->lock();
    if (!loan) {
      it = keepalive->weak_loans.erase(it);
      continue;
    }
    const auto found = std::find_if(out->begin(), out->end(), [&](const std::shared_ptr<void>& v) {
      return v.get() == loan.get();
    });
    if (found == out->end()) {
      out->push_back(std::move(loan));
    }
    ++it;
  }
}

GstSample* gst_sample_from_holder(const std::shared_ptr<void>& holder) {
  if (!holder) {
    return nullptr;
  }
  auto* sample = static_cast<GstSample*>(holder.get());
  return (sample && GST_IS_SAMPLE(sample)) ? sample : nullptr;
}

void collect_zero_copy_loans_from_sample(const Sample& sample,
                                         std::vector<std::shared_ptr<void>>* out) {
  if (!out) {
    return;
  }
  auto add_tensor = [&](const Tensor& tensor) {
    if (!tensor.storage) {
      return;
    }
    std::shared_ptr<void> loan;
    {
      std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
      const auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/false);
      if (sidecar) {
        loan = sidecar->zero_copy_loan.lock();
      }
    }
    if (!loan) {
      return;
    }
    const auto found = std::find_if(out->begin(), out->end(), [&](const std::shared_ptr<void>& v) {
      return v.get() == loan.get();
    });
    if (found == out->end()) {
      out->push_back(loan);
    }
  };
  auto walk = [&](auto&& self, const Sample& s) -> void {
    if (sample_has_tensor_list(s)) {
      for (const auto& tensor : s.tensors) {
        add_tensor(tensor);
      }
    }
    if (s.tensor.has_value()) {
      add_tensor(*s.tensor);
    }
    if (s.kind == SampleKind::Bundle) {
      for (const auto& field : s.fields) {
        self(self, field);
      }
    }
  };
  walk(walk, sample);
}

bool restore_preprocess_meta_after_make_writable(GstBuffer* dst, GstBuffer* src, std::string* err) {
  if (!dst || !src || !has_simaai_preprocess_meta(src) || has_simaai_preprocess_meta(dst)) {
    return true;
  }
  return copy_simaai_preprocess_meta(dst, src, err);
}

int tensor_runtime_memory_index(const Tensor& tensor) {
  if (tensor.route.memory_index >= 0) {
    return tensor.route.memory_index;
  }
  if (tensor.route.physical_index >= 0) {
    return tensor.route.physical_index;
  }
  return 0;
}

std::string tensor_runtime_segment_name(const Tensor& tensor) {
  // route.segment_name is the consumer-side identity authored by the contract
  // layer (e.g. "cast_0"/"cast_1" for a multi-IFM MLA's ingress, or
  // "MLA_0_ifm_pack_transform" for a monolithic-pack ingress). It is the name
  // downstream segment-aware buffer resolvers (build_segmented_buffer +
  // gst_simaai_memory_get_segment) need to honor when they map a binding's
  // source_segment_name to a runtime memory slot.
  //
  // The tensor.storage->sima_segments[i] list, by contrast, reflects the
  // UPSTREAM producer's own naming ("memory0" from a cast plugin's default
  // allocation), which is the wrong identity for any multi-tensor bundle.
  // Falling back to that name in the multi-tensor case caused two failure
  // modes:
  //   1. When memory_index was out of range, the previous code clamped to
  //      sima_segments[0] and every tensor reported the same name, making
  //      the segmented buffer's unique-naming step append "#1" / "#2"
  //      suffixes ("memory0", "memory0#1") that no contract binding asks for.
  //   2. Even when memory_index was in range, sima_segments[memory_index].name
  //      was the producer's local label, not the consumer's segment name, so
  //      the resolver still couldn't find the segment by the contract's name.
  //
  // Prefer route.segment_name whenever it is set; fall back to the storage
  // segment name only when route is unset, preserving legacy behavior for
  // tensors that have never been routed.
  if (!tensor.route.segment_name.empty()) {
    return tensor.route.segment_name;
  }
  const int memory_index = tensor_runtime_memory_index(tensor);
  if (tensor.storage && !tensor.storage->sima_segments.empty() && memory_index >= 0 &&
      static_cast<std::size_t>(memory_index) < tensor.storage->sima_segments.size()) {
    const auto& segment = tensor.storage->sima_segments[static_cast<std::size_t>(memory_index)];
    if (!segment.name.empty()) {
      return segment.name;
    }
  }
  return tensor.route.segment_name;
}

std::size_t tensor_runtime_segment_size(const Tensor& tensor) {
  const int memory_index = tensor_runtime_memory_index(tensor);
  if (tensor.storage && !tensor.storage->sima_segments.empty()) {
    std::size_t segment_index = 0U;
    if (memory_index >= 0 &&
        static_cast<std::size_t>(memory_index) < tensor.storage->sima_segments.size()) {
      segment_index = static_cast<std::size_t>(memory_index);
    }
    return tensor.storage->sima_segments[segment_index].size_bytes;
  }
  return tensor.storage ? tensor.storage->size_bytes : 0U;
}

int tensor_source_memory_index(const Tensor& tensor, GstBuffer* source_buffer);

std::size_t tensor_transport_span_bytes_for_materialization(const Tensor& tensor) {
  const std::size_t tight_bytes = tensor_bytes_tight(tensor);
  const std::size_t runtime_segment_bytes = tensor_runtime_segment_size(tensor);
  if (runtime_segment_bytes == 0U) {
    return tight_bytes;
  }

  const bool preserve_runtime_segment =
      tensor.byte_offset == 0 &&
      (tensor.semantic.tess.has_value() || runtime_segment_bytes > tight_bytes);
  return preserve_runtime_segment ? runtime_segment_bytes : tight_bytes;
}

std::vector<std::int64_t> packed_tensor_descriptor_strides(const Tensor& tensor,
                                                           std::size_t logical_bytes,
                                                           std::size_t transport_bytes) {
  if (!tensor.is_dense() || tensor.semantic.tess.has_value() || transport_bytes != logical_bytes ||
      tensor.strides_bytes.empty() || tensor.strides_bytes.size() != tensor.shape.size() ||
      tensor.is_contiguous()) {
    return tensor.strides_bytes;
  }
  const std::size_t elem_bytes = dtype_bytes(tensor.dtype);
  if (elem_bytes == 0U) {
    return tensor.strides_bytes;
  }
  return contiguous_strides_bytes(tensor.shape, elem_bytes);
}

bool copy_tensor_transport_payload_to(const Tensor& tensor, std::uint8_t* dst,
                                      std::size_t transport_bytes, std::string* err) {
  const std::size_t logical_bytes = tensor_bytes_tight(tensor);
  if (transport_bytes <= logical_bytes) {
    if (tensor.is_dense() && !tensor.semantic.tess.has_value() &&
        transport_bytes == logical_bytes) {
      if (!tensor.copy_dense_bytes_tight_to(dst, transport_bytes)) {
        if (err) {
          *err = "tensor transport copy: dense strided logical copy failed";
        }
        return false;
      }
      return true;
    }
    return copy_tensor_payload_to(tensor, dst, transport_bytes, err);
  }

  std::string source_err;
  GstBuffer* source_buffer = buffer_from_holder_if_gstsample(tensor, &source_err);
  if (!source_buffer) {
    if (err) {
      *err = source_err.empty() ? "tensor transport copy: missing source buffer" : source_err;
    }
    return false;
  }

  const int source_memory_index = tensor_source_memory_index(tensor, source_buffer);
  if (source_memory_index < 0 ||
      static_cast<guint>(source_memory_index) >= gst_buffer_n_memory(source_buffer)) {
    gst_buffer_unref(source_buffer);
    if (err) {
      *err = "tensor transport copy: invalid source memory index";
    }
    return false;
  }

  GstMemory* memory =
      gst_buffer_peek_memory(source_buffer, static_cast<guint>(source_memory_index));
  if (!memory) {
    gst_buffer_unref(source_buffer);
    if (err) {
      *err = "tensor transport copy: missing source memory";
    }
    return false;
  }

  GstMapInfo map{};
  if (!gst_memory_map(memory, &map, GST_MAP_READ)) {
    gst_buffer_unref(source_buffer);
    if (err) {
      *err = "tensor transport copy: map failed";
    }
    return false;
  }

  bool ok = true;
  if (transport_bytes > map.size) {
    ok = false;
    if (err) {
      *err = "tensor transport copy: buffer out of range";
    }
  } else {
    std::memcpy(dst, map.data, transport_bytes);
  }
  gst_memory_unmap(memory, &map);
  gst_buffer_unref(source_buffer);
  return ok;
}

int tensor_source_memory_index(const Tensor& tensor, GstBuffer* source_buffer) {
  if (!source_buffer) {
    return -1;
  }
  const guint source_memory_count = gst_buffer_n_memory(source_buffer);
  if (source_memory_count == 0U) {
    return -1;
  }

  const int runtime_index = tensor_runtime_memory_index(tensor);
  if (runtime_index >= 0 && static_cast<guint>(runtime_index) < source_memory_count) {
    return runtime_index;
  }

  const std::string runtime_segment_name = tensor_runtime_segment_name(tensor);
  if (!runtime_segment_name.empty() && tensor.storage) {
    for (std::size_t i = 0; i < tensor.storage->sima_segments.size(); ++i) {
      const auto& segment = tensor.storage->sima_segments[i];
      if (segment.name == runtime_segment_name && static_cast<guint>(i) < source_memory_count) {
        return static_cast<int>(i);
      }
    }
  }

  if (source_memory_count == 1U) {
    return 0;
  }
  return -1;
}

Sample tensor_sample_from_tensor(const Tensor& tensor, std::size_t /*index*/) {
  Sample field;
  field.kind = SampleKind::TensorSet;
  field.owned = true;
  field.tensors = TensorList{tensor};
  field.payload_type = tensor.semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
  field.media_type =
      tensor.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  if (tensor.semantic.image.has_value()) {
    field.format = Sample::image_format_string(tensor.semantic.image->format);
    field.payload_tag = field.format;
  } else if (tensor.semantic.byte_stream.has_value()) {
    field.format = format_tag_to_string(FormatTag::ByteStream);
    field.payload_tag = field.format;
  }
  field.output_index = tensor.route.logical_index;
  field.logical_output_index = tensor.route.logical_index;
  field.memory_index = pipeline_internal::tensor_runtime_memory_index(tensor);
  field.route_slot = tensor.route.route_slot;
  field.segment_name = pipeline_internal::tensor_runtime_segment_name(tensor);
  field.stream_label = tensor.route.name;
  return field;
}

Sample tensor_field_with_envelope(const Tensor& tensor, const Sample& envelope) {
  Sample field = tensor_sample_from_tensor(tensor, 0);
  field.owned = envelope.owned;
  if (envelope.payload_type != PayloadType::Auto) {
    field.payload_type = envelope.payload_type;
  }
  if (!envelope.media_type.empty()) {
    field.media_type = envelope.media_type;
    if (field.payload_type == PayloadType::Auto) {
      field.payload_type = payload_type_from_media_type(envelope.media_type);
    }
  }
  if (!envelope.payload_tag.empty()) {
    field.payload_tag = envelope.payload_tag;
  }
  if (!envelope.format.empty()) {
    field.format = envelope.format;
  }
  return field;
}

void log_bundle_field(const Sample& field) {
  std::ostringstream ss;
  const std::string name = !field.stream_label.empty()
                               ? field.stream_label
                               : (field.segment_name.empty() ? "field" : field.segment_name);
  ss << "[SAMPLE] field name=" << name;
  if (!field.caps_string.empty()) {
    ss << " caps=" << field.caps_string;
  }
  if (!sample_has_tensor_list(field) || field.tensors.empty()) {
    ss << " neat=<missing>";
    std::fprintf(stderr, "%s\n", ss.str().c_str());
    return;
  }
  const simaai::neat::Tensor& t = field.tensors.front();
  ss << " " << t.debug_string();
  if (t.storage) {
    ss << " storage=" << storage_kind_name(t.storage->kind) << " size=" << t.storage->size_bytes;
  } else {
    ss << " storage=<none>";
  }
  for (size_t i = 0; i < t.planes.size(); ++i) {
    const simaai::neat::Plane& plane = t.planes[i];
    ss << " plane[" << i << "]=" << plane_role_name(plane.role)
       << " shape=" << join_dims(plane.shape, 'x')
       << " strides=" << join_dims(plane.strides_bytes, ',') << " offset=" << plane.byte_offset;
  }
  std::fprintf(stderr, "%s\n", ss.str().c_str());
}

void log_bundle(const Sample& bundle) {
  std::ostringstream ss;
  const std::size_t count =
      sample_has_tensor_list(bundle) ? bundle.tensors.size() : bundle.fields.size();
  ss << "[SAMPLE] bundle fields=" << count << " frame_id=" << bundle.frame_id;
  if (!bundle.stream_id.empty()) {
    ss << " stream_id=" << bundle.stream_id;
  }
  std::fprintf(stderr, "%s\n", ss.str().c_str());
  if (sample_has_tensor_list(bundle)) {
    for (const auto& tensor : bundle.tensors) {
      Sample field = tensor_sample_from_tensor(tensor, 0);
      log_bundle_field(field);
    }
    return;
  }
  for (const auto& field : bundle.fields) {
    log_bundle_field(field);
  }
}

gint tensor_set_dtype_from_tensor(const Tensor& tensor) {
  switch (tensor.dtype) {
  case TensorDType::UInt8:
    return SIMA_TENSOR_SET_DTYPE_UINT8_V1;
  case TensorDType::Int8:
    return SIMA_TENSOR_SET_DTYPE_INT8_V1;
  case TensorDType::UInt16:
    return SIMA_TENSOR_SET_DTYPE_UINT16_V1;
  case TensorDType::Int16:
    return SIMA_TENSOR_SET_DTYPE_INT16_V1;
  case TensorDType::Int32:
    return SIMA_TENSOR_SET_DTYPE_INT32_V1;
  case TensorDType::BFloat16:
    return SIMA_TENSOR_SET_DTYPE_BF16_V1;
  case TensorDType::Float32:
    return SIMA_TENSOR_SET_DTYPE_FP32_V1;
  case TensorDType::Float64:
    return SIMA_TENSOR_SET_DTYPE_FP64_V1;
  }
  return SIMA_TENSOR_SET_DTYPE_UNKNOWN_V1;
}

gint tensor_set_layout_from_tensor(const Tensor& tensor) {
  switch (tensor.layout) {
  case TensorLayout::HW:
    return SIMA_TENSOR_SET_LAYOUT_HW_V1;
  case TensorLayout::HWC:
    return SIMA_TENSOR_SET_LAYOUT_HWC_V1;
  case TensorLayout::CHW:
    return SIMA_TENSOR_SET_LAYOUT_CHW_V1;
  case TensorLayout::Unknown:
  default:
    return SIMA_TENSOR_SET_LAYOUT_UNKNOWN_V1;
  }
}

std::string tensor_set_stage_key_from_tensors(const TensorList& tensors) {
  std::string stage_key;
  for (const auto& tensor : tensors) {
    if (tensor.route.stage_key.empty()) {
      continue;
    }
    if (stage_key.empty()) {
      stage_key = tensor.route.stage_key;
      continue;
    }
    if (stage_key != tensor.route.stage_key) {
      return {};
    }
  }
  return stage_key;
}

bool tensor_buffer_descriptor_from_tensors(const TensorList& tensors, TensorBufferView* out,
                                           std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer descriptor: missing output storage";
    }
    return false;
  }
  out->stage_key = tensor_set_stage_key_from_tensors(tensors);
  out->tensors.clear();
  if (tensors.empty()) {
    if (err) {
      *err = "tensor buffer descriptor: empty tensor list";
    }
    return false;
  }

  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& tensor = tensors[i];
    if (!tensor.storage) {
      if (err) {
        *err = "tensor buffer descriptor: tensor missing storage";
      }
      return false;
    }

    const int memory_index = tensor_runtime_memory_index(tensor);
    const std::string segment_name = tensor_runtime_segment_name(tensor);
    const std::size_t tensor_bytes = tensor_bytes_tight(tensor);
    if (tensor.byte_offset < 0) {
      if (err) {
        *err = "tensor buffer descriptor: tensor byte offset is negative";
      }
      return false;
    }
    const std::size_t segment_size = tensor_runtime_segment_size(tensor);
    if (segment_size > 0U &&
        static_cast<std::size_t>(tensor.byte_offset) + tensor_bytes > segment_size) {
      if (err) {
        *err = "tensor buffer descriptor: tensor span exceeds runtime segment";
      }
      return false;
    }

    TensorBufferTensorDescriptor descriptor_tensor;
    descriptor_tensor.logical_index =
        tensor.route.logical_index >= 0 ? tensor.route.logical_index : static_cast<int>(i);
    descriptor_tensor.physical_index =
        tensor.route.physical_index >= 0 ? tensor.route.physical_index : memory_index;
    descriptor_tensor.backend_output_index = tensor.route.backend_output_index >= 0
                                                 ? tensor.route.backend_output_index
                                                 : descriptor_tensor.logical_index;
    descriptor_tensor.route_slot =
        tensor.route.route_slot >= 0 ? tensor.route.route_slot : descriptor_tensor.logical_index;
    descriptor_tensor.memory_index = memory_index;
    descriptor_tensor.logical_name =
        !tensor.route.name.empty() ? tensor.route.name
                                   : ("output" + std::to_string(descriptor_tensor.logical_index));
    descriptor_tensor.backend_name = tensor.route.backend_name;
    descriptor_tensor.segment_name = !segment_name.empty()
                                         ? segment_name
                                         : ("memory" + std::to_string(static_cast<std::size_t>(i)));
    descriptor_tensor.byte_offset = tensor.byte_offset;
    descriptor_tensor.size_bytes = tensor_bytes;
    descriptor_tensor.dtype = tensor_set_dtype_from_tensor(tensor);
    descriptor_tensor.layout = tensor_set_layout_from_tensor(tensor);
    descriptor_tensor.shape = tensor.shape;
    descriptor_tensor.stride_bytes = tensor.strides_bytes;
    if (tensor.semantic.quant.has_value()) {
      TensorBufferQuantDescriptor quant;
      const QuantSpec& source = *tensor.semantic.quant;
      quant.axis = source.axis;
      if (!source.scales.empty()) {
        quant.scales.assign(source.scales.begin(), source.scales.end());
      } else {
        quant.scales.push_back(source.scale);
      }
      if (!source.zero_points.empty()) {
        quant.zero_points.assign(source.zero_points.begin(), source.zero_points.end());
      } else {
        quant.zero_points.push_back(source.zero_point);
      }
      descriptor_tensor.quant = std::move(quant);
    }
    out->tensors.push_back(std::move(descriptor_tensor));
  }

  return true;
}

bool tensor_buffer_view_from_runtime_view(simaai::scheduler::client::TensorBufferView view,
                                          TensorBufferView* out, std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer view: missing output view";
    }
    return false;
  }
  std::vector<Segment> admitted_segments;
  admitted_segments.reserve(view.segment_count());
  for (std::size_t i = 0; i < view.segment_count(); ++i) {
    admitted_segments.push_back(Segment{std::move(view.segment_name(i)), view.segment_size(i)});
  }
  if (tensor_buffer_current_segments(out->buffer, admitted_segments, &out->segments, err) !=
      TensorBufferBindingResult::Current) {
    return false;
  }
  out->stage_key = std::move(view.stage_key());
  out->tensors.clear();
  out->tensors.reserve(view.tensors().size());
  out->required_segment_extents.assign(out->segments.size(), 0U);
  for (auto& descriptor : view.tensors()) {
    if (descriptor.memory_index >= 0 &&
        static_cast<std::size_t>(descriptor.memory_index) < out->segments.size()) {
      const auto index = static_cast<std::size_t>(descriptor.memory_index);
      const auto capacity = out->segments[index].size_bytes;
      if (descriptor.byte_offset < 0 ||
          static_cast<std::uint64_t>(descriptor.byte_offset) > capacity ||
          descriptor.physical_span_bytes > capacity - descriptor.byte_offset) {
        if (err) {
          *err = "tensor buffer binding: admitted tensor exceeds current visible carrier span";
        }
        return false;
      }
      out->required_segment_extents[index] = std::max(
          out->required_segment_extents[index],
          static_cast<std::uint64_t>(descriptor.byte_offset) + descriptor.physical_span_bytes);
    }
    TensorBufferTensorDescriptor local;
    local.logical_index = descriptor.logical_index;
    local.physical_index = descriptor.physical_index;
    local.backend_output_index = descriptor.backend_output_index;
    local.route_slot = descriptor.route_slot;
    local.memory_index = descriptor.memory_index;
    local.logical_name = std::move(descriptor.logical_name);
    local.backend_name = std::move(descriptor.backend_name);
    local.segment_name = std::move(descriptor.segment_name);
    local.byte_offset = descriptor.byte_offset;
    local.size_bytes = descriptor.size_bytes;
    local.dtype = descriptor.dtype;
    local.layout = descriptor.layout;
    local.shape = std::move(descriptor.shape);
    local.stride_bytes = std::move(descriptor.stride_bytes);
    // Preserve the existing Core descriptor projection: all-zero strides
    // denote the default dense layout, not a broadcast view.
    if (!local.stride_bytes.empty() &&
        std::all_of(local.stride_bytes.begin(), local.stride_bytes.end(),
                    [](std::int64_t stride) { return stride == 0; })) {
      local.stride_bytes.clear();
    }
    if (descriptor.quant.has_value()) {
      TensorBufferQuantDescriptor quant;
      quant.granularity = descriptor.quant->granularity;
      quant.axis = descriptor.quant->axis;
      quant.scales = std::move(descriptor.quant->scales);
      quant.zero_points = std::move(descriptor.quant->zero_points);
      local.quant = std::move(quant);
    }
    out->tensors.push_back(std::move(local));
  }
  return true;
}

bool tensor_buffer_view_from_tensors_impl(const TensorList& tensors, TensorBufferView* out,
                                          std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer view: missing output view";
    }
    return false;
  }
  *out = TensorBufferView{};
  if (tensors.empty()) {
    if (err) {
      *err = "tensor buffer view: empty tensor list";
    }
    return false;
  }

  // Reject mixed holders before importing any producer's descriptor table.
  // Cache rebinding commonly combines many views with a fresh input sample.
  const auto& storage = tensors.front().storage;
  for (const auto& tensor : tensors) {
    if (!tensor.storage || tensor.storage->kind != simaai::neat::StorageKind::GstSample ||
        !tensor.storage->holder) {
      if (err) {
        *err = "tensor buffer view: tensor is not GstSample-backed";
      }
      return false;
    }
    if (tensor.storage->holder != storage->holder) {
      if (err) {
        *err = "tensor buffer view: tensors do not share the same backing sample";
      }
      return false;
    }
  }

  auto* sample = static_cast<GstSample*>(storage->holder.get());
  if (!GST_IS_SAMPLE(sample)) {
    if (err) {
      *err = "tensor buffer view: invalid GstSample holder";
    }
    return false;
  }
  GstBuffer* buffer = gst_sample_get_buffer(sample);
  if (!buffer) {
    if (err) {
      *err = "tensor buffer view: missing GstBuffer";
    }
    return false;
  }
  out->holder = storage->holder;
  out->sample = sample;
  out->buffer = buffer;
  out->caps = gst_sample_get_caps(sample);
  simaai::scheduler::client::TensorBufferView view;
  return simaai::scheduler::client::tensor_buffer_create_view(sample, &view, err) &&
         tensor_buffer_view_from_runtime_view(std::move(view), out, err);
}

bool tensor_buffer_view_from_sample_impl(const Sample& sample, TensorBufferView* out,
                                         std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer view: missing output view";
    }
    return false;
  }
  if (sample_has_tensor_list(sample)) {
    return tensor_buffer_view_from_tensors_impl(sample.tensors, out, err);
  }
  if (sample.kind == SampleKind::Bundle) {
    TensorList tensors;
    tensors.reserve(sample.fields.size());
    for (const auto& field : sample.fields) {
      if (!sample_has_tensor_list(field) || field.tensors.empty()) {
        if (err) {
          *err = "tensor buffer view: bundle contains non-tensor field";
        }
        return false;
      }
      tensors.push_back(field.tensors.front());
    }
    return tensor_buffer_view_from_tensors_impl(tensors, out, err);
  }
  if (err) {
    *err = "tensor buffer view: sample does not contain tensor-list payload";
  }
  return false;
}

bool tensor_buffer_descriptor_from_sample_impl(GstSample* sample, TensorBufferView* out,
                                               std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer view: missing output view";
    }
    return false;
  }
  *out = TensorBufferView{};
  if (!sample) {
    if (err) {
      *err = "tensor buffer view: missing GstSample";
    }
    return false;
  }
  out->holder = std::shared_ptr<void>(
      gst_sample_ref(sample), [](void* p) { gst_sample_unref(static_cast<GstSample*>(p)); });
  out->sample = sample;
  out->buffer = gst_sample_get_buffer(sample);
  out->caps = gst_sample_get_caps(sample);
  simaai::scheduler::client::TensorBufferView view;
  return simaai::scheduler::client::tensor_buffer_create_view(sample, &view, err) &&
         tensor_buffer_view_from_runtime_view(std::move(view), out, err);
}

bool attach_tensor_set_meta_from_descriptor_view_impl(GstBuffer* buffer,
                                                      const TensorBufferView& descriptor,
                                                      std::string* err) {
  if (!buffer) {
    if (err) {
      *err = "tensor-set meta attach requires destination buffer";
    }
    return false;
  }
  std::vector<std::string> name_table_storage;
  std::vector<SimaTensorDescriptorV2> flat_descriptors;
  std::vector<gdouble> quant_scales;
  std::vector<gint64> quant_zero_points;

  const auto intern_name = [&](const std::string& name) -> gint {
    if (name.empty()) {
      return -1;
    }
    auto it = std::find(name_table_storage.begin(), name_table_storage.end(), name);
    if (it != name_table_storage.end()) {
      return static_cast<gint>(std::distance(name_table_storage.begin(), it));
    }
    name_table_storage.push_back(name);
    return static_cast<gint>(name_table_storage.size() - 1U);
  };

  flat_descriptors.reserve(descriptor.tensors.size());
  for (const auto& tensor : descriptor.tensors) {
    SimaTensorDescriptorV2 flat{};
    flat.logical_index = tensor.logical_index;
    flat.physical_index = tensor.physical_index;
    flat.backend_output_index = tensor.backend_output_index;
    flat.route_slot = tensor.route_slot;
    flat.memory_index = tensor.memory_index;
    flat.logical_name_id = intern_name(tensor.logical_name);
    flat.backend_name_id = intern_name(tensor.backend_name);
    flat.segment_name_id = intern_name(tensor.segment_name);
    flat.byte_offset = tensor.byte_offset;
    flat.size_bytes = tensor.size_bytes;
    flat.dtype = tensor.dtype;
    flat.layout = tensor.layout;
    flat.rank =
        static_cast<guint>(std::min<std::size_t>(tensor.shape.size(), SIMA_TENSOR_SET_MAX_RANK));
    for (guint dim = 0; dim < flat.rank; ++dim) {
      flat.shape[dim] = tensor.shape[dim];
      if (dim < tensor.stride_bytes.size()) {
        flat.stride_bytes[dim] = tensor.stride_bytes[dim];
      }
    }
    if (tensor.quant.has_value()) {
      flat.has_quant = 1U;
      flat.quant_granularity = tensor.quant->granularity;
      flat.quant_axis = tensor.quant->axis;
      flat.quant_scales_offset = static_cast<guint>(quant_scales.size());
      flat.quant_scales_len = static_cast<guint>(tensor.quant->scales.size());
      flat.quant_zero_points_offset = static_cast<guint>(quant_zero_points.size());
      flat.quant_zero_points_len = static_cast<guint>(tensor.quant->zero_points.size());
      quant_scales.insert(quant_scales.end(), tensor.quant->scales.begin(),
                          tensor.quant->scales.end());
      quant_zero_points.insert(quant_zero_points.end(), tensor.quant->zero_points.begin(),
                               tensor.quant->zero_points.end());
    }
    flat_descriptors.push_back(flat);
  }

  std::vector<const gchar*> name_table;
  name_table.reserve(name_table_storage.size() + 1U);
  for (const auto& name : name_table_storage) {
    name_table.push_back(name.c_str());
  }
  name_table.push_back(nullptr);

  char* c_err = nullptr;
  const gboolean ok = simaai::gst::sima_tensor_buffer_attach_meta_flat(
      buffer, descriptor.stage_key.empty() ? nullptr : descriptor.stage_key.c_str(),
      flat_descriptors.data(), flat_descriptors.size(),
      name_table_storage.empty() ? nullptr : name_table.data(),
      quant_scales.empty() ? nullptr : quant_scales.data(), quant_scales.size(),
      quant_zero_points.empty() ? nullptr : quant_zero_points.data(), quant_zero_points.size(),
      &c_err);
  if (!ok) {
    if (err) {
      *err = c_err ? c_err : "tensor-set meta attach failed";
    }
    g_free(c_err);
    return false;
  }
  g_free(c_err);
  return true;
}

void attach_tensor_set_meta_from_tensors_impl(GstBuffer* buffer, const TensorList& tensors) {
  if (!buffer || tensors.empty()) {
    return;
  }
  TensorBufferView descriptor;
  std::string descriptor_err;
  if (!tensor_buffer_descriptor_from_tensors(tensors, &descriptor, &descriptor_err)) {
    return;
  }
  std::string attach_err;
  (void)attach_tensor_set_meta_from_descriptor_view_impl(buffer, descriptor, &attach_err);
}

bool try_build_multi_source_tensor_set_backing(const Sample& bundle, GstBuffer** out_buffer,
                                               GstCaps** out_caps, std::string* err);

GstBuffer* buffer_from_tensor_or_copy(const Sample& field, const SampleSpec& spec, std::string* err,
                                      bool allow_zero_copy = true) {
  if (!sample_has_tensor_list(field) || field.tensors.empty()) {
    if (err)
      *err = "Sample field missing tensor";
    return nullptr;
  }
  const simaai::neat::Tensor& t = field.tensors.front();
  const char* name = !field.stream_label.empty()
                         ? field.stream_label.c_str()
                         : (field.segment_name.empty() ? "field" : field.segment_name.c_str());

  auto should_force_copy = [&]() -> bool {
    if (!t.storage || t.storage->kind != simaai::neat::StorageKind::GstSample) {
      return false;
    }
    if (t.byte_offset != 0 || !t.planes.empty()) {
      return true;
    }
    if (!t.storage->holder) {
      return true;
    }
    GstBuffer* holder_buf = buffer_from_tensor_holder(t.storage->holder);
    if (!holder_buf) {
      return true;
    }
    const std::size_t holder_bytes = static_cast<std::size_t>(gst_buffer_get_size(holder_buf));
    gst_buffer_unref(holder_buf);
    if (spec.required_bytes_actual == 0) {
      return true;
    }
    return holder_bytes != spec.required_bytes_actual;
  };

  GstBufferBuildPolicy policy;
  policy.allow_zero_copy = allow_zero_copy && !should_force_copy();
  policy.require_video_meta = true;
  policy.allow_appsrc_pool = false;
  policy.require_contiguous = true;
  policy.allow_device_memory = false;

  GstBuffer* buf = nullptr;
  if (allow_zero_copy && tensor_has_dmabuf_memory(t)) {
    if (spec.kind == SampleMediaKind::RawVideo) {
      GstBuffer* source = buffer_from_holder_if_gstsample(t, err);
      if (!source) {
        return nullptr;
      }
      // An image can span multiple plane memories. Copy only its envelope,
      // retaining the complete producer-authored video layout and pool lease.
      buf = gst_buffer_copy(source);
      const bool retained = buf && gst_buffer_add_parent_buffer_meta(buf, source);
      gst_buffer_unref(source);
      if (!retained) {
        if (buf) {
          gst_buffer_unref(buf);
        }
        if (err) {
          *err = "Sample DMA video envelope failed to retain its source buffer";
        }
        return nullptr;
      }
    } else {
      GstCaps* caps = nullptr;
      if (!try_build_multi_source_tensor_set_backing(field, &buf, &caps, err)) {
        return nullptr;
      }
      if (caps) {
        gst_caps_unref(caps);
      }
    }
  } else {
    buf = build_gst_buffer_from_tensor(t, spec, policy, err);
  }
  if (!buf)
    return nullptr;

  GstBuffer* source_preproc_meta_buffer = nullptr;
  if (t.storage && t.storage->holder) {
    source_preproc_meta_buffer = buffer_from_tensor_holder(t.storage->holder);
  }
  if (source_preproc_meta_buffer && has_simaai_preprocess_meta(source_preproc_meta_buffer) &&
      !has_simaai_preprocess_meta(buf)) {
    std::string writable_err;
    if (!ensure_writable_for_meta(&buf, spec, "preprocess meta copy", &writable_err)) {
      gst_buffer_unref(source_preproc_meta_buffer);
      gst_buffer_unref(buf);
      if (err) {
        *err = writable_err.empty() ? "Sample field preprocess meta buffer not writable"
                                    : writable_err;
      }
      return nullptr;
    }
    std::string copy_err;
    if (!copy_simaai_preprocess_meta(buf, source_preproc_meta_buffer, &copy_err)) {
      gst_buffer_unref(source_preproc_meta_buffer);
      gst_buffer_unref(buf);
      if (err) {
        *err = copy_err.empty() ? "Sample field preprocess meta copy failed" : copy_err;
      }
      return nullptr;
    }
  }
  if (!has_simaai_preprocess_meta(buf) && t.semantic.preprocess.has_value()) {
    std::string writable_err;
    if (!ensure_writable_for_meta(&buf, spec, "preprocess meta apply", &writable_err) ||
        !write_simaai_preprocess_meta(buf, *t.semantic.preprocess)) {
      if (source_preproc_meta_buffer) {
        gst_buffer_unref(source_preproc_meta_buffer);
      }
      gst_buffer_unref(buf);
      if (err) {
        *err = writable_err.empty() ? "Sample field preprocess meta apply failed" : writable_err;
      }
      return nullptr;
    }
  }
  // Plan 1: framework owns preproc_axis_perm. The plugin writes geometry/affine/flags
  // but never axis_perm; merge the user-resolved layout_convert.perm onto the
  // existing meta here without overwriting plugin-authored fields.
  if (t.semantic.preprocess.has_value() && t.semantic.preprocess->has_axis_perm()) {
    std::string writable_err;
    if (ensure_writable_for_meta(&buf, spec, "preprocess axis_perm merge", &writable_err)) {
      merge_simaai_preprocess_axis_perm(buf, t.semantic.preprocess->axis_perm);
    }
  }
  if (source_preproc_meta_buffer) {
    gst_buffer_unref(source_preproc_meta_buffer);
  }
  if (sample_bytes_enabled()) {
    const size_t buf_bytes = static_cast<size_t>(gst_buffer_get_size(buf));
    std::fprintf(stderr, "[SAMPLE] field name=%s source=adapter bytes=%zu\n", name, buf_bytes);
  }
  return buf;
}

bool add_field_to_list(GValue* list, const Sample& field, GstBuffer* buf,
                       const std::string& buffer_name) {
  if (!list || !buf)
    return false;
  const char* field_name =
      !field.stream_label.empty()
          ? field.stream_label.c_str()
          : (field.segment_name.empty() ? "field" : field.segment_name.c_str());
  const char* caps = field.caps_string.empty() ? nullptr : field.caps_string.c_str();

  GstStructure* entry = gst_structure_new("simaai-sample-field", "name", G_TYPE_STRING, field_name,
                                          "buffer", GST_TYPE_BUFFER, buf, "buffer-name",
                                          G_TYPE_STRING, buffer_name.c_str(), nullptr);
  if (caps) {
    gst_structure_set(entry, "caps", G_TYPE_STRING, caps, nullptr);
  }
  if (field.logical_output_index >= 0) {
    gst_structure_set(entry, "logical-output-index", G_TYPE_INT, field.logical_output_index,
                      nullptr);
  }
  if (field.memory_index >= 0) {
    gst_structure_set(entry, "memory-index", G_TYPE_INT, field.memory_index, nullptr);
  }
  if (field.route_slot >= 0) {
    gst_structure_set(entry, "route-slot", G_TYPE_INT, field.route_slot, nullptr);
  }
  if (!field.segment_name.empty()) {
    gst_structure_set(entry, "segment-name", G_TYPE_STRING, field.segment_name.c_str(), nullptr);
  }

  GValue entry_val = G_VALUE_INIT;
  g_value_init(&entry_val, GST_TYPE_STRUCTURE);
  g_value_take_boxed(&entry_val, entry);

  gst_value_list_append_value(list, &entry_val);
  g_value_unset(&entry_val);
  return true;
}

bool ensure_sima_meta_fields(GstBuffer* buffer, const std::optional<int64_t>& frame_id,
                             const std::optional<int64_t>& input_seq,
                             const std::optional<int64_t>& orig_input_seq,
                             const std::optional<std::string>& stream_id,
                             const std::optional<std::string>& buffer_name) {
  if (!buffer)
    return false;
  std::string compact_error;
  if (simaai::gst::tensor_buffer_frame_metadata(buffer, &compact_error) &&
      !simaai::gst::tensor_buffer_materialize_frame_metadata(buffer, &compact_error))
    return false;
  if (!compact_error.empty())
    return false;
  GstCustomMeta* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  if (!meta) {
    meta = gst_buffer_add_custom_meta(buffer, "GstSimaMeta");
  }
  GstStructure* s = meta ? gst_custom_meta_get_structure(meta) : nullptr;
  if (!s)
    return false;

  gint64 existing_frame_id = -1;
  const bool has_frame_id = gst_structure_get_int64(s, "frame-id", &existing_frame_id);
  const gint64 effective_frame_id =
      frame_id.has_value()
          ? static_cast<gint64>(*frame_id)
          : ((has_frame_id && existing_frame_id >= 0) ? existing_frame_id
                                                      : static_cast<gint64>(next_input_frame_id()));
  if (frame_id.has_value() || !has_frame_id || existing_frame_id < 0) {
    gst_structure_set(s, "frame-id", G_TYPE_INT64, effective_frame_id, nullptr);
  }
  if (input_seq.has_value()) {
    gst_structure_set(s, "input-seq", G_TYPE_INT64, static_cast<gint64>(*input_seq), nullptr);
  } else if (!gst_structure_has_field(s, "input-seq")) {
    gst_structure_set(s, "input-seq", G_TYPE_INT64, effective_frame_id, nullptr);
  }
  if (orig_input_seq.has_value()) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64, static_cast<gint64>(*orig_input_seq),
                      nullptr);
  } else if (input_seq.has_value()) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64, static_cast<gint64>(*input_seq), nullptr);
  } else if (!gst_structure_has_field(s, "orig-input-seq")) {
    gst_structure_set(s, "orig-input-seq", G_TYPE_INT64, effective_frame_id, nullptr);
  }
  if (stream_id.has_value()) {
    gst_structure_set(s, "stream-id", G_TYPE_STRING, stream_id->c_str(), nullptr);
    gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, stream_id->c_str(), nullptr);
  } else {
    const gchar* existing_stream_id = gst_structure_get_string(s, "stream-id");
    if (!existing_stream_id || !*existing_stream_id) {
      gst_structure_set(s, "stream-id", G_TYPE_STRING, "0", nullptr);
      gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, "0", nullptr);
    } else if (!gst_structure_has_field(s, "orig-stream-id")) {
      gst_structure_set(s, "orig-stream-id", G_TYPE_STRING, existing_stream_id, nullptr);
    }
  }
  if (buffer_name.has_value()) {
    gst_structure_set(s, "buffer-name", G_TYPE_STRING, buffer_name->c_str(), nullptr);
  }
  // Never propagate physical-address identities across the Core/Runtime boundary.
  // The retained GstMemory carries the allocation and its checked DMA-BUF range.
  gst_structure_set(s, "buffer-id", G_TYPE_INT64, static_cast<gint64>(0), nullptr);
  gint64 existing_buffer_offset = 0;
  if (!gst_structure_get_int64(s, "buffer-offset", &existing_buffer_offset)) {
    gst_structure_set(s, "buffer-offset", G_TYPE_INT64, static_cast<gint64>(0), nullptr);
  }
  guint64 existing_timestamp = 0;
  if (!gst_structure_get_uint64(s, "timestamp", &existing_timestamp)) {
    gst_structure_set(s, "timestamp", G_TYPE_UINT64, static_cast<guint64>(0), nullptr);
  }
  return true;
}

// Public input positions select logical views, not allocation ordinals. Build
// descriptors against their source storage before remapping destination slots.
bool attach_public_tensor_views(GstBuffer* buffer, const TensorList& tensors,
                                const std::vector<int>& memory_indices, std::string* err) {
  TensorBufferView descriptor;
  if (!tensor_buffer_descriptor_from_tensors(tensors, &descriptor, err)) {
    return false;
  }
  std::vector<simaai::gst::TensorBufferPhysicalBinding> bindings;
  bindings.reserve(descriptor.tensors.size());
  bool needs_physical_binding_override = false;
  for (std::size_t i = 0; i < descriptor.tensors.size(); ++i) {
    auto& view = descriptor.tensors[i];
    view.logical_index = static_cast<int>(i);
    view.physical_index = static_cast<int>(i);
    view.backend_output_index = static_cast<int>(i);
    view.route_slot = static_cast<int>(i);
    view.memory_index = memory_indices[i];
    // Views of one memory share its segment identity, while their logical
    // names, offsets and extents remain independent.
    view.segment_name = "memory" + std::to_string(view.memory_index);
    // Keep logical descriptors tight while publishing the actual readable
    // carrier, including allocation tails. Never exceed the live GstMemory.
    auto* memory = gst_buffer_peek_memory(buffer, view.memory_index);
    const auto memory_bytes = memory ? gst_memory_get_sizes(memory, nullptr, nullptr) : 0U;
    const auto carrier_bytes = std::min(memory_bytes, tensor_runtime_segment_size(tensors[i]));
    const auto byte_offset = static_cast<std::uint64_t>(view.byte_offset);
    if (byte_offset >= carrier_bytes) {
      if (err) {
        *err = "public input view has no readable physical carrier";
      }
      return false;
    }
    bindings.push_back({view.memory_index, byte_offset, carrier_bytes - byte_offset});
    needs_physical_binding_override |= bindings.back().size_bytes != view.size_bytes;
  }
  return attach_tensor_set_meta_from_descriptor_view_impl(buffer, descriptor, err) &&
         (!needs_physical_binding_override ||
          simaai::gst::tensor_buffer_attach_physical_bindings(buffer, bindings, err));
}

bool try_collect_shared_bundle_backing(const Sample& bundle, GstBuffer** out_buffer,
                                       GstCaps** out_caps) {
  if (!out_buffer || !out_caps) {
    return false;
  }
  *out_buffer = nullptr;
  *out_caps = nullptr;
  TensorBufferView view;
  if (sample_has_tensor_list(bundle) && !bundle.tensors.empty()) {
    const auto& storage = bundle.tensors.front().storage;
    if (!storage || storage->kind != StorageKind::GstSample || !storage->holder) {
      return false;
    }
    for (const auto& tensor : bundle.tensors) {
      if (!tensor.storage || tensor.storage->kind != StorageKind::GstSample ||
          tensor.storage->holder != storage->holder) {
        return false;
      }
    }
    auto* sample = static_cast<GstSample*>(storage->holder.get());
    if (!GST_IS_SAMPLE(sample)) {
      return false;
    }
    // Rebinding supplies its own current descriptors. The source need not
    // already publish a TensorSet (a freshly allocated DMA Tensor may not).
    view.buffer = gst_sample_get_buffer(sample);
    view.caps = gst_sample_get_caps(sample);
  } else {
    std::string view_err;
    if (!tensor_buffer_view_from_sample_impl(bundle, &view, &view_err)) {
      return false;
    }
  }
  if (!view.buffer) {
    return false;
  }
  char* c_err = nullptr;
  *out_buffer = buffer_has_dmabuf_memory(view.buffer) && gst_buffer_get_video_meta(view.buffer)
                    ? gst_buffer_copy(view.buffer)
                    : simaai::gst::sima_tensor_buffer_clone_envelope(view.buffer, &c_err);
  g_free(c_err);
  if (!*out_buffer) {
    return false;
  }
  if (!gst_buffer_add_parent_buffer_meta(*out_buffer, view.buffer)) {
    gst_buffer_unref(*out_buffer);
    *out_buffer = nullptr;
    return false;
  }
  *out_caps = view.caps ? gst_caps_ref(view.caps) : nullptr;
  return true;
}

bool build_tensor_set_envelope_caps(const Sample& bundle, GstCaps** out_caps, std::string* err) {
  if (!out_caps) {
    if (err) {
      *err = "tensor-set envelope caps require output storage";
    }
    return false;
  }
  *out_caps = nullptr;
  try {
    const SampleSpec spec = derive_sample_spec_or_throw(bundle);
    if (!spec.caps_string.empty()) {
      *out_caps = gst_caps_from_string(spec.caps_string.c_str());
      if (!*out_caps) {
        if (err) {
          *err = "tensor-set envelope caps parse failed";
        }
        return false;
      }
    }
    return true;
  } catch (const std::exception& e) {
    if (err) {
      *err = e.what();
    }
    return false;
  }
}

bool copy_bundle_tensor_preprocess_meta(GstBuffer* dst, const TensorList& tensors,
                                        std::string* err) {
  if (!dst) {
    if (err) {
      *err = "tensor-set preprocess meta copy requires destination buffer";
    }
    return false;
  }
  for (const auto& tensor : tensors) {
    if (!tensor.storage || !tensor.storage->holder) {
      continue;
    }
    std::string source_err;
    GstBuffer* src = buffer_from_holder_if_gstsample(tensor, &source_err);
    if (!src) {
      continue;
    }
    if (!has_simaai_preprocess_meta(src)) {
      gst_buffer_unref(src);
      continue;
    }
    std::string copy_err;
    const bool ok = copy_simaai_preprocess_meta(dst, src, &copy_err);
    gst_buffer_unref(src);
    if (!ok) {
      if (err) {
        *err = copy_err.empty() ? "tensor-set preprocess meta copy failed" : copy_err;
      }
      return false;
    }
    return true;
  }
  return true;
}

bool try_build_multi_source_tensor_set_backing(const Sample& bundle, GstBuffer** out_buffer,
                                               GstCaps** out_caps, std::string* err) {
  if (!out_buffer || !out_caps) {
    return false;
  }
  *out_buffer = nullptr;
  *out_caps = nullptr;
  if (!sample_has_tensor_list(bundle) || bundle.tensors.empty()) {
    return false;
  }
  if (!build_tensor_set_envelope_caps(bundle, out_caps, err)) {
    return false;
  }

  GstBuffer* assembled = gst_buffer_new();
  const auto fail = [&](const std::string& detail) {
    if (assembled) {
      gst_buffer_unref(assembled);
    }
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = detail;
    }
    return false;
  };
  if (!assembled) {
    return fail("tensor-set multi-source backing allocation failed");
  }

  TensorList descriptor_tensors = bundle.tensors;
  std::vector<int> memory_indices;
  memory_indices.reserve(bundle.tensors.size());
  std::unordered_set<GstBuffer*> retained_sources;
  for (std::size_t tensor_index = 0; tensor_index < bundle.tensors.size(); ++tensor_index) {
    const Tensor& tensor = bundle.tensors[tensor_index];
    if (!tensor.storage) {
      return fail("tensor-set multi-source tensor is missing storage");
    }
    GstBuffer* source = nullptr;
    int source_memory_index = 0;
    std::string source_err;
    Tensor& descriptor_tensor = descriptor_tensors[tensor_index];
    if (tensor.storage->kind == StorageKind::GstSample) {
      source = buffer_from_holder_if_gstsample(tensor, &source_err);
      if (source) {
        source_memory_index = tensor_source_memory_index(tensor, source);
      }
    } else if (tensor.storage->kind == StorageKind::CpuOwned ||
               tensor.storage->kind == StorageKind::CpuExternal) {
      if (!wrap_cpu_dense_zero_copy(tensor, &source, &source_err)) {
        // Only this CPU field needs packing. Never materialize its DMA siblings.
        const std::size_t bytes = tensor_bytes_tight(tensor);
        if (bytes == 0U) {
          return fail("tensor-set CPU field has no payload");
        }
        source = gst_buffer_new_allocate(nullptr, bytes, nullptr);
        if (source) {
          GstMapInfo map{};
          if (!gst_buffer_map(source, &map, GST_MAP_WRITE)) {
            gst_buffer_unref(source);
            return fail("tensor-set CPU field map failed");
          }
          const bool copied = copy_tensor_transport_payload_to(
              tensor, static_cast<std::uint8_t*>(map.data), bytes, &source_err);
          gst_buffer_unmap(source, &map);
          if (!copied) {
            gst_buffer_unref(source);
            return fail(source_err);
          }
        }
      }
      // CPU wrappers already incorporate the source offset; copies are tightly
      // based. The descriptor must not apply the original byte offset twice.
      descriptor_tensor.byte_offset = 0;
      const std::size_t logical_bytes = tensor_bytes_tight(tensor);
      descriptor_tensor.strides_bytes =
          packed_tensor_descriptor_strides(tensor, logical_bytes, logical_bytes);
    }
    if (!source) {
      return fail(source_err.empty() ? "tensor-set multi-source unsupported storage" : source_err);
    }
    const auto source_unref = [](GstBuffer* buffer) { gst_buffer_unref(buffer); };
    std::unique_ptr<GstBuffer, decltype(source_unref)> source_guard(source, source_unref);
    if (source_memory_index < 0 ||
        static_cast<guint>(source_memory_index) >= gst_buffer_n_memory(source)) {
      return fail("tensor-set multi-source tensor references invalid source memory index");
    }
    GstMemory* memory = gst_buffer_peek_memory(source, static_cast<guint>(source_memory_index));
    if (!memory) {
      return fail("tensor-set multi-source missing source memory");
    }
    if (tensor_index == 0U) {
      auto flags =
          static_cast<GstBufferCopyFlags>(GST_BUFFER_COPY_FLAGS | GST_BUFFER_COPY_TIMESTAMPS);
      if (bundle.tensors.size() == 1U && gst_buffer_n_memory(source) == 1U) {
        flags = static_cast<GstBufferCopyFlags>(flags | GST_BUFFER_COPY_META);
      }
      if (!gst_buffer_copy_into(assembled, source, flags, 0, -1)) {
        return fail("tensor-set multi-source timing copy failed");
      }
    }
    const guint memory_count = gst_buffer_n_memory(assembled);
    guint destination_memory_index = 0U;
    while (destination_memory_index < memory_count &&
           gst_buffer_peek_memory(assembled, destination_memory_index) != memory) {
      ++destination_memory_index;
    }
    if (destination_memory_index == memory_count) {
      // The limit applies to unique backing memories, not logical tensor views.
      // Appending beyond it silently merges payloads and would copy DMA inputs.
      if (memory_count >= gst_buffer_get_max_memory()) {
        return fail("tensor-set envelope exceeds GStreamer's memory-slot limit");
      }
      gst_buffer_append_memory(assembled, gst_memory_ref(memory));
    }
    // GstMemory retains the allocation, not the producer's GstBuffer pool lease.
    if (retained_sources.emplace(source).second &&
        !gst_buffer_add_parent_buffer_meta(assembled, source)) {
      return fail("tensor-set multi-source failed to retain source buffer");
    }
    descriptor_tensor.route.memory_index = source_memory_index;
    memory_indices.push_back(static_cast<int>(destination_memory_index));
  }

  std::string detail;
  if (!copy_bundle_tensor_preprocess_meta(assembled, bundle.tensors, &detail)) {
    return fail(detail.empty() ? "tensor-set multi-source preprocess meta failed" : detail);
  }
  if (!attach_public_tensor_views(assembled, descriptor_tensors, memory_indices, &detail)) {
    return fail(detail.empty() ? "tensor-set multi-source meta attach failed" : detail);
  }
  *out_buffer = assembled;
  return true;
}

struct TensorSetSegmentMaterialization {
  std::string buffer_name;
  GstBuffer* buffer = nullptr;
  std::size_t size_bytes = 0U;
};

void release_tensor_set_segments(std::vector<TensorSetSegmentMaterialization>* fields) {
  if (!fields) {
    return;
  }
  for (auto& entry : *fields) {
    if (entry.buffer) {
      gst_buffer_unref(entry.buffer);
      entry.buffer = nullptr;
    }
  }
}

std::string
unique_tensor_set_segment_name(const std::string& requested_name,
                               const std::vector<TensorSetSegmentMaterialization>& existing,
                               std::size_t index) {
  const std::string base =
      requested_name.empty() ? ("memory" + std::to_string(index)) : requested_name;
  auto is_taken = [&](const std::string& candidate) {
    return std::any_of(existing.begin(), existing.end(),
                       [&](const TensorSetSegmentMaterialization& field) {
                         return field.buffer_name == candidate;
                       });
  };
  if (!is_taken(base)) {
    return base;
  }
  for (std::size_t suffix = 1U;; ++suffix) {
    const std::string candidate = base + "#" + std::to_string(suffix);
    if (!is_taken(candidate)) {
      return candidate;
    }
  }
}

std::optional<std::string> packed_tensor_set_parent_segment_name(const Sample& bundle) {
  if (!sample_has_tensor_list(bundle) || bundle.tensors.size() <= 1U) {
    return std::nullopt;
  }

  int shared_physical_index = -1;
  std::string parent_segment_name;
  for (const auto& tensor : bundle.tensors) {
    if (tensor.route.physical_index < 0) {
      return std::nullopt;
    }
    if (shared_physical_index < 0) {
      shared_physical_index = tensor.route.physical_index;
    } else if (shared_physical_index != tensor.route.physical_index) {
      return std::nullopt;
    }

    if (!tensor.route.segment_name.empty()) {
      if (parent_segment_name.empty()) {
        parent_segment_name = tensor.route.segment_name;
      } else if (parent_segment_name != tensor.route.segment_name) {
        return std::nullopt;
      }
    }
  }

  if (parent_segment_name.empty() && !bundle.segment_name.empty()) {
    parent_segment_name = bundle.segment_name;
  }
  if (parent_segment_name.empty()) {
    return std::nullopt;
  }
  return parent_segment_name;
}

bool tensor_buffer_descriptor_from_packed_tensors(const TensorList& tensors,
                                                  const std::string& parent_segment_name,
                                                  TensorBufferView* out, std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer descriptor: missing packed output storage";
    }
    return false;
  }
  out->stage_key = tensor_set_stage_key_from_tensors(tensors);
  out->tensors.clear();
  if (tensors.empty()) {
    if (err) {
      *err = "tensor buffer descriptor: packed tensor list is empty";
    }
    return false;
  }

  const int shared_physical_index =
      tensors.front().route.physical_index >= 0 ? tensors.front().route.physical_index : 0;
  std::size_t running_offset = 0U;
  out->tensors.reserve(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& tensor = tensors[i];
    const std::size_t logical_bytes = tensor_bytes_tight(tensor);
    // The packed-parent consumer (pre-MLA casttess/quanttess) reads each logical
    // input at its logical-tight byte offset, so lay tensors out tightly. Only a
    // genuinely tessellated tensor's larger physical span is meaningful payload;
    // a device tensor's benign alignment padding (runtime_segment > tight, no
    // tess) must be dropped or it shifts every subsequent tensor off-contract.
    const std::size_t transport_bytes =
        tensor.semantic.tess.has_value() ? tensor_transport_span_bytes_for_materialization(tensor)
                                         : logical_bytes;
    if (logical_bytes == 0U || transport_bytes == 0U) {
      if (err) {
        *err = "tensor buffer descriptor: packed tensor has zero byte size";
      }
      return false;
    }

    TensorBufferTensorDescriptor descriptor_tensor;
    descriptor_tensor.logical_index =
        tensor.route.logical_index >= 0 ? tensor.route.logical_index : static_cast<int>(i);
    descriptor_tensor.physical_index = shared_physical_index;
    descriptor_tensor.backend_output_index = tensor.route.backend_output_index >= 0
                                                 ? tensor.route.backend_output_index
                                                 : descriptor_tensor.logical_index;
    descriptor_tensor.route_slot =
        tensor.route.route_slot >= 0 ? tensor.route.route_slot : descriptor_tensor.logical_index;
    descriptor_tensor.memory_index = 0;
    descriptor_tensor.logical_name =
        !tensor.route.name.empty() ? tensor.route.name
                                   : ("output" + std::to_string(descriptor_tensor.logical_index));
    descriptor_tensor.backend_name = tensor.route.backend_name;
    descriptor_tensor.segment_name = parent_segment_name;
    descriptor_tensor.byte_offset = running_offset;
    descriptor_tensor.size_bytes = logical_bytes;
    descriptor_tensor.dtype = tensor_set_dtype_from_tensor(tensor);
    descriptor_tensor.layout = tensor_set_layout_from_tensor(tensor);
    descriptor_tensor.shape = tensor.shape;
    descriptor_tensor.stride_bytes =
        packed_tensor_descriptor_strides(tensor, logical_bytes, transport_bytes);
    if (tensor.semantic.quant.has_value()) {
      TensorBufferQuantDescriptor quant;
      const QuantSpec& source = *tensor.semantic.quant;
      quant.axis = source.axis;
      if (!source.scales.empty()) {
        quant.scales.assign(source.scales.begin(), source.scales.end());
      } else {
        quant.scales.push_back(source.scale);
      }
      if (!source.zero_points.empty()) {
        quant.zero_points.assign(source.zero_points.begin(), source.zero_points.end());
      } else {
        quant.zero_points.push_back(source.zero_point);
      }
      descriptor_tensor.quant = std::move(quant);
    }
    out->tensors.push_back(std::move(descriptor_tensor));
    if (transport_bytes > (std::numeric_limits<std::size_t>::max() - running_offset)) {
      if (err) {
        *err = "tensor buffer descriptor: packed tensor offsets overflow";
      }
      return false;
    }
    running_offset += transport_bytes;
  }
  return true;
}

bool attach_tensor_set_meta_from_packed_tensors(GstBuffer* buffer, const TensorList& tensors,
                                                const std::string& parent_segment_name,
                                                std::string* err) {
  TensorBufferView descriptor;
  std::string descriptor_err;
  if (!tensor_buffer_descriptor_from_packed_tensors(tensors, parent_segment_name, &descriptor,
                                                    &descriptor_err)) {
    if (err) {
      *err = descriptor_err.empty() ? "tensor-set packed descriptor build failed" : descriptor_err;
    }
    return false;
  }
  return attach_tensor_set_meta_from_descriptor_view_impl(buffer, descriptor, err);
}

bool build_packed_tensor_set_backing(const Sample& bundle, const std::string& parent_segment_name,
                                     GstBuffer** out_buffer, GstCaps** out_caps, std::string* err) {
  if (!out_buffer || !out_caps) {
    if (err) {
      *err = "tensor-set packed backing missing output pointers";
    }
    return false;
  }
  *out_buffer = nullptr;
  *out_caps = nullptr;
  if (!sample_has_tensor_list(bundle) || bundle.tensors.empty()) {
    if (err) {
      *err = "tensor-set packed backing requires tensor list";
    }
    return false;
  }
  if (!build_tensor_set_envelope_caps(bundle, out_caps, err)) {
    return false;
  }

  std::size_t total_bytes = 0U;
  std::vector<std::size_t> tensor_transport_bytes;
  tensor_transport_bytes.reserve(bundle.tensors.size());
  for (const auto& tensor : bundle.tensors) {
    // Match tensor_buffer_descriptor_from_packed_tensors: lay out tightly unless
    // the tensor is genuinely tessellated (drop benign device alignment padding).
    const std::size_t bytes = tensor.semantic.tess.has_value()
                                  ? tensor_transport_span_bytes_for_materialization(tensor)
                                  : tensor_bytes_tight(tensor);
    if (bytes == 0U) {
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = "tensor-set packed backing encountered zero-sized tensor";
      }
      return false;
    }
    if (bytes > (std::numeric_limits<std::size_t>::max() - total_bytes)) {
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = "tensor-set packed backing size overflow";
      }
      return false;
    }
    tensor_transport_bytes.push_back(bytes);
    total_bytes += bytes;
  }

  GstBuffer* source_buffer =
      gst_buffer_new_allocate(nullptr, static_cast<gsize>(total_bytes), nullptr);
  if (!source_buffer) {
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = "tensor-set packed backing allocation failed";
    }
    return false;
  }

  GstMapInfo map{};
  if (!gst_buffer_map(source_buffer, &map, GST_MAP_WRITE)) {
    gst_buffer_unref(source_buffer);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = "tensor-set packed backing map failed";
    }
    return false;
  }

  std::size_t running_offset = 0U;
  for (std::size_t i = 0; i < bundle.tensors.size(); ++i) {
    std::string copy_err;
    if (!copy_tensor_transport_payload_to(bundle.tensors[i],
                                          static_cast<std::uint8_t*>(map.data) + running_offset,
                                          tensor_transport_bytes[i], &copy_err)) {
      gst_buffer_unmap(source_buffer, &map);
      gst_buffer_unref(source_buffer);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = copy_err.empty() ? "tensor-set packed backing tensor copy failed" : copy_err;
      }
      return false;
    }
    running_offset += tensor_transport_bytes[i];
  }
  gst_buffer_unmap(source_buffer, &map);

  GstBuffer* segmented = source_buffer;

  std::string preprocess_err;
  if (!copy_bundle_tensor_preprocess_meta(segmented, bundle.tensors, &preprocess_err)) {
    gst_buffer_unref(segmented);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = preprocess_err.empty() ? "tensor-set packed preprocess meta failed" : preprocess_err;
    }
    return false;
  }

  std::string attach_err;
  if (!attach_tensor_set_meta_from_packed_tensors(segmented, bundle.tensors, parent_segment_name,
                                                  &attach_err)) {
    gst_buffer_unref(segmented);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = attach_err.empty() ? "tensor-set packed meta attach failed" : attach_err;
    }
    return false;
  }

  *out_buffer = segmented;
  return true;
}

bool tensor_buffer_descriptor_from_materialized_tensor_set(
    const TensorList& tensors, const std::vector<TensorSetSegmentMaterialization>& carriers,
    TensorBufferView* out, std::string* err) {
  if (!out || tensors.size() != carriers.size()) {
    if (err) {
      *err = "tensor-set materialized descriptor carrier count mismatch";
    }
    return false;
  }

  out->stage_key = tensor_set_stage_key_from_tensors(tensors);
  out->tensors.clear();
  out->tensors.reserve(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& tensor = tensors[i];
    const auto& carrier = carriers[i];
    const std::size_t logical_bytes = tensor_bytes_tight(tensor);
    if (logical_bytes == 0U || carrier.buffer_name.empty() || logical_bytes > carrier.size_bytes) {
      if (err) {
        *err = "tensor-set materialized descriptor has an invalid carrier span";
      }
      return false;
    }

    TensorBufferTensorDescriptor descriptor;
    descriptor.logical_index =
        tensor.route.logical_index >= 0 ? tensor.route.logical_index : static_cast<int>(i);
    descriptor.physical_index = static_cast<int>(i);
    descriptor.backend_output_index = tensor.route.backend_output_index >= 0
                                          ? tensor.route.backend_output_index
                                          : descriptor.logical_index;
    descriptor.route_slot =
        tensor.route.route_slot >= 0 ? tensor.route.route_slot : descriptor.logical_index;
    descriptor.memory_index = static_cast<int>(i);
    descriptor.logical_name = !tensor.route.name.empty()
                                  ? tensor.route.name
                                  : "output" + std::to_string(descriptor.logical_index);
    descriptor.backend_name = tensor.route.backend_name;
    descriptor.segment_name = carrier.buffer_name;
    descriptor.byte_offset = 0;
    descriptor.size_bytes = logical_bytes;
    descriptor.dtype = tensor_set_dtype_from_tensor(tensor);
    descriptor.layout = tensor_set_layout_from_tensor(tensor);
    descriptor.shape = tensor.shape;
    descriptor.stride_bytes =
        packed_tensor_descriptor_strides(tensor, logical_bytes, logical_bytes);
    if (tensor.semantic.quant.has_value()) {
      TensorBufferQuantDescriptor quant;
      const QuantSpec& source = *tensor.semantic.quant;
      quant.axis = source.axis;
      if (source.scales.empty()) {
        quant.scales.push_back(source.scale);
      } else {
        quant.scales.assign(source.scales.begin(), source.scales.end());
      }
      if (source.zero_points.empty()) {
        quant.zero_points.push_back(source.zero_point);
      } else {
        quant.zero_points.assign(source.zero_points.begin(), source.zero_points.end());
      }
      descriptor.quant = std::move(quant);
    }
    out->tensors.push_back(std::move(descriptor));
  }
  return true;
}

bool build_materialized_tensor_set_backing(const Sample& bundle, GstBuffer** out_buffer,
                                           GstCaps** out_caps, std::string* err) {
  if (!out_buffer || !out_caps) {
    if (err) {
      *err = "tensor-set materialized backing missing output pointers";
    }
    return false;
  }
  *out_buffer = nullptr;
  *out_caps = nullptr;
  if (!sample_has_tensor_list(bundle) || bundle.tensors.empty()) {
    if (err) {
      *err = "tensor-set materialized backing requires tensor list";
    }
    return false;
  }
  if (!build_tensor_set_envelope_caps(bundle, out_caps, err)) {
    return false;
  }

  std::vector<TensorSetSegmentMaterialization> fields;
  fields.reserve(bundle.tensors.size());
  for (std::size_t i = 0; i < bundle.tensors.size(); ++i) {
    const auto& tensor = bundle.tensors[i];
    const std::size_t tensor_bytes = tensor_bytes_tight(tensor);
    if (tensor_bytes == 0U) {
      release_tensor_set_segments(&fields);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = "tensor-set materialized backing encountered zero-sized tensor";
      }
      return false;
    }

    GstBuffer* source_buffer =
        gst_buffer_new_allocate(nullptr, static_cast<gsize>(tensor_bytes), nullptr);
    if (!source_buffer) {
      release_tensor_set_segments(&fields);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = "tensor-set materialized backing buffer allocation failed";
      }
      return false;
    }
    GstMapInfo map{};
    if (!gst_buffer_map(source_buffer, &map, GST_MAP_WRITE)) {
      gst_buffer_unref(source_buffer);
      release_tensor_set_segments(&fields);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = "tensor-set materialized backing buffer map failed";
      }
      return false;
    }
    std::string copy_err;
    if (!copy_tensor_transport_payload_to(tensor, static_cast<std::uint8_t*>(map.data),
                                          tensor_bytes, &copy_err)) {
      gst_buffer_unmap(source_buffer, &map);
      gst_buffer_unref(source_buffer);
      release_tensor_set_segments(&fields);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = copy_err.empty() ? "tensor-set materialized backing tensor copy failed" : copy_err;
      }
      return false;
    }
    gst_buffer_unmap(source_buffer, &map);

    const std::string requested_name =
        !tensor_runtime_segment_name(tensor).empty()
            ? tensor_runtime_segment_name(tensor)
            : (!tensor.route.name.empty() ? tensor.route.name : std::string("memory"));
    TensorSetSegmentMaterialization entry;
    entry.buffer_name = unique_tensor_set_segment_name(requested_name, fields, i);
    entry.buffer = source_buffer;
    entry.size_bytes = tensor_bytes;
    fields.push_back(std::move(entry));
  }

  GstBuffer* segmented = gst_buffer_new();
  if (!segmented || fields.size() > gst_buffer_get_max_memory()) {
    if (segmented) {
      gst_buffer_unref(segmented);
    }
    release_tensor_set_segments(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = "tensor-set materialized backing exceeds GStreamer's memory-slot limit or allocation "
             "failed";
    }
    return false;
  }
  for (const auto& field : fields) {
    gst_buffer_append_memory(segmented, gst_memory_ref(gst_buffer_peek_memory(field.buffer, 0U)));
  }

  std::string preprocess_err;
  if (!copy_bundle_tensor_preprocess_meta(segmented, bundle.tensors, &preprocess_err)) {
    gst_buffer_unref(segmented);
    release_tensor_set_segments(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = preprocess_err.empty() ? "tensor-set materialized preprocess meta failed"
                                    : preprocess_err;
    }
    return false;
  }

  TensorBufferView descriptor;
  std::string descriptor_err;
  if (!tensor_buffer_descriptor_from_materialized_tensor_set(bundle.tensors, fields, &descriptor,
                                                             &descriptor_err)) {
    gst_buffer_unref(segmented);
    release_tensor_set_segments(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = descriptor_err.empty() ? "tensor-set materialized descriptor failed" : descriptor_err;
    }
    return false;
  }
  std::string attach_err;
  if (!attach_tensor_set_meta_from_descriptor_view_impl(segmented, descriptor, &attach_err)) {
    gst_buffer_unref(segmented);
    release_tensor_set_segments(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = attach_err.empty() ? "tensor-set materialized meta attach failed" : attach_err;
    }
    return false;
  }
  release_tensor_set_segments(&fields);
  *out_buffer = segmented;
  return true;
}

struct BundleTensorFieldMaterialization {
  Sample field;
  SampleSpec spec;
  std::string buffer_name;
  GstBuffer* buffer = nullptr;
};

std::string unique_segment_name(const std::string& requested_name,
                                const std::vector<BundleTensorFieldMaterialization>& existing,
                                std::size_t index) {
  const std::string base =
      requested_name.empty() ? ("memory" + std::to_string(index)) : requested_name;
  auto is_taken = [&](const std::string& candidate) {
    return std::any_of(existing.begin(), existing.end(),
                       [&](const BundleTensorFieldMaterialization& field) {
                         return field.buffer_name == candidate;
                       });
  };
  if (!is_taken(base)) {
    return base;
  }
  for (std::size_t suffix = 1U;; ++suffix) {
    const std::string candidate = base + "#" + std::to_string(suffix);
    if (!is_taken(candidate)) {
      return candidate;
    }
  }
}

bool tensor_buffer_descriptor_from_materialized_fields(
    GstBuffer* buffer, const Sample& bundle,
    const std::vector<BundleTensorFieldMaterialization>& fields, TensorBufferView* out,
    std::string* err) {
  if (!out) {
    if (err) {
      *err = "tensor buffer descriptor: missing output storage";
    }
    return false;
  }
  out->stage_key.clear();
  out->tensors.clear();
  if (!sample_has_tensor_list(bundle)) {
    if (err) {
      *err = "tensor buffer descriptor: bundle tensor list expected";
    }
    return false;
  }
  if (bundle.tensors.size() != fields.size()) {
    if (err) {
      *err = "tensor buffer descriptor: rebuilt field count mismatch";
    }
    return false;
  }

  out->stage_key = tensor_set_stage_key_from_tensors(bundle.tensors);
  out->tensors.reserve(fields.size());
  // `build_segmented_bundle_backing()` is the non-packed transport path. Even if
  // GStreamer represents that backing with a single GstMemory, the consumer-
  // visible tensor contract still needs one memory/segment slot per field.
  const bool use_parent_span_layout = false;
  const std::string parent_segment_name = (!fields.empty() && !fields.front().buffer_name.empty())
                                              ? fields.front().buffer_name
                                              : "memory0";
  std::size_t running_offset = 0U;
  for (std::size_t i = 0; i < bundle.tensors.size(); ++i) {
    const Tensor& tensor = bundle.tensors[i];
    const auto& field = fields[i];
    if (field.spec.required_bytes_actual <= 0) {
      if (err) {
        *err = "tensor buffer descriptor: rebuilt field has invalid byte size";
      }
      return false;
    }

    TensorBufferTensorDescriptor descriptor_tensor;
    descriptor_tensor.logical_index =
        tensor.route.logical_index >= 0 ? tensor.route.logical_index : static_cast<int>(i);
    descriptor_tensor.physical_index = static_cast<int>(i);
    descriptor_tensor.backend_output_index = tensor.route.backend_output_index >= 0
                                                 ? tensor.route.backend_output_index
                                                 : descriptor_tensor.logical_index;
    descriptor_tensor.route_slot =
        tensor.route.route_slot >= 0 ? tensor.route.route_slot : descriptor_tensor.logical_index;
    descriptor_tensor.memory_index = use_parent_span_layout ? 0 : static_cast<int>(i);
    descriptor_tensor.logical_name =
        !tensor.route.name.empty() ? tensor.route.name
                                   : ("output" + std::to_string(descriptor_tensor.logical_index));
    descriptor_tensor.backend_name = tensor.route.backend_name;
    descriptor_tensor.segment_name =
        use_parent_span_layout ? parent_segment_name : field.buffer_name;
    descriptor_tensor.byte_offset = use_parent_span_layout ? running_offset : 0U;
    descriptor_tensor.size_bytes = static_cast<std::size_t>(field.spec.required_bytes_actual);
    descriptor_tensor.dtype = tensor_set_dtype_from_tensor(tensor);
    descriptor_tensor.layout = tensor_set_layout_from_tensor(tensor);
    descriptor_tensor.shape = tensor.shape;
    descriptor_tensor.stride_bytes = tensor.strides_bytes;
    if (tensor.semantic.quant.has_value()) {
      TensorBufferQuantDescriptor quant;
      const QuantSpec& source = *tensor.semantic.quant;
      quant.axis = source.axis;
      if (!source.scales.empty()) {
        quant.scales.assign(source.scales.begin(), source.scales.end());
      } else {
        quant.scales.push_back(source.scale);
      }
      if (!source.zero_points.empty()) {
        quant.zero_points.assign(source.zero_points.begin(), source.zero_points.end());
      } else {
        quant.zero_points.push_back(source.zero_point);
      }
      descriptor_tensor.quant = std::move(quant);
    }
    if (use_parent_span_layout) {
      const std::size_t field_bytes = static_cast<std::size_t>(field.spec.required_bytes_actual);
      if (field_bytes > (std::numeric_limits<std::size_t>::max() - running_offset)) {
        if (err) {
          *err = "tensor buffer descriptor: materialized field offsets overflow";
        }
        return false;
      }
      running_offset += field_bytes;
    }
    out->tensors.push_back(std::move(descriptor_tensor));
  }

  return true;
}

bool attach_tensor_set_meta_from_materialized_fields(
    GstBuffer* buffer, const Sample& bundle,
    const std::vector<BundleTensorFieldMaterialization>& fields, std::string* err) {
  TensorBufferView descriptor;
  std::string descriptor_err;
  if (!tensor_buffer_descriptor_from_materialized_fields(buffer, bundle, fields, &descriptor,
                                                         &descriptor_err)) {
    if (err) {
      *err = descriptor_err.empty() ? "tensor buffer descriptor: materialized fields failed"
                                    : descriptor_err;
    }
    return false;
  }
  std::vector<std::string> name_table_storage;
  std::vector<SimaTensorDescriptorV2> flat_descriptors;
  std::vector<gdouble> quant_scales;
  std::vector<gint64> quant_zero_points;

  const auto intern_name = [&](const std::string& name) -> gint {
    if (name.empty()) {
      return -1;
    }
    auto it = std::find(name_table_storage.begin(), name_table_storage.end(), name);
    if (it != name_table_storage.end()) {
      return static_cast<gint>(std::distance(name_table_storage.begin(), it));
    }
    name_table_storage.push_back(name);
    return static_cast<gint>(name_table_storage.size() - 1U);
  };

  flat_descriptors.reserve(descriptor.tensors.size());
  for (const auto& tensor : descriptor.tensors) {
    SimaTensorDescriptorV2 flat{};
    flat.logical_index = tensor.logical_index;
    flat.physical_index = tensor.physical_index;
    flat.backend_output_index = tensor.backend_output_index;
    flat.route_slot = tensor.route_slot;
    flat.memory_index = tensor.memory_index;
    flat.logical_name_id = intern_name(tensor.logical_name);
    flat.backend_name_id = intern_name(tensor.backend_name);
    flat.segment_name_id = intern_name(tensor.segment_name);
    flat.byte_offset = tensor.byte_offset;
    flat.size_bytes = tensor.size_bytes;
    flat.dtype = tensor.dtype;
    flat.layout = tensor.layout;
    flat.rank =
        static_cast<guint>(std::min<std::size_t>(tensor.shape.size(), SIMA_TENSOR_SET_MAX_RANK));
    for (guint dim = 0; dim < flat.rank; ++dim) {
      flat.shape[dim] = tensor.shape[dim];
      if (dim < tensor.stride_bytes.size()) {
        flat.stride_bytes[dim] = tensor.stride_bytes[dim];
      }
    }
    if (tensor.quant.has_value()) {
      flat.has_quant = 1U;
      flat.quant_granularity = tensor.quant->granularity;
      flat.quant_axis = tensor.quant->axis;
      flat.quant_scales_offset = static_cast<guint>(quant_scales.size());
      flat.quant_scales_len = static_cast<guint>(tensor.quant->scales.size());
      flat.quant_zero_points_offset = static_cast<guint>(quant_zero_points.size());
      flat.quant_zero_points_len = static_cast<guint>(tensor.quant->zero_points.size());
      quant_scales.insert(quant_scales.end(), tensor.quant->scales.begin(),
                          tensor.quant->scales.end());
      quant_zero_points.insert(quant_zero_points.end(), tensor.quant->zero_points.begin(),
                               tensor.quant->zero_points.end());
    }
    flat_descriptors.push_back(flat);
  }

  std::vector<const gchar*> name_table;
  name_table.reserve(name_table_storage.size() + 1U);
  for (const auto& name : name_table_storage) {
    name_table.push_back(name.c_str());
  }
  name_table.push_back(nullptr);

  char* c_err = nullptr;
  const gboolean ok = simaai::gst::sima_tensor_buffer_attach_meta_flat(
      buffer, descriptor.stage_key.empty() ? nullptr : descriptor.stage_key.c_str(),
      flat_descriptors.data(), flat_descriptors.size(),
      name_table_storage.empty() ? nullptr : name_table.data(),
      quant_scales.empty() ? nullptr : quant_scales.data(), quant_scales.size(),
      quant_zero_points.empty() ? nullptr : quant_zero_points.data(), quant_zero_points.size(),
      &c_err);
  if (!ok) {
    if (err) {
      *err = c_err ? c_err : "tensor buffer descriptor: meta attach failed";
    }
    g_free(c_err);
    return false;
  }
  g_free(c_err);
  return true;
}

void release_bundle_tensor_fields(std::vector<BundleTensorFieldMaterialization>* fields) {
  if (!fields) {
    return;
  }
  for (auto& entry : *fields) {
    if (entry.buffer) {
      gst_buffer_unref(entry.buffer);
      entry.buffer = nullptr;
    }
  }
}

bool collect_bundle_tensor_fields(const Sample& bundle,
                                  std::vector<BundleTensorFieldMaterialization>* out_fields,
                                  GstCaps** out_caps, std::string* err, bool allow_zero_copy) {
  if (!out_fields) {
    if (err) {
      *err = "bundle field collection missing output vector";
    }
    return false;
  }
  if (out_caps) {
    *out_caps = nullptr;
  }

  auto append_field = [&](Sample field) -> bool {
    SampleSpec spec;
    std::string caps_err;
    if (!derive_field_spec(field, &spec, &caps_err)) {
      if (err) {
        *err = caps_err.empty() ? "Sample field caps missing" : caps_err;
      }
      return false;
    }

    std::string field_err;
    GstBuffer* buf = buffer_from_tensor_or_copy(field, spec, &field_err, allow_zero_copy);
    if (!buf) {
      if (err) {
        *err = field_err.empty() ? "Sample field buffer failed" : field_err;
      }
      return false;
    }
    buf = gst_buffer_make_writable(buf);
    if (!buf) {
      if (err) {
        *err = "Sample field buffer not writable";
      }
      return false;
    }

    if (out_caps && !*out_caps && !spec.caps_string.empty()) {
      *out_caps = gst_caps_from_string(spec.caps_string.c_str());
    }

    BundleTensorFieldMaterialization entry;
    entry.field = std::move(field);
    entry.spec = std::move(spec);
    const std::string requested_name =
        !entry.field.segment_name.empty()
            ? entry.field.segment_name
            : (!entry.field.stream_label.empty() ? entry.field.stream_label : std::string("field"));
    entry.buffer_name = unique_segment_name(requested_name, *out_fields, out_fields->size());
    entry.buffer = buf;
    out_fields->push_back(std::move(entry));
    return true;
  };

  if (sample_has_tensor_list(bundle)) {
    out_fields->reserve(bundle.tensors.size());
    for (const auto& tensor : bundle.tensors) {
      Sample field = tensor_sample_from_tensor(tensor, 0);
      field.owned = bundle.owned;
      field.payload_type =
          tensor.semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
      field.media_type =
          tensor.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
      if (!append_field(std::move(field))) {
        return false;
      }
    }
    return true;
  }

  out_fields->reserve(bundle.fields.size());
  for (const auto& field : bundle.fields) {
    if (!append_field(field)) {
      return false;
    }
  }
  return true;
}

bool build_segmented_bundle_backing(const Sample& bundle, GstBuffer** out_buffer,
                                    GstCaps** out_caps, std::string* err,
                                    bool allow_zero_copy = true) {
  if (!out_buffer || !out_caps) {
    if (err) {
      *err = "bundle segmented backing missing output pointers";
    }
    return false;
  }
  *out_buffer = nullptr;
  *out_caps = nullptr;

  std::vector<BundleTensorFieldMaterialization> fields;
  if (!collect_bundle_tensor_fields(bundle, &fields, out_caps, err, allow_zero_copy)) {
    release_bundle_tensor_fields(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    return false;
  }
  if (fields.empty()) {
    release_bundle_tensor_fields(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    return false;
  }

  GstBuffer* segmented = gst_buffer_new();
  const auto fail = [&](const std::string& detail) {
    if (segmented) {
      gst_buffer_unref(segmented);
    }
    release_bundle_tensor_fields(&fields);
    if (*out_caps) {
      gst_caps_unref(*out_caps);
      *out_caps = nullptr;
    }
    if (err) {
      *err = detail;
    }
    return false;
  };
  if (!segmented) {
    return fail("bundle backing allocation failed");
  }
  for (const auto& field : fields) {
    const guint memory_count = gst_buffer_n_memory(field.buffer);
    if (memory_count > gst_buffer_get_max_memory() - gst_buffer_n_memory(segmented)) {
      return fail("bundle backing exceeds GStreamer's memory-slot limit");
    }
    for (guint i = 0U; i < memory_count; ++i) {
      gst_buffer_append_memory(segmented, gst_memory_ref(gst_buffer_peek_memory(field.buffer, i)));
    }
    if (!gst_buffer_add_parent_buffer_meta(segmented, field.buffer)) {
      return fail("bundle backing failed to retain source buffer");
    }
  }

  if (!has_simaai_preprocess_meta(segmented)) {
    for (const auto& field : fields) {
      if (!field.buffer || !has_simaai_preprocess_meta(field.buffer)) {
        continue;
      }
      std::string copy_err;
      if (!copy_simaai_preprocess_meta(segmented, field.buffer, &copy_err)) {
        gst_buffer_unref(segmented);
        release_bundle_tensor_fields(&fields);
        if (*out_caps) {
          gst_caps_unref(*out_caps);
          *out_caps = nullptr;
        }
        if (err) {
          *err =
              copy_err.empty() ? "bundle segmented backing preprocess meta copy failed" : copy_err;
        }
        return false;
      }
      break;
    }
  }

  if (sample_has_tensor_list(bundle)) {
    std::string attach_err;
    if (!attach_tensor_set_meta_from_materialized_fields(segmented, bundle, fields, &attach_err)) {
      gst_buffer_unref(segmented);
      release_bundle_tensor_fields(&fields);
      if (*out_caps) {
        gst_caps_unref(*out_caps);
        *out_caps = nullptr;
      }
      if (err) {
        *err = attach_err.empty() ? "bundle segmented backing tensor-set meta failed" : attach_err;
      }
      return false;
    }
  }

  release_bundle_tensor_fields(&fields);
  *out_buffer = segmented;
  return true;
}

} // namespace

void attach_tensor_set_meta_from_tensors(GstBuffer* buffer, const TensorList& tensors) {
  attach_tensor_set_meta_from_tensors_impl(buffer, tensors);
}

bool buffer_has_dmabuf_memory(GstBuffer* buffer) {
  if (!buffer) {
    return false;
  }
  for (guint i = 0; i < gst_buffer_n_memory(buffer); ++i) {
    if (gst_is_dmabuf_memory(gst_buffer_peek_memory(buffer, i))) {
      return true;
    }
  }
  return false;
}

bool buffer_has_only_dmabuf_memory(GstBuffer* buffer) {
  if (!buffer || gst_buffer_n_memory(buffer) == 0U) {
    return false;
  }
  for (guint i = 0; i < gst_buffer_n_memory(buffer); ++i) {
    if (!gst_is_dmabuf_memory(gst_buffer_peek_memory(buffer, i))) {
      return false;
    }
  }
  return true;
}

bool holder_has_dmabuf_memory(const std::shared_ptr<void>& holder) {
  auto* sample = static_cast<GstSample*>(holder.get());
  return sample && GST_IS_SAMPLE(sample) && buffer_has_dmabuf_memory(gst_sample_get_buffer(sample));
}

bool tensor_has_dmabuf_memory(const Tensor& tensor) {
  if (!tensor.storage || tensor.storage->kind != StorageKind::GstSample ||
      !tensor.storage->holder) {
    return false;
  }
  auto* sample = static_cast<GstSample*>(tensor.storage->holder.get());
  GstBuffer* buffer = sample && GST_IS_SAMPLE(sample) ? gst_sample_get_buffer(sample) : nullptr;
  if (!buffer) {
    return false;
  }
  // A projected tensor can retain a mixed carrier. Its selected CPU memory must not
  // inherit another tensor's DMA policy merely because both retain the same GstSample.
  const guint count = gst_buffer_n_memory(buffer);
  if (count > 1U && tensor.route.memory_index >= 0 &&
      static_cast<guint>(tensor.route.memory_index) < count) {
    return gst_is_dmabuf_memory(gst_buffer_peek_memory(buffer, tensor.route.memory_index));
  }
  return buffer_has_dmabuf_memory(buffer);
}

bool tensor_has_certified_terminal_host_memory(const Tensor& tensor) {
  if (!tensor.storage || tensor.storage->kind != StorageKind::GstSample ||
      !tensor.storage->holder || !tensor.is_dense() || tensor.byte_offset < 0 ||
      (tensor.shape.empty() && !is_bound_dense_scalar(tensor)) || tensor.route.memory_index < -1)
    return false;
  auto* sample = static_cast<GstSample*>(tensor.storage->holder.get());
  auto* buffer = sample && GST_IS_SAMPLE(sample) ? gst_sample_get_buffer(sample) : nullptr;
  const guint count = buffer ? gst_buffer_n_memory(buffer) : 0U;
  int index = tensor.route.memory_index;
  if (index < 0 && count == 1U)
    index = 0;
  if (index < 0 || static_cast<guint>(index) >= count)
    return false;
  if (!tensor.strides_bytes.empty() && tensor.strides_bytes.size() != tensor.shape.size())
    return false;
  std::size_t span =
      tensor.has_tiled_storage() ? tensor.semantic.tess->storage_bytes : dtype_bytes(tensor.dtype);
  if (!span)
    return false;
  for (std::size_t i = 0; !tensor.has_tiled_storage() && i < tensor.shape.size(); ++i) {
    if (tensor.shape[i] <= 0)
      return false;
    const auto extent = static_cast<std::size_t>(tensor.shape[i]);
    if (tensor.strides_bytes.empty()) {
      if (!safe_mul(span, extent, &span))
        return false;
    } else {
      if (tensor.strides_bytes[i] < 0)
        return false;
      std::size_t tail = 0;
      if (!safe_mul(extent - 1U, static_cast<std::size_t>(tensor.strides_bytes[i]), &tail) ||
          !safe_add(span, tail, &span))
        return false;
    }
  }
  return ::simaai::scheduler::client::is_certified_terminal_host_span(
      buffer, gst_buffer_peek_memory(buffer, static_cast<guint>(index)),
      static_cast<std::size_t>(tensor.byte_offset), span);
}

bool tensor_has_framework_output_memory(const Tensor& tensor) {
  return tensor_has_dmabuf_memory(tensor) || tensor_has_certified_terminal_host_memory(tensor);
}

bool sample_has_certified_terminal_host_memory(const Sample& sample) {
  if (sample_has_tensor_list(sample))
    for (const auto& tensor : sample.tensors)
      if (tensor_has_certified_terminal_host_memory(tensor))
        return true;
  if (sample.tensor && tensor_has_certified_terminal_host_memory(*sample.tensor))
    return true;
  if (sample.kind == SampleKind::Bundle)
    for (const auto& field : sample.fields)
      if (sample_has_certified_terminal_host_memory(field))
        return true;
  return false;
}

bool sample_has_only_framework_output_memory(const Sample& sample) {
  bool found = false;
  if (sample_has_tensor_list(sample)) {
    for (const auto& tensor : sample.tensors) {
      found = true;
      if (!tensor_has_framework_output_memory(tensor))
        return false;
    }
  }
  if (sample.tensor.has_value()) {
    found = true;
    if (!tensor_has_framework_output_memory(*sample.tensor))
      return false;
  }
  if (sample.kind == SampleKind::Bundle) {
    for (const auto& field : sample.fields) {
      found = true;
      if (!sample_has_only_framework_output_memory(field))
        return false;
    }
  }
  return found;
}

bool sample_has_dmabuf_memory(const Sample& sample) {
  if (sample_has_tensor_list(sample)) {
    for (const auto& tensor : sample.tensors) {
      if (tensor_has_dmabuf_memory(tensor)) {
        return true;
      }
    }
  }
  if (sample.tensor.has_value() && tensor_has_dmabuf_memory(*sample.tensor)) {
    return true;
  }
  if (sample.kind == SampleKind::Bundle) {
    for (const auto& field : sample.fields) {
      if (sample_has_dmabuf_memory(field)) {
        return true;
      }
    }
  }
  return false;
}

bool sample_has_device_gstsample_producer_lifetime(const Sample& sample, bool require_expired) {
  if (sample_has_tensor_list(sample)) {
    for (const auto& tensor : sample.tensors) {
      if (tensor_has_device_gstsample_producer_lifetime_local(tensor, require_expired)) {
        return true;
      }
    }
  }
  if (sample.tensor.has_value() &&
      tensor_has_device_gstsample_producer_lifetime_local(*sample.tensor, require_expired)) {
    return true;
  }
  if (sample.kind == SampleKind::Bundle) {
    for (const auto& field : sample.fields) {
      if (sample_has_device_gstsample_producer_lifetime(field, require_expired)) {
        return true;
      }
    }
  }
  return false;
}

bool tensor_has_device_gstsample_producer_lifetime(const Tensor& tensor) {
  return tensor_has_device_gstsample_producer_lifetime_local(tensor, /*require_expired=*/false);
}

std::string cross_run_zero_copy_sample_error(const char* where) {
  return std::string(where ? where : "Run::push") +
         ": Cannot pass this zero-copy frame into another running graph. The frame was produced "
         "by another graph and must carry a live zero-copy loan before it can be reused safely. "
         "Use the normal public output path so the runtime can attach a loan, keep producer and "
         "consumer in one graph, or request owned/copy output for unsupported boundaries.";
}

bool sample_has_device_gstsample_holder(const Sample& sample) {
  if (sample_has_tensor_list(sample)) {
    for (const auto& tensor : sample.tensors) {
      if (tensor_has_device_gstsample_holder_local(tensor)) {
        return true;
      }
    }
  }
  if (sample.tensor.has_value() && tensor_has_device_gstsample_holder_local(*sample.tensor)) {
    return true;
  }
  if (sample.kind == SampleKind::Bundle) {
    for (const auto& field : sample.fields) {
      if (sample_has_device_gstsample_holder(field)) {
        return true;
      }
    }
  }
  return false;
}

int count_distinct_device_gstsample_holders(const Sample& sample) {
  std::vector<const void*> seen_storage;
  auto add_tensor = [&](const Tensor& tensor) {
    if (!tensor_has_device_gstsample_holder_local(tensor)) {
      return;
    }
    const void* key = tensor.storage.get();
    if (std::find(seen_storage.begin(), seen_storage.end(), key) == seen_storage.end()) {
      seen_storage.push_back(key);
    }
  };
  auto walk = [&](auto&& self, const Sample& s) -> void {
    if (sample_has_tensor_list(s)) {
      for (const auto& tensor : s.tensors) {
        add_tensor(tensor);
      }
    }
    if (s.tensor.has_value()) {
      add_tensor(*s.tensor);
    }
    if (s.kind == SampleKind::Bundle) {
      for (const auto& field : s.fields) {
        self(self, field);
      }
    }
  };
  walk(walk, sample);
  return static_cast<int>(seen_storage.size());
}

bool attach_zero_copy_loan_to_sample(const Sample& sample, const HolderLoanGatePtr& gate,
                                     std::string* err) {
  if (!gate || !gate->enabled()) {
    if (err) {
      *err = "producer output is not loan-managed";
    }
    return false;
  }
  std::vector<const void*> seen_storage;
  std::vector<std::shared_ptr<ZeroCopyLoanToken>> acquired;
  struct AcquiredStorage {
    std::shared_ptr<TensorBuffer> storage;
    std::shared_ptr<void> original_holder;
  };
  std::vector<AcquiredStorage> acquired_storage;
  auto attach_tensor = [&](const Tensor& tensor) -> bool {
    if (!tensor_has_device_gstsample_holder_local(tensor)) {
      return true;
    }
    const void* key = tensor.storage.get();
    if (std::find(seen_storage.begin(), seen_storage.end(), key) != seen_storage.end()) {
      return true;
    }
    seen_storage.push_back(key);
    std::weak_ptr<void> producer_lifetime_weak;
    {
      std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
      auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/true);
      if (!sidecar) {
        if (err) {
          *err = "zero-copy output loan bookkeeping is unavailable";
        }
        return false;
      }
      if (auto existing = sidecar->zero_copy_loan.lock()) {
        if (GstSample* sample = gst_sample_from_holder(tensor.storage->holder)) {
          attach_zero_copy_loan_weak_to_gst_sample_local(sample, existing);
        }
        return true;
      }
      if (sidecar->has_producer_stream_lifetime) {
        producer_lifetime_weak = sidecar->producer_stream_lifetime;
      }
    }
    if (!gate->try_acquire()) {
      if (err) {
        *err = "zero-copy output loan credits are exhausted";
      }
      return false;
    }
    std::shared_ptr<void> producer_lifetime = producer_lifetime_weak.lock();
    auto loan = std::make_shared<ZeroCopyLoanToken>(gate, std::move(producer_lifetime));
    auto original_holder = tensor.storage->holder;
    // Public-output loan credit tracks the exported Tensor holder lifetime, not the lifetime of
    // the producer's pooled GstSample/GstBuffer.  A weak marker on the GstSample lets holder-only
    // pushes discover the loan while the exported holder is alive without letting appsink/pool refs
    // pin credits after the public Sample is gone.  Cross-Run Sample pushes still discover the live
    // loan from this TensorBuffer sidecar and attach it to the downstream GstBuffer.
    tensor.storage->holder =
        std::shared_ptr<void>(original_holder.get(), [original_holder, loan](void*) mutable {
          original_holder.reset();
          loan.reset();
        });
    {
      std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
      auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/true);
      if (sidecar) {
        sidecar->zero_copy_loan = loan;
      }
    }
    if (GstSample* sample = gst_sample_from_holder(tensor.storage->holder)) {
      attach_zero_copy_loan_weak_to_gst_sample_local(sample, loan);
    }
    acquired.push_back(std::move(loan));
    acquired_storage.push_back({tensor.storage, std::move(original_holder)});
    return true;
  };
  bool ok = true;
  auto walk = [&](auto&& self, const Sample& s) -> void {
    if (!ok) {
      return;
    }
    if (sample_has_tensor_list(s)) {
      for (const auto& tensor : s.tensors) {
        if (!attach_tensor(tensor)) {
          ok = false;
          return;
        }
      }
    }
    if (s.tensor.has_value() && !attach_tensor(*s.tensor)) {
      ok = false;
      return;
    }
    if (s.kind == SampleKind::Bundle) {
      for (const auto& field : s.fields) {
        self(self, field);
        if (!ok) {
          return;
        }
      }
    }
  };
  walk(walk, sample);
  if (!ok) {
    for (auto& storage : acquired_storage) {
      if (storage.storage) {
        storage.storage->holder = std::move(storage.original_holder);
        std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
        auto* sidecar = tensor_buffer_sidecar_locked(storage.storage, /*create=*/false);
        if (sidecar) {
          sidecar->zero_copy_loan.reset();
        }
      }
    }
    for (auto& loan : acquired) {
      if (loan) {
        loan->release_once();
      }
    }
    return false;
  }
  return true;
}

bool sample_has_transferable_zero_copy_loan(const Sample& sample, std::string* reason) {
  bool saw_producer_backed_tensor = false;
  bool ok = true;
  auto check_tensor = [&](const Tensor& tensor) {
    if (!tensor_has_device_gstsample_producer_lifetime_local(tensor, /*require_expired=*/false)) {
      return;
    }
    saw_producer_backed_tensor = true;
    std::weak_ptr<void> producer_lifetime;
    std::weak_ptr<void> zero_copy_loan;
    {
      std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
      const auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/false);
      if (sidecar) {
        producer_lifetime = sidecar->producer_stream_lifetime;
        zero_copy_loan = sidecar->zero_copy_loan;
      }
    }
    if (producer_lifetime.expired()) {
      ok = false;
      if (reason) {
        *reason = "the producer graph is no longer running";
      }
      return;
    }
    if (zero_copy_loan.expired()) {
      ok = false;
      if (reason) {
        *reason = "the frame does not carry a live zero-copy loan";
      }
    }
  };
  auto walk = [&](auto&& self, const Sample& s) -> void {
    if (!ok) {
      return;
    }
    if (sample_has_tensor_list(s)) {
      for (const auto& tensor : s.tensors) {
        check_tensor(tensor);
        if (!ok) {
          return;
        }
      }
    }
    if (s.tensor.has_value()) {
      check_tensor(*s.tensor);
    }
    if (s.kind == SampleKind::Bundle) {
      for (const auto& field : s.fields) {
        self(self, field);
        if (!ok) {
          return;
        }
      }
    }
  };
  walk(walk, sample);
  if (!saw_producer_backed_tensor && reason) {
    *reason = "the sample does not contain a producer-owned zero-copy frame";
  }
  return ok && saw_producer_backed_tensor;
}

void attach_zero_copy_loans_to_gst_buffer(GstBuffer* buffer, const Sample& sample) {
  if (!buffer) {
    return;
  }
  std::vector<std::shared_ptr<void>> loans;
  collect_zero_copy_loans_from_sample(sample, &loans);
  if (loans.empty()) {
    return;
  }
  for (const auto& loan : loans) {
    attach_zero_copy_loan_to_gst_buffer_local(buffer, loan);
  }
}

bool sample_has_zero_copy_loans(const Sample& sample) {
  std::vector<std::shared_ptr<void>> loans;
  collect_zero_copy_loans_from_sample(sample, &loans);
  return !loans.empty();
}

bool realtime_credit_valid_for_sidecar(const RealtimeFrameCredit& credit) {
  return credit.namespace_id != 0 && !credit.stream_id.empty() && credit.frame_id >= 0;
}

void add_realtime_credit_dedup(std::vector<RealtimeFrameCredit>* out,
                               const RealtimeFrameCredit& credit) {
  if (!out || !realtime_credit_valid_for_sidecar(credit)) {
    return;
  }
  const auto found = std::find_if(out->begin(), out->end(), [&](const RealtimeFrameCredit& item) {
    return item.namespace_id == credit.namespace_id && item.stream_id == credit.stream_id &&
           item.frame_id == credit.frame_id && item.input_seq == credit.input_seq &&
           item.orig_input_seq == credit.orig_input_seq &&
           item.graph_private == credit.graph_private;
  });
  if (found == out->end()) {
    out->push_back(credit);
  }
}

void collect_attached_realtime_frame_credits_from_tensor(const Tensor& tensor,
                                                         std::vector<RealtimeFrameCredit>* out) {
  if (!out || !tensor.storage) {
    return;
  }
  std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
  const auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/false);
  if (!sidecar) {
    return;
  }
  for (const auto& credit : sidecar->realtime_frame_credits) {
    add_realtime_credit_dedup(out, credit);
  }
}

void collect_attached_realtime_frame_credits_from_sample(const Sample& sample,
                                                         std::vector<RealtimeFrameCredit>* out) {
  if (!out) {
    return;
  }
  if (sample.tensor.has_value()) {
    collect_attached_realtime_frame_credits_from_tensor(*sample.tensor, out);
  }
  for (const auto& tensor : sample.tensors) {
    collect_attached_realtime_frame_credits_from_tensor(tensor, out);
  }
  for (const auto& field : sample.fields) {
    collect_attached_realtime_frame_credits_from_sample(field, out);
  }
}

void attach_realtime_frame_credit_to_tensor(const Tensor& tensor,
                                            const RealtimeFrameCredit& credit) {
  if (!tensor.storage || !realtime_credit_valid_for_sidecar(credit)) {
    return;
  }
  RealtimeFrameCredit graph_credit = credit;
  graph_credit.graph_private = true;
  std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
  auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/true);
  if (!sidecar) {
    return;
  }
  add_realtime_credit_dedup(&sidecar->realtime_frame_credits, graph_credit);
}

std::vector<RealtimeFrameCredit> attached_realtime_frame_credits_from_sample(const Sample& sample) {
  std::vector<RealtimeFrameCredit> credits;
  collect_attached_realtime_frame_credits_from_sample(sample, &credits);
  return credits;
}

bool sample_has_attached_realtime_frame_credit(const Sample& sample) {
  return !attached_realtime_frame_credits_from_sample(sample).empty();
}

void attach_realtime_frame_credit_to_sample(const Sample& sample,
                                            const RealtimeFrameCredit& credit) {
  if (!realtime_credit_valid_for_sidecar(credit)) {
    return;
  }
  if (sample.tensor.has_value()) {
    attach_realtime_frame_credit_to_tensor(*sample.tensor, credit);
  }
  for (const auto& tensor : sample.tensors) {
    attach_realtime_frame_credit_to_tensor(tensor, credit);
  }
  for (const auto& field : sample.fields) {
    attach_realtime_frame_credit_to_sample(field, credit);
  }
}

bool holder_has_zero_copy_loans(const std::shared_ptr<void>& holder) {
  std::vector<std::shared_ptr<void>> loans;
  if (GstSample* sample = gst_sample_from_holder(holder)) {
    collect_zero_copy_loans_from_mini_object(GST_MINI_OBJECT(sample), &loans);
  }
  return !loans.empty();
}

bool attach_zero_copy_loans_from_holder_to_gst_buffer(GstBuffer* buffer,
                                                      const std::shared_ptr<void>& holder) {
  if (!buffer) {
    return false;
  }
  std::vector<std::shared_ptr<void>> loans;
  if (GstSample* sample = gst_sample_from_holder(holder)) {
    collect_zero_copy_loans_from_mini_object(GST_MINI_OBJECT(sample), &loans);
  }
  if (loans.empty()) {
    return false;
  }
  for (const auto& loan : loans) {
    attach_zero_copy_loan_to_gst_buffer_local(buffer, loan);
  }
  return true;
}

void attach_holder_release_to_sample(const Sample& sample, std::function<void()> on_release) {
  if (!on_release) {
    return;
  }
  auto shared_release = std::make_shared<std::function<void()>>(std::move(on_release));
  auto seen = std::make_shared<std::vector<const void*>>();
  auto attach_tensor = [&](const Tensor& tensor) {
    if (!tensor_has_device_gstsample_holder_local(tensor)) {
      return;
    }
    const void* key = tensor.storage.get();
    if (std::find(seen->begin(), seen->end(), key) != seen->end()) {
      return;
    }
    seen->push_back(key);
    {
      std::lock_guard<std::mutex> lock(tensor_buffer_sidecar_mutex());
      auto* sidecar = tensor_buffer_sidecar_locked(tensor.storage, /*create=*/true);
      if (!sidecar || sidecar->holder_loan_release_attached) {
        return;
      }
      sidecar->holder_loan_release_attached = true;
    }
    auto original_holder = tensor.storage->holder;
    tensor.storage->holder = std::shared_ptr<void>(
        original_holder.get(), [original_holder, shared_release](void*) mutable {
          original_holder.reset();
          if (*shared_release) {
            (*shared_release)();
          }
        });
  };
  auto walk = [&](auto&& self, const Sample& s) -> void {
    if (sample_has_tensor_list(s)) {
      for (const auto& tensor : s.tensors) {
        attach_tensor(tensor);
      }
    }
    if (s.tensor.has_value()) {
      attach_tensor(*s.tensor);
    }
    if (s.kind == SampleKind::Bundle) {
      for (const auto& field : s.fields) {
        self(self, field);
      }
    }
  };
  walk(walk, sample);
}

void mark_sample_producer_stream_lifetime(Sample& sample, std::shared_ptr<void> lifetime_token) {
  if (!lifetime_token) {
    return;
  }
  auto walk = [&](auto&& self, Sample& s) -> void {
    if (s.tensor.has_value()) {
      mark_tensor_producer_lifetime(*s.tensor, lifetime_token);
    }
    for (auto& tensor : s.tensors) {
      mark_tensor_producer_lifetime(tensor, lifetime_token);
    }
    for (auto& field : s.fields) {
      self(self, field);
    }
  };
  walk(walk, sample);
}

bool tensor_buffer_view_from_tensors(const TensorList& tensors, TensorBufferView* out,
                                     std::string* err) {
  return tensor_buffer_view_from_tensors_impl(tensors, out, err);
}

bool tensor_buffer_view_from_sample(const Sample& sample, TensorBufferView* out, std::string* err) {
  return tensor_buffer_view_from_sample_impl(sample, out, err);
}

bool tensor_buffer_descriptor_from_sample(GstSample* sample, TensorBufferView* out,
                                          std::string* err) {
  return tensor_buffer_descriptor_from_sample_impl(sample, out, err);
}

bool tensor_buffer_view_from_ingress_sample(const Sample& sample, TensorBufferView* out,
                                            std::string* err) {
  const auto fail = [err](const std::string& text) {
    if (err) {
      *err = "ingress carriers: " + text;
    }
    return false;
  };
  if (!out) {
    return fail("missing output view");
  }
  *out = TensorBufferView{};
  const Sample canonical = canonicalize_tensor_transport_sample(sample);
  if (!sample_has_tensor_list(canonical) || canonical.tensors.empty()) {
    return fail("a process on the Dataflow backend describes the carriers of a tensor list only "
                "(a bundle's are GStreamer's segmented buffer)");
  }
  const TensorList& tensors = canonical.tensors;
  const auto cpu = [](const Tensor& t) {
    return t.storage->kind == StorageKind::CpuOwned || t.storage->kind == StorageKind::CpuExternal;
  };
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& t = tensors[i];
    const std::string which = "tensor " + std::to_string(i);
    if (!t.storage) {
      return fail(which + " has no storage");
    }
    if (t.semantic.tess || t.is_composite() || !t.is_dense()) {
      return fail(which + " is tessellated or planar");
    }
    if (t.semantic.image) {
      return fail(which + " is an image, whose carrier is GStreamer's video buffer");
    }
    if (!cpu(t) && t.storage->kind != StorageKind::DeviceHandle) {
      return fail(which + " is " + storage_kind_name(t.storage->kind) +
                  " storage, which only GStreamer's envelope describes");
    }
    if (tensor_bytes_tight(t) == 0U) {
      return fail(which + " has no payload");
    }
    // Its bytes must lie inside its storage, as the envelope reads them: in place (a contiguous
    // CPU view wrapped) or through the checked dense read (map_dense_tensor_read; a strided view
    // copied by copy_dense_strided_to_contiguous, which takes positive strides only).
    if (const char* bounds = dense_storage_bounds_error(t)) {
      return fail(which + ": " + bounds);
    }
    if (cpu(t)) {
      if (!map_dense_tensor_read(t).data) {
        return fail(which + " is not inside its storage");
      }
      if (!t.is_contiguous() && !t.strides_bytes.empty()) {
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
          if (t.shape[d] <= 0 || t.strides_bytes[d] <= 0) {
            return fail(which + " is a strided view with a stride that is not positive");
          }
        }
      }
    }
  }
  if (tensors.size() == 1U && cpu(tensors.front())) {
    // One tensor of CPU memory: the envelope wraps its bytes, or packs a strided view's, in one
    // carrier of its tight size (make_sample_holder_from_bundle's single-tensor branch).
    const Tensor& t = tensors.front();
    const std::size_t bytes = tensor_bytes_tight(t);
    std::string name = tensor_runtime_segment_name(t);
    if (!t.is_contiguous()) {
      const std::string requested =
          !name.empty() ? name : (!t.route.name.empty() ? t.route.name : std::string("memory"));
      name = unique_tensor_set_segment_name(requested, {}, 0U);
    } else if (name.empty()) {
      name = "memory";
    }
    if (!tensor_buffer_descriptor_from_materialized_tensor_set(
            tensors, {TensorSetSegmentMaterialization{name, nullptr, bytes}}, out, err)) {
      return false;
    }
    out->segments.push_back(Segment{name, bytes});
  } else {
    // The envelope's multi-source backing: each CPU tensor its own carrier at offset zero (its
    // bytes wrapped, or packed when strided); a device tensor the carrier of its allocation,
    // shared by every tensor of that allocation, at its own offset. Indices and segment names
    // as attach_public_tensor_views publishes them.
    TensorList described = tensors;
    std::vector<int> memory_indices;
    std::vector<std::uint64_t> carriers;
    std::vector<const void*> allocations;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const Tensor& t = tensors[i];
      if (cpu(t)) {
        const std::size_t bytes = tensor_bytes_tight(t);
        described[i].byte_offset = 0;
        described[i].strides_bytes = packed_tensor_descriptor_strides(t, bytes, bytes);
        memory_indices.push_back(static_cast<int>(carriers.size()));
        carriers.push_back(bytes);
        allocations.push_back(nullptr);
        continue;
      }
      const void* allocation = t.storage->holder ? t.storage->holder.get() : t.storage.get();
      const auto same = std::find(allocations.begin(), allocations.end(), allocation);
      if (same != allocations.end()) {
        memory_indices.push_back(static_cast<int>(same - allocations.begin()));
      } else {
        memory_indices.push_back(static_cast<int>(carriers.size()));
        carriers.push_back(t.storage->size_bytes);
        allocations.push_back(allocation);
      }
      described[i].route.memory_index = 0;
    }
    if (!tensor_buffer_descriptor_from_tensors(described, out, err)) {
      return false;
    }
    for (std::size_t i = 0; i < out->tensors.size(); ++i) {
      auto& view = out->tensors[i];
      view.logical_index = static_cast<int>(i);
      view.physical_index = static_cast<int>(i);
      view.backend_output_index = static_cast<int>(i);
      view.route_slot = static_cast<int>(i);
      view.memory_index = memory_indices[i];
      view.segment_name = "memory" + std::to_string(view.memory_index);
      const auto carrier =
          std::min<std::uint64_t>(carriers[static_cast<std::size_t>(view.memory_index)],
                                  tensor_runtime_segment_size(described[i]));
      if (view.byte_offset < 0 || static_cast<std::uint64_t>(view.byte_offset) >= carrier) {
        return fail("public input view has no readable physical carrier");
      }
    }
    for (std::size_t m = 0; m < carriers.size(); ++m) {
      out->segments.push_back(Segment{"memory" + std::to_string(m), carriers[m]});
    }
  }
  // As tensor_buffer_view_from_runtime_view reads them back: all-zero strides are the dense
  // default, and a carrier's required extent is the farthest byte a tensor of it reads.
  out->required_segment_extents.assign(out->segments.size(), 0U);
  for (auto& view : out->tensors) {
    if (!view.stride_bytes.empty() &&
        std::all_of(view.stride_bytes.begin(), view.stride_bytes.end(),
                    [](std::int64_t stride) { return stride == 0; })) {
      view.stride_bytes.clear();
    }
    std::uint64_t span = view.size_bytes;
    std::uint64_t elements = 1U;
    for (const std::int64_t d : view.shape) {
      elements *= static_cast<std::uint64_t>(std::max<std::int64_t>(d, 1));
    }
    if (!view.stride_bytes.empty() && view.stride_bytes.size() == view.shape.size()) {
      std::uint64_t last = 0U;
      for (std::size_t d = 0; d < view.shape.size(); ++d) {
        if (view.shape[d] > 0 && view.stride_bytes[d] > 0) {
          last += static_cast<std::uint64_t>(view.shape[d] - 1) *
                  static_cast<std::uint64_t>(view.stride_bytes[d]);
        }
      }
      span = std::max<std::uint64_t>(span, last + view.size_bytes /
                                                      std::max<std::uint64_t>(elements, 1U));
    }
    auto& extent = out->required_segment_extents[static_cast<std::size_t>(view.memory_index)];
    extent = std::max<std::uint64_t>(extent, static_cast<std::uint64_t>(view.byte_offset) + span);
  }
  if (err) {
    err->clear();
  }
  return true;
}

std::shared_ptr<void> make_sample_holder_from_bundle(const Sample& bundle, std::string* err,
                                                     bool allow_zero_copy) {
  if (!sample_has_tensor_list(bundle) && bundle.kind != SampleKind::Bundle) {
    if (err)
      *err = "Sample tensor-list or bundle payload expected";
    return {};
  }
  if (!sample_has_tensor_list(bundle) && bundle.fields.empty()) {
    if (err)
      *err = "Sample multi-output payload has no fields";
    return {};
  }
  if (sample_debug_enabled()) {
    log_bundle(bundle);
  }

  GstBuffer* sample_buf = nullptr;
  GstCaps* sample_caps = nullptr;
  if (sample_has_tensor_list(bundle)) {
    GstBuffer* shared_buffer = nullptr;
    GstCaps* shared_caps = nullptr;
    if (allow_zero_copy &&
        try_collect_shared_bundle_backing(bundle, &shared_buffer, &shared_caps)) {
      sample_buf = gst_buffer_ref(shared_buffer);
      gst_buffer_unref(shared_buffer);
      sample_caps = shared_caps;
      if (bundle.payload_type == PayloadType::Tensor ||
          bundle.media_type == "application/vnd.simaai.tensor") {
        // This is an owned parent-retaining envelope, not the held source.
        // Reauthoring public subset/order descriptors is a legacy boundary and
        // must retire the immutable publication before attaching new views.
        if (!simaai::gst::tensor_buffer_materialize_publication(sample_buf, err)) {
          gst_buffer_unref(sample_buf);
          if (sample_caps)
            gst_caps_unref(sample_caps);
          return {};
        }
        TensorList source_views = bundle.tensors;
        std::vector<int> memory_indices;
        memory_indices.reserve(source_views.size());
        for (auto& tensor : source_views) {
          const int memory_index = tensor_source_memory_index(tensor, sample_buf);
          if (memory_index < 0) {
            gst_buffer_unref(sample_buf);
            if (sample_caps) {
              gst_caps_unref(sample_caps);
            }
            if (err) {
              *err = "tensor-set shared view references invalid source memory index";
            }
            return {};
          }
          tensor.route.memory_index = memory_index;
          memory_indices.push_back(memory_index);
        }
        if (sample_caps) {
          gst_caps_unref(sample_caps);
          sample_caps = nullptr;
        }
        if (!build_tensor_set_envelope_caps(bundle, &sample_caps, err) ||
            !attach_public_tensor_views(sample_buf, source_views, memory_indices, err)) {
          gst_buffer_unref(sample_buf);
          if (sample_caps) {
            gst_caps_unref(sample_caps);
          }
          return {};
        }
      }
      if (sample_debug_enabled() && sample_buf) {
        std::fprintf(stderr, "[SAMPLE] tensor-set reusing shared backing buffer bytes=%zu\n",
                     static_cast<size_t>(gst_buffer_get_size(sample_buf)));
      }
      // Plan 1: framework owns preproc_axis_perm. Plugin-written meta on the
      // shared backing buffer carries geometry/affine/flags but never
      // axis_perm; merge the user-resolved layout_convert.perm onto it
      // here without overwriting plugin-authored fields.
      for (const Tensor& t : bundle.tensors) {
        if (t.semantic.preprocess.has_value() && t.semantic.preprocess->has_axis_perm()) {
          (void)merge_simaai_preprocess_axis_perm(sample_buf, t.semantic.preprocess->axis_perm);
          break;
        }
      }
    } else if (bundle.tensors.size() == 1U && bundle.fields.empty()) {
      Sample first_field = tensor_field_with_envelope(bundle.tensors.front(), bundle);

      SampleSpec direct_spec;
      std::string direct_err;
      if (!derive_field_spec(first_field, &direct_spec, &direct_err)) {
        if (err) {
          *err = direct_err.empty() ? "Sample single tensor field spec failed" : direct_err;
        }
        return {};
      }
      const Tensor& tensor = bundle.tensors.front();
      const bool dense_cpu_tensor = direct_spec.kind == SampleMediaKind::Tensor &&
                                    tensor.is_dense() && !tensor.semantic.tess && tensor.storage &&
                                    (tensor.storage->kind == StorageKind::CpuOwned ||
                                     tensor.storage->kind == StorageKind::CpuExternal);
      if (dense_cpu_tensor && !tensor.is_contiguous()) {
        // The generic tensor adapter copies a flat byte span. Use the existing
        // logical materializer for strided CPU views, exactly as for a tensor list.
        // This replaces that copy; it does not add a second payload allocation.
        if (!build_materialized_tensor_set_backing(bundle, &sample_buf, &sample_caps,
                                                   &direct_err)) {
          if (err)
            *err = direct_err;
          return {};
        }
      } else {
        sample_buf =
            buffer_from_tensor_or_copy(first_field, direct_spec, &direct_err, allow_zero_copy);
        if (!sample_buf) {
          if (err) {
            *err = direct_err.empty() ? "Sample single tensor buffer materialization failed"
                                      : direct_err;
          }
          return {};
        }
        if (!direct_spec.caps_string.empty()) {
          sample_caps = gst_caps_from_string(direct_spec.caps_string.c_str());
        }
        if (dense_cpu_tensor) {
          // CPU wrapping exposes the selected view at offset zero, even when its
          // allocation starts earlier. Describe that actual carrier, not retained
          // producer offsets. The holder keeps the original allocation alive.
          const std::string segment = !tensor_runtime_segment_name(tensor).empty()
                                          ? tensor_runtime_segment_name(tensor)
                                          : "memory";
          const std::vector<TensorSetSegmentMaterialization> carriers{
              {segment, sample_buf, gst_buffer_get_size(sample_buf)}};
          TensorBufferView descriptor;
          if (gst_buffer_n_memory(sample_buf) != 1U ||
              !tensor_buffer_descriptor_from_materialized_tensor_set(bundle.tensors, carriers,
                                                                     &descriptor, &direct_err) ||
              !attach_tensor_set_meta_from_descriptor_view_impl(sample_buf, descriptor,
                                                                &direct_err)) {
            gst_buffer_unref(sample_buf);
            if (sample_caps)
              gst_caps_unref(sample_caps);
            if (err)
              *err = direct_err.empty() ? "Sample single CPU tensor has no unique carrier"
                                        : direct_err;
            return {};
          }
        }
      }
      if (sample_debug_enabled()) {
        std::fprintf(stderr, "[SAMPLE] tensor-set direct single-tensor backing bytes=%zu\n",
                     static_cast<size_t>(gst_buffer_get_size(sample_buf)));
      }
    } else {
      std::string backing_err;
      bool built = false;
      if (allow_zero_copy) {
        built = try_build_multi_source_tensor_set_backing(bundle, &sample_buf, &sample_caps,
                                                          &backing_err);
      }
      // Zero-copy is a preference for CPU inputs, but a DMA sibling must
      // never be materialized implicitly when the shared envelope cannot fit.
      if (!built && (!allow_zero_copy || !sample_has_dmabuf_memory(bundle))) {
        if (const auto packed_parent = packed_tensor_set_parent_segment_name(bundle)) {
          built = build_packed_tensor_set_backing(bundle, *packed_parent, &sample_buf, &sample_caps,
                                                  &backing_err);
        } else {
          built = build_materialized_tensor_set_backing(bundle, &sample_buf, &sample_caps,
                                                        &backing_err);
        }
      }
      if (!built) {
        if (err) {
          *err = backing_err.empty() ? "Sample tensor-set backing failed" : backing_err;
        }
        return {};
      }
    }
  } else {
    GstBuffer* shared_buffer = nullptr;
    GstCaps* shared_caps = nullptr;
    std::string segmented_err;
    if (build_segmented_bundle_backing(bundle, &sample_buf, &sample_caps, &segmented_err,
                                       allow_zero_copy)) {
      if (sample_debug_enabled() && sample_buf) {
        std::fprintf(stderr, "[SAMPLE] bundle materialized segmented backing bytes=%zu\n",
                     static_cast<size_t>(gst_buffer_get_size(sample_buf)));
      }
    } else if (allow_zero_copy &&
               try_collect_shared_bundle_backing(bundle, &shared_buffer, &shared_caps)) {
      sample_buf = gst_buffer_ref(shared_buffer);
      gst_buffer_unref(shared_buffer);
      sample_caps = shared_caps;
      if (sample_debug_enabled() && sample_buf) {
        std::fprintf(stderr, "[SAMPLE] bundle reusing shared backing buffer bytes=%zu\n",
                     static_cast<size_t>(gst_buffer_get_size(sample_buf)));
      }
    } else {
      sample_buf = gst_buffer_new();
    }
  }
  if (!sample_buf) {
    if (sample_caps) {
      gst_caps_unref(sample_caps);
    }
    if (err)
      *err = "Sample buffer allocation failed";
    return {};
  }
  if (!gst_buffer_is_writable(sample_buf)) {
    GstBuffer* sample_buf_before_writable = gst_buffer_ref(sample_buf);
    sample_buf = gst_buffer_make_writable(sample_buf);
    if (!sample_buf) {
      gst_buffer_unref(sample_buf_before_writable);
      if (sample_caps) {
        gst_caps_unref(sample_caps);
      }
      if (err) {
        *err = "Sample buffer not writable";
      }
      return {};
    }
    std::string sample_meta_err;
    if (!restore_preprocess_meta_after_make_writable(sample_buf, sample_buf_before_writable,
                                                     &sample_meta_err)) {
      gst_buffer_unref(sample_buf_before_writable);
      gst_buffer_unref(sample_buf);
      if (sample_caps) {
        gst_caps_unref(sample_caps);
      }
      if (err) {
        *err = sample_meta_err.empty() ? "Sample buffer preprocess meta restore failed"
                                       : sample_meta_err;
      }
      return {};
    }
    gst_buffer_unref(sample_buf_before_writable);
  }

  if (sample_has_tensor_list(bundle) && !bundle.tensors.empty()) {
    for (const Tensor& t : bundle.tensors) {
      if (t.semantic.preprocess.has_value()) {
        if (!has_simaai_preprocess_meta(sample_buf)) {
          (void)write_simaai_preprocess_meta(sample_buf, *t.semantic.preprocess);
        }
        if (t.semantic.preprocess->has_axis_perm()) {
          (void)merge_simaai_preprocess_axis_perm(sample_buf, t.semantic.preprocess->axis_perm);
        }
        break;
      }
    }
  }

  if (bundle.media_type == "video/x-raw") {
    Sample first_field;
    bool have_first_field = false;
    if (sample_has_tensor_list(bundle) && !bundle.tensors.empty()) {
      first_field = tensor_field_with_envelope(bundle.tensors.front(), bundle);
      have_first_field = true;
    } else if (!bundle.fields.empty()) {
      first_field = bundle.fields.front();
      have_first_field = true;
    }

    if (have_first_field) {
      SampleSpec outer_spec;
      std::string outer_spec_err;
      if (!derive_field_spec(first_field, &outer_spec, &outer_spec_err)) {
        gst_buffer_unref(sample_buf);
        if (sample_caps) {
          gst_caps_unref(sample_caps);
        }
        if (err) {
          *err = outer_spec_err.empty() ? "Sample outer video caps missing" : outer_spec_err;
        }
        return {};
      }
      // A DMA Tensor may have tensor caps even though this application boundary
      // explicitly interprets its unchanged allocation as an image.
      if (!sample_caps || gst_caps_is_empty(sample_caps) || gst_caps_is_any(sample_caps) ||
          !gst_structure_has_name(gst_caps_get_structure(sample_caps, 0), "video/x-raw")) {
        if (sample_caps) {
          gst_caps_unref(sample_caps);
        }
        sample_caps = gst_caps_from_string(outer_spec.caps_string.c_str());
      }
      std::string outer_meta_err;
      const GstVideoMeta* native_video = allow_zero_copy && sample_has_dmabuf_memory(first_field)
                                             ? gst_buffer_get_video_meta(sample_buf)
                                             : nullptr;
      // A shared DMA carrier keeps the producer's physical layout and span;
      // logical Tensor views remain in the TensorSet descriptor. Reauthoring
      // GstVideoMeta here can shrink padding or rebase multi-memory planes.
      if (!native_video && !attach_video_meta(&sample_buf, outer_spec, &outer_meta_err)) {
        gst_buffer_unref(sample_buf);
        if (sample_caps) {
          gst_caps_unref(sample_caps);
        }
        if (err) {
          *err = outer_meta_err.empty() ? "Sample outer video meta attach failed" : outer_meta_err;
        }
        return {};
      }
    }
  }

  GstCustomMeta* meta = gst_buffer_get_custom_meta(sample_buf, kSampleMetaName);
  if (!meta) {
    meta = gst_buffer_add_custom_meta(sample_buf, kSampleMetaName);
  }
  GstStructure* s = meta ? gst_custom_meta_get_structure(meta) : nullptr;
  if (!s) {
    gst_buffer_unref(sample_buf);
    if (sample_caps) {
      gst_caps_unref(sample_caps);
    }
    if (err)
      *err = "Sample meta attach failed";
    return {};
  }
  const std::optional<int64_t> bundle_input_seq =
      bundle.input_seq >= 0 ? std::optional<int64_t>(bundle.input_seq) : std::nullopt;
  const std::optional<int64_t> bundle_orig_input_seq =
      bundle.orig_input_seq >= 0 ? std::optional<int64_t>(bundle.orig_input_seq) : bundle_input_seq;
  ensure_sima_meta_fields(
      sample_buf, bundle.frame_id >= 0 ? std::optional<int64_t>(bundle.frame_id) : std::nullopt,
      bundle_input_seq, bundle_orig_input_seq,
      bundle.stream_id.empty() ? std::nullopt : std::optional<std::string>(bundle.stream_id),
      std::optional<std::string>("bundle"));
  // Bundle policy: outer attributes live on GstSimaMeta, where every read path expects them;
  // child attributes remain on their own buffers. Writing unconditionally also clears stale
  // attributes on a reused destination.
  if (!gst_internal::write_attributes(sample_buf, bundle.attributes)) {
    gst_buffer_unref(sample_buf);
    if (sample_caps) {
      gst_caps_unref(sample_caps);
    }
    if (err) {
      *err = "Sample outer attributes attach failed";
    }
    return {};
  }

  if (sample_has_tensor_list(bundle)) {
    gst_structure_remove_field(s, "fields");
    if (!simaai::gst::tensor_buffer_has_canonical_meta(sample_buf)) {
      attach_tensor_set_meta_from_tensors(sample_buf, bundle.tensors);
    }
    if (sample_debug_enabled()) {
      std::string accessor_err;
      simaai::scheduler::client::TensorBufferView diagnostic_view;
      const bool accessor_valid = simaai::scheduler::client::tensor_buffer_create_view(
          sample_buf, nullptr, &diagnostic_view, &accessor_err);
      std::fprintf(stderr,
                   "[SAMPLE] tensor-set final buffer memories=%u bytes=%zu accessor_ok=%d err=%s\n",
                   static_cast<unsigned>(gst_buffer_n_memory(sample_buf)),
                   static_cast<size_t>(gst_buffer_get_size(sample_buf)), accessor_valid ? 1 : 0,
                   accessor_err.empty() ? "<empty>" : accessor_err.c_str());
    }
  } else {
    GValue list = G_VALUE_INIT;
    g_value_init(&list, GST_TYPE_LIST);

    for (const auto& field : bundle.fields) {
      SampleSpec spec;
      std::string caps_err;
      if (!derive_field_spec(field, &spec, &caps_err)) {
        gst_buffer_unref(sample_buf);
        if (err)
          *err = caps_err.empty() ? "Sample field caps missing" : caps_err;
        return {};
      }

      std::string field_err;
      GstBuffer* buf = buffer_from_tensor_or_copy(field, spec, &field_err, allow_zero_copy);
      if (!buf) {
        gst_buffer_unref(sample_buf);
        if (err)
          *err = field_err.empty() ? "Sample field buffer failed" : field_err;
        return {};
      }
      if (sample_debug_enabled()) {
        std::fprintf(stderr, "[SAMPLE] field name=%s caps_string=%s\n",
                     !field.stream_label.empty()
                         ? field.stream_label.c_str()
                         : (field.segment_name.empty() ? "field" : field.segment_name.c_str()),
                     spec.caps_string.empty() ? "<empty>" : spec.caps_string.c_str());
      }
      if (sample_bytes_enabled()) {
        const size_t buf_bytes = static_cast<size_t>(gst_buffer_get_size(buf));
        std::fprintf(stderr, "[SAMPLE] bundle field=%s buffer-bytes=%zu\n",
                     !field.stream_label.empty()
                         ? field.stream_label.c_str()
                         : (field.segment_name.empty() ? "field" : field.segment_name.c_str()),
                     buf_bytes);
      }
      GstBuffer* field_buf_before_writable = gst_buffer_ref(buf);
      buf = gst_buffer_make_writable(buf);
      if (!buf) {
        gst_buffer_unref(field_buf_before_writable);
        gst_buffer_unref(sample_buf);
        if (err)
          *err = "Sample field buffer not writable";
        return {};
      }
      std::string field_meta_err;
      if (!restore_preprocess_meta_after_make_writable(buf, field_buf_before_writable,
                                                       &field_meta_err)) {
        gst_buffer_unref(field_buf_before_writable);
        gst_buffer_unref(buf);
        gst_buffer_unref(sample_buf);
        if (err) {
          *err = field_meta_err.empty() ? "Sample field preprocess meta restore failed"
                                        : field_meta_err;
        }
        return {};
      }
      gst_buffer_unref(field_buf_before_writable);

      const std::string buffer_name =
          !field.segment_name.empty()
              ? field.segment_name
              : (!field.stream_label.empty() ? field.stream_label : std::string("field"));
      const std::optional<int64_t> field_input_seq =
          bundle.input_seq >= 0
              ? std::optional<int64_t>(bundle.input_seq)
              : (field.input_seq >= 0 ? std::optional<int64_t>(field.input_seq) : std::nullopt);
      const std::optional<int64_t> field_orig_input_seq =
          bundle.orig_input_seq >= 0
              ? std::optional<int64_t>(bundle.orig_input_seq)
              : (field.orig_input_seq >= 0 ? std::optional<int64_t>(field.orig_input_seq)
                                           : field_input_seq);
      update_simaai_meta_fields(
          buf, bundle.frame_id >= 0 ? std::optional<int64_t>(bundle.frame_id) : std::nullopt,
          field_input_seq, field_orig_input_seq,
          bundle.stream_id.empty() ? std::nullopt : std::optional<std::string>(bundle.stream_id),
          buffer_name);
      ensure_sima_meta_fields(
          buf, bundle.frame_id >= 0 ? std::optional<int64_t>(bundle.frame_id) : std::nullopt,
          field_input_seq, field_orig_input_seq,
          bundle.stream_id.empty() ? std::nullopt : std::optional<std::string>(bundle.stream_id),
          std::optional<std::string>(buffer_name));
      if (!gst_internal::write_attributes(buf, field.attributes)) {
        gst_buffer_unref(buf);
        gst_buffer_unref(sample_buf);
        g_value_unset(&list);
        if (err) {
          *err = "Sample field attributes attach failed";
        }
        return {};
      }

      Sample field_with_caps = field;
      field_with_caps.caps_string = spec.caps_string;
      if (!add_field_to_list(&list, field_with_caps, buf, buffer_name)) {
        gst_buffer_unref(buf);
        gst_buffer_unref(sample_buf);
        if (err)
          *err = "Sample meta field insert failed";
        return {};
      }
      gst_buffer_unref(buf);
    }
    gst_structure_set_value(s, "fields", &list);
    g_value_unset(&list);
  }

  GstSample* sample = gst_sample_new(sample_buf, sample_caps, nullptr, nullptr);
  gst_buffer_unref(sample_buf);
  if (sample_caps) {
    gst_caps_unref(sample_caps);
  }
  if (!sample) {
    if (err)
      *err = "Sample wrap failed";
    return {};
  }
  if (allow_zero_copy) {
    std::vector<std::shared_ptr<void>> loans;
    collect_zero_copy_loans_from_sample(bundle, &loans);
    for (const auto& loan : loans) {
      attach_zero_copy_loan_to_gst_buffer_local(gst_sample_get_buffer(sample), loan);
      attach_zero_copy_loan_to_gst_sample_local(sample, loan);
    }
  }
  auto holder = std::shared_ptr<void>(
      gst_sample_ref(sample), [](void* p) { gst_sample_unref(static_cast<GstSample*>(p)); });
  gst_sample_unref(sample);
  return holder;
}

std::shared_ptr<void> tensor_to_gst_envelope_holder(const Tensor& tensor, std::string* err) {
  Sample sample = sample_from_tensors(TensorList{tensor});
  sample.owned = true;
  sample.payload_type =
      tensor.semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
  sample.media_type =
      tensor.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  sample.payload_tag =
      tensor.semantic.image.has_value() ? Sample::image_format_string(tensor.semantic.image->format)
      : tensor.semantic.byte_stream.has_value() ? format_tag_to_string(FormatTag::ByteStream)
                                                : std::string();
  sample.format = sample.payload_tag;
  sample.segment_name = tensor_runtime_segment_name(tensor);
  sample.stream_label = tensor.route.name;
  sample.logical_output_index = tensor.route.logical_index;
  sample.output_index = tensor.route.logical_index;
  sample.memory_index = tensor_runtime_memory_index(tensor);
  sample.route_slot = tensor.route.route_slot;
  return sample_to_gst_envelope_holder(sample, err);
}

std::shared_ptr<void> tensor_list_to_gst_envelope_holder(const TensorList& tensors,
                                                         const Sample& envelope_meta,
                                                         std::string* err, bool allow_zero_copy) {
  if (tensors.empty()) {
    if (err) {
      *err = "TensorList envelope payload is empty";
    }
    return {};
  }
  Sample sample = envelope_meta;
  sample.kind = SampleKind::TensorSet;
  sample.owned = envelope_meta.owned;
  sample.tensor.reset();
  sample.fields.clear();
  sample.tensors = tensors;
  if (sample.media_type.empty()) {
    const bool all_image_tensors =
        std::all_of(tensors.begin(), tensors.end(),
                    [](const Tensor& tensor) { return tensor.semantic.image.has_value(); });
    sample.payload_type = all_image_tensors ? PayloadType::Image : PayloadType::Tensor;
    sample.media_type = all_image_tensors ? "video/x-raw" : "application/vnd.simaai.tensor";
  } else if (sample.payload_type == PayloadType::Auto) {
    sample.payload_type = payload_type_from_media_type(sample.media_type);
  }
  if (sample.segment_name.empty()) {
    sample.segment_name = tensor_runtime_segment_name(tensors.front());
  }
  if (sample.stream_label.empty() && !tensors.front().route.name.empty()) {
    sample.stream_label = tensors.front().route.name;
  }
  return make_sample_holder_from_bundle(sample, err, allow_zero_copy);
}

std::shared_ptr<void> sample_to_gst_envelope_holder(const Sample& sample, std::string* err,
                                                    bool allow_zero_copy) {
  const Sample canonical = canonicalize_tensor_transport_sample(sample);
  if (sample_has_tensor_list(canonical)) {
    return tensor_list_to_gst_envelope_holder(canonical.tensors, canonical, err, allow_zero_copy);
  }
  if (canonical.kind == SampleKind::Bundle) {
    return make_sample_holder_from_bundle(canonical, err, allow_zero_copy);
  }
  if (err) {
    *err = "Sample tensor envelope conversion requires TensorSet/Bundle";
  }
  return {};
}

} // namespace simaai::neat::pipeline_internal

namespace simaai::neat {

namespace {

Tensor tensor_with_route_meta(const Sample& sample) {
  const Tensor& base = *sample.tensor;
  Tensor out = base;
  if (out.route.logical_index < 0) {
    if (sample.logical_output_index >= 0) {
      out.route.logical_index = sample.logical_output_index;
    } else if (sample.output_index >= 0) {
      out.route.logical_index = sample.output_index;
    }
  }
  if (out.route.memory_index < 0 && sample.memory_index >= 0) {
    out.route.memory_index = sample.memory_index;
  }
  if (out.route.segment_name.empty() && !sample.segment_name.empty()) {
    out.route.segment_name = sample.segment_name;
  }
  return out;
}

void collect_tensors_from_sample_recursive_public(const Sample& sample, TensorList& out) {
  if (sample_has_tensor_list(sample)) {
    out.insert(out.end(), sample.tensors.begin(), sample.tensors.end());
    return;
  }
  if (sample.kind == SampleKind::Tensor && sample.tensor.has_value()) {
    out.emplace_back(tensor_with_route_meta(sample));
    return;
  }
  if (sample.kind != SampleKind::Bundle) {
    return;
  }
  for (const auto& field : sample.fields) {
    collect_tensors_from_sample_recursive_public(field, out);
  }
}

Sample tensor_sample_from_tensor(const Tensor& tensor, std::size_t index) {
  Sample field;
  field.kind = SampleKind::TensorSet;
  field.owned = true;
  field.tensors = TensorList{tensor};
  field.payload_type = tensor.semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
  field.media_type =
      tensor.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  if (tensor.semantic.image.has_value()) {
    field.format = Sample::image_format_string(tensor.semantic.image->format);
    field.payload_tag = field.format;
  } else if (tensor.semantic.byte_stream.has_value()) {
    field.format = format_tag_to_string(FormatTag::ByteStream);
    field.payload_tag = field.format;
  }
  field.output_index = tensor.route.logical_index;
  field.logical_output_index = tensor.route.logical_index;
  field.memory_index = pipeline_internal::tensor_runtime_memory_index(tensor);
  field.route_slot = tensor.route.route_slot;
  field.segment_name = pipeline_internal::tensor_runtime_segment_name(tensor);
  field.stream_label = tensor.route.name;
  return field;
}

} // namespace

TensorList& sample_tensor_list(Sample& sample, const char* where) {
  if (sample.kind == SampleKind::TensorSet) {
    if (sample.tensors.empty()) {
      throw std::runtime_error(std::string(where ? where : "sample_tensor_list") +
                               ": TensorSet has no tensors");
    }
    return sample.tensors;
  }
  if (sample.kind == SampleKind::Tensor && sample.tensor.has_value()) {
    sample = pipeline_internal::canonicalize_tensor_transport_sample(sample);
    if (!sample.tensors.empty()) {
      return sample.tensors;
    }
  }
  throw std::runtime_error(std::string(where ? where : "sample_tensor_list") +
                           ": sample does not contain tensor list payload");
}

const TensorList& sample_tensor_list(const Sample& sample, const char* where) {
  return sample_tensor_list(const_cast<Sample&>(sample), where);
}

Tensor& require_single_tensor(Sample& sample, const char* where) {
  TensorList& tensors = sample_tensor_list(sample, where);
  if (tensors.size() != 1U) {
    throw std::runtime_error(std::string(where ? where : "require_single_tensor") +
                             ": expected exactly one tensor, got " +
                             std::to_string(tensors.size()));
  }
  return tensors.front();
}

const Tensor& require_single_tensor(const Sample& sample, const char* where) {
  const TensorList& tensors = sample_tensor_list(sample, where);
  if (tensors.size() != 1U) {
    throw std::runtime_error(std::string(where ? where : "require_single_tensor") +
                             ": expected exactly one tensor, got " +
                             std::to_string(tensors.size()));
  }
  return tensors.front();
}

Sample pipeline_internal::canonicalize_tensor_transport_sample(const Sample& sample) {
  if (sample.kind == SampleKind::Bundle) {
    Sample out = sample;
    out.fields.clear();
    out.fields.reserve(sample.fields.size());
    for (const auto& field : sample.fields) {
      out.fields.push_back(canonicalize_tensor_transport_sample(field));
    }
    return out;
  }

  if (sample.kind != SampleKind::Tensor || !sample.tensor.has_value()) {
    return sample;
  }

  Tensor tensor = tensor_with_route_meta(sample);
  Sample out = sample;
  out.kind = SampleKind::TensorSet;
  out.tensor.reset();
  out.fields.clear();
  out.tensors = TensorList{tensor};
  if (out.media_type.empty()) {
    out.payload_type = tensor.semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
    out.media_type =
        tensor.semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  } else if (out.payload_type == PayloadType::Auto) {
    out.payload_type = payload_type_from_media_type(out.media_type);
  }
  if (out.payload_tag.empty() && tensor.semantic.image.has_value()) {
    out.payload_tag = Sample::image_format_string(tensor.semantic.image->format);
  }
  if (out.format.empty()) {
    out.format = out.payload_tag;
  }
  if (out.segment_name.empty()) {
    out.segment_name = tensor.route.segment_name;
  }
  if (out.stream_label.empty()) {
    out.stream_label = !sample.port_name.empty() ? sample.port_name : tensor.route.name;
  }
  if (out.logical_output_index < 0) {
    out.logical_output_index = tensor.route.logical_index;
  }
  if (out.output_index < 0) {
    out.output_index = tensor.route.logical_index;
  }
  if (out.memory_index < 0) {
    out.memory_index = tensor.route.memory_index;
  }
  if (out.route_slot < 0) {
    out.route_slot = tensor.route.route_slot;
  }
  return out;
}

TensorList tensors_from_sample(const Sample& sample, bool require_nonempty) {
  TensorList out;
  collect_tensors_from_sample_recursive_public(sample, out);
  if (require_nonempty && out.empty()) {
    throw std::runtime_error("tensors_from_sample: sample contains no tensor outputs");
  }
  return out;
}

Sample sample_from_tensors(const TensorList& tensors) {
  if (tensors.empty()) {
    throw std::runtime_error("sample_from_tensors: empty tensor list");
  }
  Sample out;
  out.kind = SampleKind::TensorSet;
  out.owned = true;
  out.tensors = tensors;
  // Preserve the legacy packed-materialization convention for callers that
  // provide no route identity. The strict DMA-BUF path does not consume this
  // provisional physical index: when it adopts the source memories it assigns
  // each descriptor the actual dense carrier index. Explicit caller identity
  // is never rewritten here.
  if (out.tensors.size() > 1U) {
    bool any_route_unstamped = false;
    for (const auto& t : out.tensors) {
      if (t.route.memory_index < 0 && t.route.physical_index < 0) {
        any_route_unstamped = true;
        break;
      }
    }
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      Tensor& t = out.tensors[i];
      if (t.route.memory_index < 0 && t.route.physical_index < 0) {
        t.route.memory_index = static_cast<int>(i);
        t.route.physical_index = 0;
      }
      if (t.route.logical_index < 0) {
        t.route.logical_index = static_cast<int>(i);
      }
    }
    // Synthesize a parent segment name when the user did not supply one and
    // we just stamped positional identity. The packed-buffer path requires
    // a non-empty segment_name (tensor-level OR bundle-level) to recognize
    // the shared parent. Empty name disables the packed path.
    if (any_route_unstamped && out.segment_name.empty()) {
      bool tensor_segment_name_present = false;
      for (const auto& t : out.tensors) {
        if (!t.route.segment_name.empty()) {
          tensor_segment_name_present = true;
          break;
        }
      }
      if (!tensor_segment_name_present) {
        out.segment_name = "bundled_input_tensor";
      }
    }
  }
  const bool all_image_tensors =
      std::all_of(out.tensors.begin(), out.tensors.end(),
                  [](const Tensor& tensor) { return tensor.semantic.image.has_value(); });
  out.payload_type = all_image_tensors ? PayloadType::Image : PayloadType::Tensor;
  out.media_type = all_image_tensors ? "video/x-raw" : "application/vnd.simaai.tensor";
  if (out.tensors.size() == 1U && out.tensors.front().semantic.byte_stream.has_value()) {
    out.format = format_tag_to_string(FormatTag::ByteStream);
    out.payload_tag = out.format;
  }
  return out;
}

Sample pipeline_internal::collapse_single_tensor_sample(Sample sample) {
  if (sample.kind != SampleKind::TensorSet || sample.tensors.size() != 1U ||
      !sample.fields.empty()) {
    return sample;
  }

  Tensor tensor = std::move(sample.tensors.front());
  sample.tensors.clear();
  sample.kind = SampleKind::Tensor;
  sample.tensor = std::move(tensor);

  if (sample.media_type.empty()) {
    sample.payload_type =
        sample.tensor->semantic.image.has_value() ? PayloadType::Image : PayloadType::Tensor;
    sample.media_type =
        sample.tensor->semantic.image.has_value() ? "video/x-raw" : "application/vnd.simaai.tensor";
  } else if (sample.payload_type == PayloadType::Auto) {
    sample.payload_type = payload_type_from_media_type(sample.media_type);
  }
  if (sample.payload_tag.empty() && sample.tensor->semantic.image.has_value()) {
    sample.payload_tag = Sample::image_format_string(sample.tensor->semantic.image->format);
  } else if (sample.payload_tag.empty() && sample.tensor->semantic.byte_stream.has_value()) {
    sample.payload_tag = format_tag_to_string(FormatTag::ByteStream);
  }
  if (sample.format.empty()) {
    sample.format = sample.payload_tag;
  }
  if (sample.segment_name.empty()) {
    sample.segment_name = sample.tensor->route.segment_name;
  }
  if (sample.stream_label.empty()) {
    sample.stream_label = sample.tensor->route.name;
  }
  if (sample.output_index < 0) {
    sample.output_index = sample.tensor->route.logical_index;
  }
  if (sample.logical_output_index < 0) {
    sample.logical_output_index = sample.tensor->route.logical_index;
  }
  if (sample.memory_index < 0) {
    sample.memory_index = sample.tensor->route.memory_index;
  }
  if (sample.route_slot < 0) {
    sample.route_slot = sample.tensor->route.route_slot;
  }
  return sample;
}

Sample pipeline_internal::sample_from_tensors_for_input(const TensorList& tensors,
                                                        const InputOptions& opt) {
  Sample out = sample_from_tensors(tensors);
  if (tensors.size() == 1U && resolve_input_media_type(opt) == "video/x-raw" &&
      !opt.format.empty()) {
    const auto& semantic = tensors.front().semantic;
    if (semantic.byte_stream.has_value() || semantic.tess.has_value() ||
        semantic.encoded.has_value()) {
      throw std::invalid_argument("Image Input cannot reinterpret explicit tensor transport");
    }
    // Context belongs to the Sample, not to the caller's Tensor. The existing
    // image spec validator checks format/shape agreement without mapping bytes.
    out.payload_type = PayloadType::Image;
    out.media_type = "video/x-raw";
    out.format = opt.format.str();
    out.payload_tag = out.format;
    return out;
  }
  if (out.media_type == "application/vnd.simaai.tensor" &&
      lower_copy(resolve_input_media_type(opt)) == "application/vnd.simaai.tensor") {
    const std::string format = normalize_caps_format_for_media(out.media_type, opt.format.str());
    if (!format.empty()) {
      out.format = format;
    }
  }
  return out;
}

} // namespace simaai::neat
