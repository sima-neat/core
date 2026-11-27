// What a process on the Dataflow backend says about an ingress Sample's carriers without GStreamer
// (tensor_buffer_view_from_ingress_sample: a standalone kernel's contract, compiled from the Sample
// a Graph is seeded with) is what GStreamer's tensor-set envelope says
// (sample_to_gst_envelope_holder and then tensor_buffer_descriptor_from_sample, the carriers its
// GstMemory sizes): for each Sample below, every descriptor field a contract reads (indices, name,
// offset, size, dtype, layout, shape, strides, quantization) and every carrier's size. A Sample it
// does not describe is refused with a reason, never guessed; a view the envelope refuses (outside
// its storage, of no elements, a strided one it cannot copy) is refused by both. The reference is
// GStreamer's, so this process starts GStreamer itself; it runs on no backend.

#include "gst/GstInit.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorMath.h"
#include "test_main.h"
#include "test_utils.h"

#include <gst/gst.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
namespace pi = simaai::neat::pipeline_internal;

std::size_t element_bytes(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
  case TensorDType::Int8:
    return 1U;
  case TensorDType::UInt16:
  case TensorDType::Int16:
  case TensorDType::BFloat16:
    return 2U;
  case TensorDType::Int32:
  case TensorDType::Float32:
    return 4U;
  case TensorDType::Float64:
    return 8U;
  }
  return 1U;
}

// A tensor of `shape` and `dtype` at `offset` bytes into a CPU allocation of `storage_bytes`
// (0: just its own bytes), with `strides` (empty: contiguous), its bytes a pattern.
Tensor cpu_tensor(std::vector<std::int64_t> shape, TensorDType dtype, TensorLayout layout,
                  const std::string& name, int index, std::size_t storage_bytes = 0,
                  std::int64_t offset = 0, std::vector<std::int64_t> strides = {}) {
  Tensor t;
  t.dtype = dtype;
  t.layout = layout;
  t.shape = std::move(shape);
  t.strides_bytes =
      strides.empty() ? pi::contiguous_strides_bytes(t.shape, element_bytes(dtype)) : strides;
  std::size_t tight = element_bytes(dtype);
  for (const std::int64_t d : t.shape) {
    tight *= static_cast<std::size_t>(d);
  }
  t.storage = make_cpu_owned_storage(storage_bytes ? storage_bytes : tight);
  {
    Mapping map = t.storage->map(MapMode::Write);
    auto* bytes = static_cast<std::uint8_t*>(map.data);
    for (std::size_t i = 0; i < t.storage->size_bytes; ++i) {
      bytes[i] = static_cast<std::uint8_t>(i * 7U + static_cast<std::size_t>(index));
    }
  }
  t.byte_offset = offset;
  t.route.logical_index = index;
  t.route.route_slot = index;
  t.route.name = name;
  t.route.backend_name = name;
  t.route.segment_name = name;
  return t;
}

// A view of `source`'s allocation: same storage, its own offset, shape and strides.
Tensor view_of(const Tensor& source, std::vector<std::int64_t> shape, std::int64_t offset,
               const std::string& name, int index) {
  Tensor t = source;
  t.shape = std::move(shape);
  t.strides_bytes = pi::contiguous_strides_bytes(t.shape, element_bytes(t.dtype));
  t.byte_offset = offset;
  t.route.logical_index = index;
  t.route.route_slot = index;
  t.route.name = name;
  t.route.backend_name = name;
  t.route.segment_name = name;
  return t;
}

std::string text(const std::vector<std::int64_t>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) {
    out += (i ? "," : "") + std::to_string(v[i]);
  }
  return out + "]";
}

std::string describe(const pi::TensorBufferTensorDescriptor& d) {
  std::string out = "logical " + std::to_string(d.logical_index) + " physical " +
                    std::to_string(d.physical_index) + " backend " +
                    std::to_string(d.backend_output_index) + " slot " +
                    std::to_string(d.route_slot) + " memory " + std::to_string(d.memory_index) +
                    " name '" + d.logical_name + "' backend name '" + d.backend_name + "' offset " +
                    std::to_string(d.byte_offset) + " size " + std::to_string(d.size_bytes) +
                    " dtype " + std::to_string(d.dtype) + " layout " + std::to_string(d.layout) +
                    " shape " + text(d.shape) + " strides " + text(d.stride_bytes);
  if (d.quant) {
    out += " quant axis " + std::to_string(d.quant->axis) + " scales";
    for (const double s : d.quant->scales) {
      out += " " + std::to_string(s);
    }
    out += " zero points " + text(d.quant->zero_points);
  }
  return out;
}

void same_carriers(const std::string& what, const Sample& sample) {
  std::string error;
  const std::shared_ptr<void> holder = pi::sample_to_gst_envelope_holder(sample, &error);
  require(static_cast<bool>(holder), what + ": GStreamer's envelope: " + error);
  pi::TensorBufferView gst;
  require(
      pi::tensor_buffer_descriptor_from_sample(static_cast<GstSample*>(holder.get()), &gst, &error),
      what + ": GStreamer's descriptor: " + error);
  std::vector<std::uint64_t> gst_carriers;
  for (guint m = 0; m < gst_buffer_n_memory(gst.buffer); ++m) {
    gst_carriers.push_back(
        gst_memory_get_sizes(gst_buffer_peek_memory(gst.buffer, m), nullptr, nullptr));
  }
  pi::TensorBufferView free;
  require(pi::tensor_buffer_view_from_ingress_sample(sample, &free, &error),
          what + ": without GStreamer: " + error);
  require(!free.holder && !free.sample && !free.buffer && !free.caps,
          what + ": no GStreamer object");
  require(gst.tensors.size() == free.tensors.size(),
          what + ": " + std::to_string(gst.tensors.size()) + " descriptors / " +
              std::to_string(free.tensors.size()));
  for (std::size_t i = 0; i < gst.tensors.size(); ++i) {
    const std::string g = describe(gst.tensors[i]);
    const std::string f = describe(free.tensors[i]);
    require(g == f,
            what + ": tensor " + std::to_string(i) + "\n  GStreamer: " + g + "\n  without:   " + f);
  }
  std::vector<std::uint64_t> free_carriers;
  for (const auto& segment : free.segments) {
    free_carriers.push_back(segment.size_bytes);
  }
  std::vector<std::uint64_t> gst_segments;
  for (const auto& segment : gst.segments) {
    gst_segments.push_back(segment.size_bytes);
  }
  const auto list = [](const std::vector<std::uint64_t>& v) {
    std::string out;
    for (const auto x : v) {
      out += " " + std::to_string(x);
    }
    return out;
  };
  require(gst_carriers == free_carriers && gst_segments == free_carriers,
          what + ": carriers: GStreamer memories" + list(gst_carriers) + ", segments" +
              list(gst_segments) + " / without" + list(free_carriers));
  std::cout << "[same] " << what << ": " << free.tensors.size() << " tensors, "
            << free_carriers.size() << " carriers\n";
}

// A Sample GStreamer's envelope refuses (no holder, or no descriptor of it) is refused without it
// too, with a reason.
void both_refuse(const std::string& what, const Sample& sample) {
  std::string error;
  const std::shared_ptr<void> holder = pi::sample_to_gst_envelope_holder(sample, &error);
  pi::TensorBufferView gst;
  const bool described = holder && pi::tensor_buffer_descriptor_from_sample(
                                       static_cast<GstSample*>(holder.get()), &gst, &error);
  require(!described, what + ": GStreamer's envelope describes it");
  pi::TensorBufferView free;
  std::string reason;
  require(!pi::tensor_buffer_view_from_ingress_sample(sample, &free, &reason),
          what + ": described without GStreamer");
  require(!reason.empty(), what + ": refused without a reason");
  std::cout << "[both refuse] " << what << ": GStreamer '" << error << "', without it '" << reason
            << "'\n";
}

void refused(const std::string& what, const Sample& sample, const std::string& reason) {
  pi::TensorBufferView free;
  std::string error;
  require(!pi::tensor_buffer_view_from_ingress_sample(sample, &free, &error), what + ": described");
  require_contains(error, reason, what);
  std::cout << "[refused] " << what << ": " << error << "\n";
}

} // namespace

RUN_TEST(
    "unit_ingress_carrier_view_test", ([] {
      simaai::neat::gst_init_once();
      const auto heads = [](TensorLayout layout) {
        const auto shape = [layout](std::int64_t c, std::int64_t hw) {
          return layout == TensorLayout::CHW ? std::vector<std::int64_t>{c, hw, hw}
                                             : std::vector<std::int64_t>{hw, hw, c};
        };
        TensorList out;
        const std::int64_t sizes[] = {80, 40, 20};
        std::int64_t offset = 0;
        for (int i = 0; i < 6; ++i) {
          const std::int64_t c = i < 3 ? 64 : 80;
          Tensor t = cpu_tensor(shape(c, sizes[i % 3]), TensorDType::Float32, layout,
                                (i < 3 ? "reg_head_" : "cls_head_") + std::to_string(i % 3), i);
          t.route.physical_index = 0;
          t.route.memory_index = 0;
          t.route.physical_byte_offset = offset;
          offset += static_cast<std::int64_t>(t.dense_bytes_tight());
          out.push_back(t);
        }
        return out;
      };
      same_carriers("six YOLOv8 heads, CHW", sample_from_tensors(heads(TensorLayout::CHW)));
      same_carriers("six YOLOv8 heads, HWC", sample_from_tensors(heads(TensorLayout::HWC)));
      same_carriers("one tensor",
                    sample_from_tensors(TensorList{cpu_tensor({1, 10, 8, 8}, TensorDType::Float32,
                                                              TensorLayout::CHW, "scores", 0)}));
      same_carriers("one tensor inside a larger allocation",
                    sample_from_tensors(TensorList{cpu_tensor(
                        {4, 6}, TensorDType::Float32, TensorLayout::HW, "middle", 0, 4096, 256)}));
      same_carriers(
          "one strided view",
          sample_from_tensors(TensorList{cpu_tensor({4, 3}, TensorDType::Float32, TensorLayout::HW,
                                                    "columns", 0, 96, 0, {24, 4})}));
      const Tensor whole = cpu_tensor({64}, TensorDType::UInt8, TensorLayout::Unknown, "whole", 0);
      same_carriers("two views of one allocation",
                    sample_from_tensors(TensorList{view_of(whole, {16}, 0, "first", 0),
                                                   view_of(whole, {32}, 32, "second", 1)}));
      same_carriers(
          "a strided tensor among contiguous ones",
          sample_from_tensors(TensorList{
              cpu_tensor({8, 8}, TensorDType::Int8, TensorLayout::HW, "a", 0),
              cpu_tensor({4, 3}, TensorDType::Float32, TensorLayout::HW, "b", 1, 96, 0, {24, 4}),
              cpu_tensor({2, 5}, TensorDType::BFloat16, TensorLayout::HW, "c", 2)}));
      Tensor quantized = cpu_tensor({1, 16, 4, 4}, TensorDType::Int8, TensorLayout::CHW, "q", 0);
      QuantSpec q;
      q.scale = 0.125;
      q.zero_point = -3;
      quantized.semantic.quant = q;
      same_carriers("quantized heads", sample_from_tensors(TensorList{
                                           quantized, cpu_tensor({1, 4, 4, 4}, TensorDType::Int8,
                                                                 TensorLayout::CHW, "r", 1)}));
      // Views outside their storage, and views the envelope cannot copy: GStreamer the judge.
      same_carriers("one tensor at an offset inside its storage",
                    sample_from_tensors(TensorList{cpu_tensor(
                        {6}, TensorDType::Float32, TensorLayout::Unknown, "scores", 0, 64, 16)}));
      both_refuse("one tensor at the end of its storage",
                  sample_from_tensors(TensorList{cpu_tensor(
                      {6}, TensorDType::Float32, TensorLayout::Unknown, "scores", 0, 64, 64)}));
      both_refuse("one tensor past the end of its storage",
                  sample_from_tensors(TensorList{cpu_tensor(
                      {6}, TensorDType::Float32, TensorLayout::Unknown, "scores", 0, 64, 48)}));
      both_refuse(
          "a strided view past the end of its storage",
          sample_from_tensors(TensorList{cpu_tensor({4, 3}, TensorDType::Float32, TensorLayout::HW,
                                                    "columns", 0, 80, 0, {24, 4})}));
      both_refuse(
          "a view with a negative stride",
          sample_from_tensors(TensorList{cpu_tensor(
              {4}, TensorDType::Float32, TensorLayout::Unknown, "reversed", 0, 16, 12, {-4})}));
      both_refuse("a tensor of no elements",
                  sample_from_tensors(TensorList{cpu_tensor(
                      {0}, TensorDType::Float32, TensorLayout::Unknown, "none", 0, 16)}));
      both_refuse(
          "several tensors, one past the end of its storage",
          sample_from_tensors(TensorList{
              cpu_tensor({4}, TensorDType::Float32, TensorLayout::Unknown, "a", 0),
              cpu_tensor({6}, TensorDType::Float32, TensorLayout::Unknown, "b", 1, 64, 48)}));
      both_refuse(
          "several tensors, one with a negative stride",
          sample_from_tensors(TensorList{
              cpu_tensor({4}, TensorDType::Float32, TensorLayout::Unknown, "a", 0),
              cpu_tensor({4}, TensorDType::Float32, TensorLayout::Unknown, "b", 1, 16, 12, {-4})}));
      Tensor image = cpu_tensor({8, 8, 3}, TensorDType::UInt8, TensorLayout::HWC, "frame", 0);
      image.semantic.image = ImageSpec{ImageSpec::PixelFormat::RGB, ""};
      refused("an image", sample_from_tensors(TensorList{image}), "image");
      Sample bundle;
      bundle.kind = SampleKind::Bundle;
      bundle.fields.push_back(sample_from_tensors(
          TensorList{cpu_tensor({4}, TensorDType::UInt8, TensorLayout::Unknown, "f", 0)}));
      bundle.fields.push_back(sample_from_tensors(
          TensorList{cpu_tensor({4}, TensorDType::UInt8, TensorLayout::Unknown, "g", 1)}));
      refused("a bundle", bundle, "bundle");
    }));
