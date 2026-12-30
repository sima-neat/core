#pragma once

#include "pipeline/GraphOptions.h"
#include "pipeline/Tensor.h"

#include <gst/gst.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sima_test {

enum class Packing { Separate, Shared, TwoGroups };
struct Fixture {
  simaai::neat::Sample sample;
  std::vector<std::size_t> memory, offset, bytes, capacity;
};

// Real public views over ordinary CPU GstMemory. A shared GstSample holder is
// model-like transport, not a model dependency or a fabricated DMA allocation.
inline Fixture fixture(Packing packing, std::size_t prefix) {
  using namespace simaai::neat;
  Fixture result;
  result.capacity.resize(packing == Packing::Separate ? 6
                         : packing == Packing::Shared ? 1
                                                      : 2,
                         prefix);
  std::vector<std::array<std::int64_t, 3>> shapes;
  for (int side : {8, 4, 2}) {
    for (int channels : {64, 80}) {
      const auto i = shapes.size();
      const auto memory = packing == Packing::Separate ? i : packing == Packing::Shared ? 0 : i / 3;
      const std::size_t bytes = side * side * channels * sizeof(float);
      shapes.push_back({side, side, channels});
      result.memory.push_back(memory);
      result.offset.push_back(result.capacity[memory]);
      result.bytes.push_back(bytes);
      result.capacity[memory] += bytes;
    }
  }
  auto buffer = std::shared_ptr<GstBuffer>(gst_buffer_new(), gst_buffer_unref);
  if (!(bool(buffer)))
    throw std::runtime_error("CPU fixture buffer allocation failed");
  for (const auto bytes : result.capacity) {
    auto* memory = gst_allocator_alloc(nullptr, bytes, nullptr);
    if (!(memory != nullptr))
      throw std::runtime_error("CPU fixture memory allocation failed");
    gst_buffer_append_memory(buffer.get(), memory);
    GstMapInfo mapped{};
    if (!(gst_memory_map(memory, &mapped, GST_MAP_WRITE)))
      throw std::runtime_error("CPU fixture initialization failed");
    std::memset(mapped.data, 0, mapped.size);
    gst_memory_unmap(memory, &mapped);
  }
  auto caps = std::shared_ptr<GstCaps>(gst_caps_new_empty_simple("application/vnd.simaai.tensor"),
                                       gst_caps_unref);
  auto holder = std::shared_ptr<void>(
      gst_sample_new(buffer.get(), caps.get(), nullptr, nullptr),
      [](void* sample) { gst_sample_unref(static_cast<GstSample*>(sample)); });
  if (!(bool(holder)))
    throw std::runtime_error("CPU fixture sample allocation failed");
  std::vector<std::shared_ptr<TensorBuffer>> storage;
  for (const auto bytes : result.capacity) {
    auto selected = std::make_shared<TensorBuffer>();
    selected->kind = StorageKind::GstSample;
    selected->holder = holder;
    selected->size_bytes = bytes;
    const auto memory_index = storage.size();
    selected->map_fn = [holder, memory_index](MapMode mode) {
      auto* source = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
      auto* memory = gst_buffer_peek_memory(source, memory_index);
      auto info = std::make_shared<GstMapInfo>();
      if (!(gst_memory_map(memory, info.get(),
                           mode == MapMode::Read ? GST_MAP_READ : GST_MAP_WRITE)))
        throw std::runtime_error("CPU fixture mapping failed");
      Mapping mapping;
      mapping.data = info->data;
      mapping.size_bytes = info->size;
      mapping.keepalive = holder;
      mapping.unmap = [holder, memory, info] { gst_memory_unmap(memory, info.get()); };
      return mapping;
    };
    storage.push_back(std::move(selected));
  }
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    Tensor tensor;
    tensor.storage = storage[result.memory[i]];
    tensor.dtype = TensorDType::Float32;
    tensor.layout = TensorLayout::HWC;
    tensor.shape.assign(shapes[i].begin(), shapes[i].end());
    tensor.strides_bytes = {shapes[i][1] * shapes[i][2] * 4, shapes[i][2] * 4, 4};
    tensor.byte_offset = result.offset[i];
    tensor.route.stage_key = "producer";
    tensor.route.logical_index = tensor.route.backend_output_index = tensor.route.route_slot =
        static_cast<int>(i);
    tensor.route.physical_index = static_cast<int>(i);
    tensor.route.memory_index = static_cast<int>(result.memory[i]);
    tensor.route.physical_byte_offset = result.offset[i];
    tensor.route.name = tensor.route.backend_name = "head" + std::to_string(i);
    tensor.route.segment_name = "memory" + std::to_string(result.memory[i]);
    result.sample.tensors.push_back(std::move(tensor));
  }
  result.sample.kind = SampleKind::TensorSet;
  result.sample.payload_type = PayloadType::Tensor;
  result.sample.media_type = "application/vnd.simaai.tensor";
  return result;
}

} // namespace sima_test
