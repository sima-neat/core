#include "HostPcieOutputLayout.h"
#include "HostPcieTensorSetMeta.h"

#include <neat_pcie_return_layout.h>

#include <array>
#include <bit>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace simaai::neat::pcie::internal;

namespace {
void check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

GstCaps* caps(std::uint64_t raw, std::initializer_list<std::uint64_t> pairs,
              const char* format = nullptr) {
  auto* c = gst_caps_new_empty_simple("application/vnd.simaai.tensor");
  auto* s = gst_caps_get_structure(c, 0);
  gst_structure_set(s, "pcie-return-layout-version", G_TYPE_UINT, NEAT_PCIE_RETURN_CAPS_VERSION,
                    "pcie-return-raw-bytes", G_TYPE_UINT64, static_cast<guint64>(raw),
                    "representation", G_TYPE_STRING, "tensor-set", "storage", G_TYPE_STRING,
                    "tensorbuffer", nullptr);
  if (format)
    gst_structure_set(s, "format", G_TYPE_STRING, format, nullptr);
  GValue array = G_VALUE_INIT;
  GValue value = G_VALUE_INIT;
  g_value_init(&array, GST_TYPE_ARRAY);
  g_value_init(&value, G_TYPE_UINT64);
  for (auto n : pairs) {
    g_value_set_uint64(&value, n);
    gst_value_array_append_value(&array, &value);
  }
  gst_structure_set_value(s, "pcie-return-regions", &array);
  g_value_unset(&value);
  g_value_unset(&array);
  return c;
}

void rejects(const PcieModelFacts& facts, GstCaps* c) {
  bool rejected = false;
  try {
    (void)resolve_output_layout(facts, c);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  gst_caps_unref(c);
  check(rejected, "invalid layout accepted");
}
} // namespace

int main() {
  gst_init(nullptr, nullptr);
  try {
    PcieModelFacts facts;
    facts.packed_output_bytes = 8;
    PcieTensorFact first;
    first.name = "first";
    first.dtype = "UINT8";
    first.shape = {4};
    first.size_bytes = 4;
    auto second = first;
    second.name = "second";
    second.payload_offset = 4;
    facts.outputs = {first, second};
    auto* c = caps(16, {12, 4, 0, 4}, "EVXX_UINT8");
    auto layout = resolve_output_layout(facts, c);
    check(layout.raw_bytes == 16, "raw extent lost");
    check(layout.facts.outputs[0].payload_offset == 12 &&
              layout.facts.outputs[1].payload_offset == 0,
          "logical output order lost");
    auto owner = std::make_shared<MappedSample>();
    auto* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
    const char bytes[] = "BBBB--------AAAA";
    gst_buffer_fill(buffer, 0, bytes, 16);
    owner->sample = gst_sample_new(buffer, c, nullptr, nullptr);
    owner->buffer = buffer;
    check(gst_buffer_map(buffer, &owner->map, GST_MAP_READ), "map failed");
    owner->mapped = true;
    gst_buffer_unref(buffer);
    gst_caps_unref(c);
    auto tensors = tensors_from_output_payload(owner, layout);
    check(tensors[0].data == owner->map.data + 12 && tensors[1].data == owner->map.data,
          "outputs must be views without a repacking copy");
    check(tensors[0].route.name == "first" && tensors[1].route.name == "second",
          "same-sized outputs confused");
    std::weak_ptr<MappedSample> weak = owner;
    owner.reset();
    check(!weak.expired() && std::memcmp(tensors[0].data, "AAAA", 4) == 0 &&
              std::memcmp(tensors[1].data, "BBBB", 4) == 0,
          "view owner lost");
    tensors.clear();
    check(weak.expired(), "output owner leaked");

    rejects(facts, caps(16, {0, 4, 2, 4}));
    rejects(facts, caps(16, {15, 4, 0, 4}));
    rejects(facts, caps(16, {12, 3, 0, 4}));
    rejects(facts, caps(16, {8, 5, 0, 4}));
    rejects(facts, caps(16, {12, 4}));
    rejects(facts, caps(16, {12, 4, 0}));
    rejects(facts, caps(16, {std::numeric_limits<std::uint64_t>::max(), 4, 0, 4}));
    auto* bad_version = caps(16, {12, 4, 0, 4});
    gst_structure_set(gst_caps_get_structure(bad_version, 0), "pcie-return-layout-version",
                      G_TYPE_UINT, NEAT_PCIE_RETURN_CAPS_VERSION - 1u, nullptr);
    rejects(facts, bad_version);
    auto* untagged = caps(0, {});
    check(!resolve_output_layout(facts, untagged).byte_stream_format,
          "untagged raw output classified as BoxDecode");
    check(g_strcmp0(resolve_output_layout(facts, untagged, true).byte_stream_format, "BBOX") == 0,
          "legacy BoxDecode byte stream lost its default tag");
    gst_caps_unref(untagged);

    // MLA-only reservation includes padding; the logical region is its exact
    // strided access footprint, independent of the allocation's capacity.
    facts.packed_output_bytes = 8;
    first.shape = {2, 2};
    first.transport_strides_bytes = {4, 1};
    first.payload_offset = 1;
    facts.outputs = {first};
    auto* padded = caps(24, {17, 6});
    facts.dense_output_bytes = 4;
    auto padded_layout = resolve_output_layout(facts, padded);
    check(padded_layout.facts.outputs[0].payload_offset == 17, "intra-carrier offset lost");
    auto padded_owner = std::make_shared<MappedSample>();
    auto* padded_buffer = gst_buffer_new_allocate(nullptr, 24, nullptr);
    gst_buffer_fill(padded_buffer, 16, "-AB--CD-", 8);
    padded_owner->sample = gst_sample_new(padded_buffer, padded, nullptr, nullptr);
    padded_owner->buffer = padded_buffer;
    check(gst_buffer_map(padded_buffer, &padded_owner->map, GST_MAP_READ), "padded map failed");
    padded_owner->mapped = true;
    gst_buffer_unref(padded_buffer);
    auto compacted = tensors_from_output_payload(padded_owner, padded_layout);
    std::weak_ptr<MappedSample> padded_weak = padded_owner;
    padded_owner.reset();
    check(padded_weak.expired() && std::memcmp(compacted[0].data, "ABCD", 4) == 0,
          "MLA-only compaction must use the remapped offset and release the raw owner");
    check(compacted[0].strides_bytes == std::vector<std::int64_t>({2, 1}),
          "compacted output is not contiguous");
    // Direct MLA output bindings can retain the carrier's trailing padding.
    facts.outputs[0].carrier_span_bytes = 7;
    auto* padded_carrier = caps(24, {17, 7});
    const auto carrier_layout = resolve_output_layout(facts, padded_carrier);
    check(carrier_layout.facts.outputs[0].payload_offset == 17 &&
              carrier_layout.facts.outputs[0].size_bytes == 4,
          "padded carrier must preserve the logical view");
    gst_caps_unref(padded_carrier);
    rejects(facts, caps(24, {17, 5}));
    rejects(facts, caps(24, {16, 8}));
    first.payload_offset = 3; // Six-byte strided span would cross the carrier.
    facts.outputs = {first};
    rejects(facts, padded);

    // Aliased logical outputs must retain their MPK-relative view positions.
    first.shape = {4};
    first.transport_strides_bytes.clear();
    first.payload_offset = 0;
    second = first;
    second.name = "second";
    second.payload_offset = 2;
    facts.outputs = {first, second};
    facts.dense_output_bytes = 0;
    auto* aliases = caps(32, {16, 4, 18, 4});
    const auto alias_layout = resolve_output_layout(facts, aliases);
    check(alias_layout.facts.outputs[0].payload_offset == 16 &&
              alias_layout.facts.outputs[1].payload_offset == 18,
          "logical aliases lost their relative offset");
    gst_caps_unref(aliases);
    rejects(facts, caps(32, {16, 4, 19, 4}));
    rejects(facts, caps(32, {16, 4, 24, 4}));

    // A BBOX view can follow private scratch and allocation tail padding.
    constexpr std::uint32_t scratch_count = 244;
    const std::array<std::uint32_t, 7> bbox{1, 10, 20, 30, 40, std::bit_cast<std::uint32_t>(0.9f),
                                            7};
    auto* bbox_caps = caps(128, {64, sizeof(bbox)}, "BBOX");
    const auto bbox_layout = resolve_output_layout(facts, bbox_caps);
    check(bbox_layout.raw_bytes == 128 && bbox_layout.facts.outputs.size() == 1 &&
              bbox_layout.facts.outputs[0].payload_offset == 64 &&
              bbox_layout.facts.outputs[0].size_bytes == sizeof(bbox),
          "BBOX logical span was replaced by the reserved allocation");
    auto bbox_owner = std::make_shared<MappedSample>();
    auto* bbox_buffer = gst_buffer_new_allocate(nullptr, 128, nullptr);
    gst_buffer_fill(bbox_buffer, 0, &scratch_count, sizeof(scratch_count));
    gst_buffer_fill(bbox_buffer, 64, bbox.data(), sizeof(bbox));
    bbox_owner->sample = gst_sample_new(bbox_buffer, bbox_caps, nullptr, nullptr);
    bbox_owner->buffer = bbox_buffer;
    check(gst_buffer_map(bbox_buffer, &bbox_owner->map, GST_MAP_READ), "BBOX map failed");
    bbox_owner->mapped = true;
    gst_buffer_unref(bbox_buffer);
    gst_caps_unref(bbox_caps);
    auto bbox_tensors = tensors_from_output_payload(bbox_owner, bbox_layout);
    check(bbox_tensors.size() == 1 && bbox_tensors[0].route.name == "BBOX" &&
              bbox_tensors[0].dtype == simaai::neat::pcie::TensorDType::UInt8 &&
              bbox_tensors[0].shape == std::vector<std::int64_t>({sizeof(bbox)}) &&
              bbox_tensors[0].data == bbox_owner->map.data + 64 &&
              bbox_tensors[0].size_bytes == sizeof(bbox),
          "BBOX public view contract changed");
    for (const char* tag :
         {"BBOX", "BBOX_POSE", "BBOX_SEGMENTATION", "BBOX_SEGMENTATION_POSE", "BBOX_OBB_V1"}) {
      for (bool byte_stream : {false, true}) {
        auto* tagged_caps = byte_stream ? caps(0, {}, tag) : caps(128, {64, sizeof(bbox)}, tag);
        const auto tagged_layout = resolve_output_layout(facts, tagged_caps, true);
        gst_caps_unref(tagged_caps);
        auto tagged = tensors_from_output_payload(bbox_owner, tagged_layout);
        check(tagged.size() == 1 && tagged.front().route.name == tag &&
                  tagged.front().dtype == simaai::neat::pcie::TensorDType::UInt8 &&
                  tagged.front().data == bbox_owner->map.data + (byte_stream ? 0 : 64) &&
                  tagged.front().size_bytes == (byte_stream ? 128 : sizeof(bbox)),
              "BoxDecode output lost its tag or its zero-copy payload view");
      }
    }
    rejects(facts, caps(128, {64, sizeof(bbox)}, "BBOX_UNKNOWN"));
    std::weak_ptr<MappedSample> bbox_weak = bbox_owner;
    bbox_owner.reset();
    check(!bbox_weak.expired() && std::memcmp(bbox_tensors[0].data, bbox.data(), sizeof(bbox)) == 0,
          "BBOX view read scratch bytes or lost its owner");
    bbox_tensors.clear();
    check(bbox_weak.expired(), "BBOX output owner leaked");
    rejects(facts, caps(128, {64, sizeof(bbox), 0, 4}, "BBOX"));
    std::cout << "PCIe output layout tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
