#include "gst/GstInit.h"
#include "gst/SimaTensorSetMetaAbi.h"
#include "pipeline/gst/InputStreamInternal.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SimaaiGstCompat.h"
#include "dmabuf_test_utils.h"
#include "test_main.h"
#include "owned_output_test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string_view>
#include <tuple>
#include <utility>

namespace {
using namespace simaai::neat;
using namespace simaai::neat::pipeline_internal;
using namespace simaai::gst;

template <class Action>
void require_rejected(Action action, const std::string& context, std::string_view diagnostic = {}) {
  bool rejected = false;
  try {
    action();
  } catch (const std::runtime_error& error) {
    require(std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            context + ": unexpected error: " + error.what());
    rejected = true;
  }
  require(rejected, context + ": invalid Owned sample was accepted");
}

void exercise(bool dma_source, bool compact) {
  bool released = false;
  auto buffer = std::shared_ptr<GstBuffer>(gst_buffer_new(), gst_buffer_unref);
  for (unsigned i = 0; i < 2; ++i) {
    auto allocation =
        std::shared_ptr<GstBuffer>(dma_source ? sima_test::allocate_cma_dmabuf(64)
                                              : gst_buffer_new_allocate(nullptr, 64, nullptr),
                                   gst_buffer_unref);
    auto sample = std::shared_ptr<GstSample>(
        gst_sample_new(allocation.get(), nullptr, nullptr, nullptr), gst_sample_unref);
    Tensor reference;
    reference.storage = make_gst_sample_storage(sample.get());
    auto storage = tensor_view_from_sample_memory(reference, 0).storage;
    {
      auto map = storage->map(MapMode::Write);
      require(map.data && map.size_bytes >= 64, "fixture mapping");
      for (unsigned j = 0; j < 64; ++j)
        static_cast<unsigned char*>(map.data)[j] = static_cast<unsigned char>(j + 64 * i);
    }
    auto* memory = gst_buffer_peek_memory(allocation.get(), 0);
    gst_buffer_append_memory(buffer.get(), gst_memory_ref(memory));
  }
  TensorBufferPublishContract contract;
  contract.stage_key = "owned-output";
  contract.physical_outputs = {{0, 64, "arena0"}, {1, 64, "arena1"}};
  for (int i = 0; i < 3; ++i) {
    TensorBufferPublishLogicalOutput head;
    head.logical_index = i;
    head.memory_index = head.physical_index = i / 2;
    head.backend_output_index = head.route_slot = i;
    head.logical_name = head.backend_name = "head" + std::to_string(i);
    head.segment_name = "arena" + std::to_string(i / 2);
    head.byte_offset = 4 + 16 * (i % 2);
    head.size_bytes = 4; // Logical bytes; the padded physical span is 10.
    head.dtype = SIMA_TENSOR_SET_DTYPE_INT8_V1;
    head.layout = SIMA_TENSOR_SET_LAYOUT_HW_V1;
    head.shape = {2, 2};
    head.stride_bytes = {8, 1};
    head.quant = TensorBufferQuantView{1, 1, {0.25, 0.5}, {-3, 7}};
    contract.logical_outputs.push_back(head);
  }
  std::string error;
  TensorBufferPreparedMetaTemplate prepared;
  require(tensor_buffer_prepare_meta_template_from_contract(contract, {{0, 0, 64}, {1, 0, 64}},
                                                            &prepared, &error),
          error);
  if (compact) {
    auto publication = tensor_buffer_freeze_publication(prepared, &error);
    require(publication && tensor_buffer_attach_publication(buffer.get(), publication, &error),
            error);
  } else {
    require(tensor_buffer_attach_prepared_meta(buffer.get(), prepared, &error), error);
  }
  InputOptions options;
  options.preprocess_meta.emplace();
  options.preprocess_meta->enabled = true;
  options.preprocess_meta->target_width = options.preprocess_meta->target_height = 640;
  options.preprocess_meta->resize_mode = "letterbox";
  require(apply_simaai_preprocess_meta_template(buffer.get(), options, 1280, 720),
          "preprocess fixture");
  GST_BUFFER_PTS(buffer.get()) = 1234;
  gst_mini_object_weak_ref(
      GST_MINI_OBJECT(buffer.get()),
      [](gpointer flag, GstMiniObject*) { *static_cast<bool*>(flag) = true; }, &released);
  auto caps = std::shared_ptr<GstCaps>(gst_caps_new_empty_simple("application/vnd.simaai.tensor"),
                                       gst_caps_unref);
  auto source = std::shared_ptr<GstSample>(
      gst_sample_new(buffer.get(), caps.get(), nullptr, nullptr), gst_sample_unref);
  reset_tensor_io_stats();
  InputStream::State state;
  state.opt.copy_output = true;
  state.lifetime_token = std::make_shared<int>(0);
  auto owned = decode_sample_from_inputstream_state(state, source.get(), "owned output test");
  state.lifetime_token.reset();
  require(!sample_has_device_gstsample_producer_lifetime(owned),
          "independent output must not depend on producer Run lifetime");
  require(owned.owned && owned.tensors.size() == 3, "owned logical outputs");
  const auto stats = snapshot_tensor_io_stats();
  require(stats.tensor_copy_count == 2 && stats.tensor_copy_bytes == 30,
          "copy three ten-byte padded spans into two independent carriers");
  auto* output =
      gst_sample_get_buffer(static_cast<GstSample*>(owned.tensors[0].storage->holder.get()));
  require(gst_buffer_n_memory(output) == 2, "preserve physical memory slots");
  for (unsigned i = 0; i < 2; ++i) {
    auto* memory = gst_buffer_peek_memory(output, i);
    require(sima_test::is_system_memory(memory), "Owned output must be system memory");
    require(memory != gst_buffer_peek_memory(buffer.get(), i),
            "Owned must not reuse producer allocation");
  }
  (void)sima_test::require_owned_output(owned, "independent Owned control");
  {
    auto not_owned = owned;
    not_owned.owned = false;
    require_rejected([&] { sima_test::require_owned_output(not_owned, "not Owned"); },
                     "Owned flag control");
    // A borrowed CPU producer is system memory too; the release check below
    // proves independence for that source.
    if (dma_source) {
      auto borrowed = sample_from_gst_envelope(source.get(), "borrowed control", false, nullptr);
      borrowed.owned = true; // A flag alone must not disguise a producer allocation.
      require_rejected([&] { sima_test::require_owned_output(borrowed, "claimed Owned producer"); },
                       "borrowed carrier control");
    }
    // An independent backing allocation still must not retain a producer parent.
    auto parent_buffer = std::shared_ptr<GstBuffer>(gst_buffer_new(), gst_buffer_unref);
    gst_buffer_append_memory(parent_buffer.get(),
                             gst_memory_ref(gst_buffer_peek_memory(output, 0)));
    require(gst_buffer_add_parent_buffer_meta(parent_buffer.get(), buffer.get()) != nullptr,
            "parent-meta control fixture");
    auto parent_sample = std::shared_ptr<GstSample>(
        gst_sample_new(parent_buffer.get(), caps.get(), nullptr, nullptr), gst_sample_unref);
    Sample parent_owned;
    parent_owned.kind = SampleKind::Tensor;
    parent_owned.tensor.emplace();
    parent_owned.tensor->storage = make_gst_sample_storage(parent_sample.get());
    parent_owned.owned = true;
    require_rejected([&] { sima_test::require_owned_output(parent_owned, "Owned parent"); },
                     "producer parent control");
  }
  // Drop every producer reference, including metadata. The output must not pin
  // its pool via a parent-buffer meta, mapping callback or shared holder.
  for (int i = 0; i < 2; ++i) {
    Tensor reference;
    reference.storage = make_gst_sample_storage(source.get());
    auto selected = tensor_view_from_sample_memory(reference, i);
    auto mapping = selected.storage->map(MapMode::Write);
    require(mapping.data && mapping.size_bytes >= 64, "producer reuse mapping");
    std::memset(mapping.data, 0, 64);
  }
  source.reset();
  buffer.reset();
  require(released, "Owned output retained producer loan");
  for (int i = 0; i < 3; ++i) {
    const auto& tensor = owned.tensors[i];
    sima_test::require_owned_carrier_extent(tensor, i == 2 ? 14 : 30, "padded head");
    require(tensor.storage->sima_segments.size() == 2 &&
                tensor.storage->sima_segments[0].size_bytes == 30 &&
                tensor.storage->sima_segments[1].size_bytes == 14,
            "padded heads must publish both final carrier extents");
    require(tensor.shape == std::vector<int64_t>({2, 2}) &&
                tensor.strides_bytes == std::vector<int64_t>({8, 1}) &&
                tensor.byte_offset == 4 + 16 * (i % 2) && tensor.route.memory_index == i / 2,
            "preserve logical shape, padded strides, offset and head order");
    require(tensor.semantic.quant &&
                tensor.semantic.quant->scales == std::vector<float>({0.25F, 0.5F}) &&
                tensor.semantic.quant->zero_points == std::vector<int32_t>({-3, 7}),
            "quantization");
    require(tensor.semantic.preprocess && tensor.semantic.preprocess->original_width == 1280,
            "preprocess geometry");
    auto view = tensor.view_read();
    const auto* bytes = static_cast<const unsigned char*>(view.data);
    require(bytes && view.size_bytes >= 10, "copied padded head mapping");
    for (int j = 0; j < 10; ++j) {
      require(bytes[j] == 64 * (i / 2) + 4 + 16 * (i % 2) + j,
              "copied head must preserve every byte, including internal stride padding");
    }
  }
  const auto before = snapshot_tensor_io_stats();
  auto reentry = sample_to_gst_envelope_holder(owned, &error, true);
  require(bool(reentry), "reentry: " + error);
  auto* input = gst_sample_get_buffer(static_cast<GstSample*>(reentry.get()));
  require(gst_buffer_n_memory(input) == 2, "reentry carrier count");
  const auto root = [](GstMemory* memory) {
    while (memory && memory->parent)
      memory = memory->parent;
    return memory;
  };
  for (unsigned i = 0; i < 2; ++i)
    require(root(gst_buffer_peek_memory(input, i)) == root(gst_buffer_peek_memory(output, i)),
            "reentry must not copy again");
  require(snapshot_tensor_io_stats().tensor_copy_count == before.tensor_copy_count,
          "no reentry staging copy");
  sima_test::require_explicit_host_copy(owned, "explicit host conversion");
  auto retained = sample_from_gst_envelope(static_cast<GstSample*>(reentry.get()), "retain output",
                                           false, nullptr);
  materialize_owned_output(retained, true);
  require(retained.owned, "Auto copies CPU memory that no framework pool certified");
}

void exercise_overlapping_owned_views() {
  std::array<std::uint8_t, 64> source{};
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<std::uint8_t>(i + 1);
  }
  Tensor high;
  high.storage = make_cpu_external_storage(source.data(), source.size());
  high.shape = {16};
  high.byte_offset = 12;
  high.route.logical_index = 3;
  Tensor low = high;
  low.byte_offset = 4;
  low.route.logical_index = 7;
  Sample output;
  output.kind = SampleKind::Bundle;
  output.fields = {sample_from_tensors({high, low}), sample_from_tensors({high})};

  reset_tensor_io_stats();
  materialize_owned_output(output);
  const auto stats = snapshot_tensor_io_stats();
  require(stats.tensor_copy_count == 1 && stats.tensor_copy_bytes == 24,
          "overlapping and repeated views must copy the 24-byte union once");
  const auto& first = output.fields[0].tensors[0];
  const auto& second = output.fields[0].tensors[1];
  const auto& nested = output.fields[1].tensors[0];
  require(first.byte_offset == 12 && second.byte_offset == 4 && nested.byte_offset == 12 &&
              first.route.logical_index == 3 && second.route.logical_index == 7,
          "sorting copy intervals must not reorder the Sample");
  source.fill(0xFF);
  for (const auto* tensor : {&first, &second, &nested}) {
    sima_test::require_owned_carrier_extent(*tensor, 28, "overlapping views");
    const auto map = tensor->storage->map(MapMode::Read);
    require(map.data == first.storage->data && map.size_bytes == 28,
            "all overlapping bindings must share one allocation");
    const auto* data = static_cast<const std::uint8_t*>(map.data);
    for (std::size_t i = 0; i < map.size_bytes; ++i) {
      require(data[i] == (i < 4 ? 0 : i + 1), "overlapping carrier bytes after producer reuse");
    }
  }
  const auto write = first.map(MapMode::Write);
  require(write.data && write.size_bytes >= 16, "overlapping Owned view must be writable");
  *static_cast<std::uint8_t*>(write.data) = 0xA5;
  const auto second_view = second.map_read();
  const auto nested_view = nested.map_read();
  require(second_view.data && second_view.size_bytes >= 16 && nested_view.data &&
              nested_view.size_bytes >= 16,
          "overlapping Owned aliases must remain readable");
  require(static_cast<const std::uint8_t*>(second_view.data)[8] == 0xA5 &&
              *static_cast<const std::uint8_t*>(nested_view.data) == 0xA5 && source[12] == 0xFF,
          "overlap writes must reach all Owned aliases but not the reused producer");
}

TessSpec padded_bf16_layout() {
  TessSpec tess;
  tess.format = "MLA_TILED_BF16_PAD16";
  tess.slice_shape = {1, 1, 1, 16};
  tess.axes = {0, 1, 2, 3};
  tess.storage_bytes = 32;
  return tess;
}

void exercise_owned_span_boundaries() {
  std::array<std::uint8_t, 64> source{};
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<std::uint8_t>(i + 1);
  }
  Tensor scalar;
  scalar.storage = make_cpu_external_storage(source.data(), source.size());
  scalar.dtype = TensorDType::Int32;
  scalar.byte_offset = 8;
  auto tile = scalar;
  tile.dtype = TensorDType::BFloat16;
  tile.shape = {1, 1, 1, 9};
  tile.semantic.tess = padded_bf16_layout();
  Tensor opaque;
  opaque.storage = scalar.storage;
  opaque.semantic.tess = TessSpec{{}, "MLA"};
  Tensor byte_stream;
  byte_stream.storage = scalar.storage;
  byte_stream.shape = {16};
  byte_stream.semantic.byte_stream.emplace();
  auto image = scalar;
  image.dtype = TensorDType::UInt8;
  image.shape = {2, 2};
  image.strides_bytes = {8, 1};
  image.byte_offset = 0;
  image.semantic.image.emplace();
  image.semantic.image->format = ImageSpec::PixelFormat::GRAY8;
  auto short_broadcast = scalar;
  short_broadcast.storage = make_cpu_external_storage(source.data(), 6);
  short_broadcast.dtype = TensorDType::UInt8;
  short_broadcast.shape = {2, 2};
  short_broadcast.strides_bytes = {0, 1};
  short_broadcast.byte_offset = 4;
  auto empty = scalar;
  empty.shape = {0, 2};
  unsigned empty_maps = 0;
  empty.storage = make_cpu_external_storage(source.data(), source.size());
  empty.storage->map_fn = [&](MapMode) {
    ++empty_maps;
    return Mapping{};
  };
  const auto check = [&](const Tensor& view, std::size_t extent, std::size_t begin,
                         std::size_t length, const std::string& context,
                         PayloadType payload = PayloadType::Tensor,
                         std::string_view payload_tag = {}, std::string_view legacy_format = {},
                         std::string_view caps = {}) {
    std::string error;
    const bool valid = view.validate(&error);
    require(valid, context + ": invalid Owned fixture: " + error);
    auto output = sample_from_tensors({view});
    output.payload_type = payload;
    output.payload_tag = payload_tag;
    output.format = legacy_format;
    output.caps_string = caps;
    reset_tensor_io_stats();
    materialize_owned_output(output);
    const auto stats = snapshot_tensor_io_stats();
    require(stats.tensor_copy_count == 1 && stats.tensor_copy_bytes == length,
            context + ": unexpected source-byte charge");
    const auto& copied = output.tensors[0];
    require(copied.byte_offset == view.byte_offset && copied.shape == view.shape &&
                copied.strides_bytes == view.strides_bytes,
            context + ": changed tensor view");
    sima_test::require_owned_carrier_extent(copied, extent, context);
    const auto mapping = copied.storage->map(MapMode::Read);
    require(mapping.data && mapping.size_bytes == extent, context + ": mapped extent");
    const auto* data = static_cast<const std::uint8_t*>(mapping.data);
    for (std::size_t i = 0; i < extent; ++i) {
      require(data[i] == (i >= begin && i - begin < length ? source[i] : 0),
              context + ": wrong copied byte or uninitialized hole");
    }
    return copied;
  };
  require(check(scalar, 12, 8, 4, "nonzero scalar").copy_dense_bytes_tight() ==
              std::vector<std::uint8_t>(source.begin() + 8, source.begin() + 12),
          "scalar lost its native value bytes");
  const auto tiled_copy = check(tile, 64, 0, 64, "nonzero padded tile");
  require(tiled_copy.has_tiled_storage() && tiled_copy.semantic.tess->storage_bytes == 32 &&
              tiled_copy.copy_payload_bytes() ==
                  std::vector<std::uint8_t>(source.begin() + 8, source.begin() + 40),
          "tiled tensor lost layout authority or physical padding");
  tile.byte_offset = 0;
  check(tile, 64, 0, 64, "offset-zero padded tile");
  check(opaque, 64, 0, 64, "shape-less opaque storage");
  check(byte_stream, 64, 0, 64, "byte stream with padded backing");
  check(image, 64, 0, 64, "dense raw image");
  image.semantic.image.reset();
  check(image, 64, 0, 64, "raw image identified by the Sample", PayloadType::Image);
  auto tagged = scalar;
  tagged.dtype = TensorDType::BFloat16;
  tagged.shape = {2, 2};
  tagged.strides_bytes = {8, 2};
  tagged.semantic.tess = TessSpec{{}, "evxx_bfloat16"};
  tagged.semantic.preprocess.emplace();
  tagged.semantic.preprocess->affine_m02 = 1.25;
  const auto tagged_copy =
      check(tagged, 20, 8, 12, "format-only affine-strided view", PayloadType::Tensor, "BF16");
  const std::vector<std::uint8_t> logical{9, 10, 11, 12, 17, 18, 19, 20};
  require(tagged_copy.copy_dense_bytes_tight() == logical && tagged_copy.semantic.preprocess &&
              tagged_copy.semantic.preprocess->affine_m02 == 1.25,
          "tagged copy must preserve native values and preprocess affine metadata");

  auto typed = scalar;
  typed.shape = {2};
  for (const auto& [format, dtype, span] :
       {std::tuple{"U8", TensorDType::UInt8, 2U}, std::tuple{"EVXX_FP32", TensorDType::Float32, 8U},
        std::tuple{"evxx_fp64", TensorDType::Float64, 16U},
        std::tuple{"EVXX_FLOAT64", TensorDType::Float64, 16U}}) {
    typed.semantic.tess = TessSpec{{}, format};
    typed.dtype = dtype;
    check(typed, 8 + span, 8, span, format);
    typed.dtype = TensorDType::Int32;
    check(typed, 64, 0, 64, std::string("mismatched ") + format);
  }

  auto layout_sensitive = tagged;
  for (const auto* format : {"INT16", "BF16_TESS", "BF16_COMPRESSED", "MLA", "VENDOR_OPAQUE"}) {
    layout_sensitive.semantic.tess->format = format;
    check(layout_sensitive, 64, 0, 64, format);
  }
  layout_sensitive.semantic.tess->format = "BF16";
  layout_sensitive.semantic.tess->slice_shape = {1, 1, 2, 2};
  check(layout_sensitive, 64, 0, 64, "plain dtype token with tile shape");
  layout_sensitive.semantic.tess->slice_shape.clear();
  layout_sensitive.semantic.tess->axes = {-1, -1, 0, 1};
  check(layout_sensitive, 64, 0, 64, "plain dtype token with tile axes");
  auto rankless = tagged;
  rankless.shape.clear();
  rankless.strides_bytes.clear();
  check(rankless, 64, 0, 64, "plain dtype token without dense geometry");
  check(tagged, 64, 0, 64, "plain dtype token on opaque Sample", PayloadType::Tensor, "BYTESTREAM");
  auto untagged = tagged;
  untagged.semantic.tess.reset();
  check(untagged, 64, 0, 64, "untagged view on opaque Sample", PayloadType::Tensor, "BYTESTREAM");
  check(untagged, 20, 8, 12, "untagged view on plain Sample", PayloadType::Tensor, "BF16");
  check(untagged, 64, 0, 64, "untagged view on conflicting Sample", PayloadType::Tensor, "FP32");
  check(untagged, 64, 0, 64, "untagged view on conflicting legacy format", PayloadType::Tensor, {},
        "FP32");
  constexpr std::string_view kPlainCaps = "application/vnd.simaai.tensor,format=(string)BF16";
  constexpr std::string_view kOpaqueCaps =
      "application/vnd.simaai.tensor,format=(string)BYTESTREAM";
  check(untagged, 20, 8, 12, "untagged view with plain caps", PayloadType::Tensor, {}, {},
        kPlainCaps);
  check(untagged, 64, 0, 64, "untagged view with opaque caps", PayloadType::Tensor, {}, {},
        kOpaqueCaps);
  // A matching numerical tag does not hide caps that name a packed transport.
  check(untagged, 20, 8, 12, "matching tag with plain caps", PayloadType::Tensor, "BF16", {},
        kPlainCaps);
  check(tagged, 20, 8, 12, "matching tess tag with plain caps", PayloadType::Tensor, {}, {},
        kPlainCaps);
  check(untagged, 64, 0, 64, "matching tag with opaque caps", PayloadType::Tensor, "BF16", {},
        kOpaqueCaps);
  check(untagged, 64, 0, 64, "matching legacy format with opaque caps", PayloadType::Tensor, {},
        "BF16", kOpaqueCaps);
  check(tagged, 64, 0, 64, "matching tess tag with opaque caps", PayloadType::Tensor, {}, {},
        kOpaqueCaps);
  // Caps of another data type override only an untagged view; caps without a format change nothing.
  constexpr std::string_view kOtherTypeCaps = "application/vnd.simaai.tensor,format=(string)FP32";
  constexpr std::string_view kNoFormatCaps = "application/vnd.simaai.tensor,rank=(int)2";
  check(untagged, 64, 0, 64, "untagged view with caps of another type", PayloadType::Tensor, {}, {},
        kOtherTypeCaps);
  check(untagged, 20, 8, 12, "matching tag with caps of another type", PayloadType::Tensor, "BF16",
        {}, kOtherTypeCaps);
  check(untagged, 20, 8, 12, "untagged view with caps without format", PayloadType::Tensor, {}, {},
        kNoFormatCaps);
  check(untagged, 20, 8, 12, "matching tag with caps without format", PayloadType::Tensor, "BF16",
        {}, kNoFormatCaps);
  // A field that only ends in "format" must not hide the real `format` field.
  check(untagged, 64, 0, 64, "matching tag with data_format before opaque format",
        PayloadType::Tensor, "BF16", {},
        "application/vnd.simaai.tensor,data_format=(string)BF16,format=(string)BYTESTREAM");
  auto dense = untagged; // Non-envelope tensor transport needs a contiguous view.
  dense.shape = {6};
  dense.strides_bytes = {2};
  for (const std::string_view tag : {std::string_view{}, std::string_view{"BF16"}}) {
    const std::string context = "re-entry with tag '" + std::string(tag) + "'";
    Sample reentry;
    reentry.kind = SampleKind::Tensor;
    reentry.tensor = dense;
    reentry.payload_tag = tag;
    reentry.caps_string = kPlainCaps;
    require(!derive_sample_spec_or_throw(reentry).tensor_envelope_transport,
            context + ": plain caps must not select envelope transport");
    reentry.caps_string = kOpaqueCaps;
    require(derive_sample_spec_or_throw(reentry).tensor_envelope_transport,
            context + ": opaque caps must select envelope transport");
    materialize_owned_output(reentry);
    // Envelope transport pushes the carrier itself, so it must hold every source byte.
    std::string error;
    const auto holder = sample_to_gst_envelope_holder(reentry, &error, true);
    require(holder != nullptr, context + ": envelope: " + error);
    auto* pushed = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
    GstMapInfo info{};
    require(pushed && gst_buffer_map(pushed, &info, GST_MAP_READ), context + ": map envelope");
    const bool whole =
        info.size == source.size() && std::memcmp(info.data, source.data(), source.size()) == 0;
    gst_buffer_unmap(pushed, &info);
    require(whole, context + ": re-entry envelope lost source bytes");
  }
  auto object = tagged;
  object.semantic.feature = FeatureSpec{"FEATURE_POINTS_V1"};
  check(object, 64, 0, 64, "plain dtype token on a structured payload");
  object.semantic.tess.reset();
  check(object, 64, 0, 64, "untagged structured payload");

  auto full_alias = sample_from_tensors({tagged, byte_stream});
  reset_tensor_io_stats();
  materialize_owned_output(full_alias);
  const auto alias_stats = snapshot_tensor_io_stats();
  require(alias_stats.tensor_copy_count == 1 && alias_stats.tensor_copy_bytes == 64 &&
              full_alias.tensors[0].storage->data == full_alias.tensors[1].storage->data &&
              full_alias.tensors[0].byte_offset == 8 &&
              full_alias.tensors[0].copy_dense_bytes_tight() == logical,
          "whole authority must dominate a smaller numerical alias without splitting it");
  sima_test::require_owned_carrier_extent(full_alias.tensors[0], 64, "whole authority alias");
  check(short_broadcast, 6, 4, 2, "physical-only broadcast capacity");
  check(empty, 8, 8, 0, "empty view at nonzero offset");
  empty.byte_offset = 0;
  check(empty, 1, 0, 0, "empty transport sentinel");
  require(empty_maps == 0, "empty views must not map the source");

  auto invalid = scalar;
  invalid.byte_offset = 62;
  auto output = sample_from_tensors({scalar, invalid});
  reset_tensor_io_stats();
  require_rejected([&] { materialize_owned_output(output); }, "last invalid binding",
                   "tensor view exceeds selected carrier bounds");
  require(snapshot_tensor_io_stats().tensor_copy_count == 0 &&
              output.tensors[0].storage == scalar.storage,
          "a late invalid binding must not copy or publish a valid sibling");
  output.tensors[1] = scalar;
  output.tensors[1].shape = {std::numeric_limits<int64_t>::max(), 2};
  require_rejected([&] { materialize_owned_output(output); }, "dense span overflow",
                   "tensor span overflow");
  require(snapshot_tensor_io_stats().tensor_copy_count == 0, "overflow must fail before copy");

  for (const bool null_mapping : {false, true}) {
    auto short_read = scalar;
    short_read.storage = make_cpu_external_storage(source.data(), source.size());
    short_read.storage->map_fn = [&](MapMode) {
      Mapping mapping;
      mapping.data = null_mapping ? nullptr : source.data();
      mapping.size_bytes = null_mapping ? source.size() : 12;
      return mapping;
    };
    auto unreadable = sample_from_tensors({short_read});
    require_rejected([&] { materialize_owned_output(unreadable); }, "unreadable carrier",
                     "cannot map complete source storage");
    require(snapshot_tensor_io_stats().tensor_copy_count == 0 &&
                unreadable.tensors[0].storage == short_read.storage,
            "an incomplete mapping must not count or publish a copy");
  }
}

void exercise_tight_single_reentry(const Tensor& tensor, const Tensor& borrowed,
                                   const std::vector<std::uint8_t>& expected) {
  Sample legacy;
  legacy.kind = SampleKind::Tensor;
  legacy.tensor = borrowed;
  require(derive_sample_spec_or_throw(legacy).tensor_envelope_transport,
          "padded legacy view fixture must initially need envelope transport");
  legacy.tensor = tensor;
  const auto set = sample_from_tensors({tensor});
  const auto legacy_spec = derive_sample_spec_or_throw(legacy);
  const auto spec = derive_sample_spec_or_throw(set);
  require(legacy_spec.tensor_envelope_transport == tensor.semantic.tess.has_value() &&
              legacy_spec.required_bytes_actual == expected.size() &&
              spec.tensor_envelope_transport && spec.required_bytes_actual == expected.size(),
          "only an untagged legacy single tensor loses the envelope requirement");

  // Actual push still normalizes the legacy Sample to a TensorSet.
  auto* pipeline = gst_pipeline_new("owned-single-reentry");
  auto* source = GST_ELEMENT(
      g_object_new(GST_TYPE_APP_SRC, "is-live", TRUE, "format", GST_FORMAT_TIME, nullptr));
  auto* sink = GST_ELEMENT(
      g_object_new(GST_TYPE_APP_SINK, "sync", FALSE, "enable-last-sample", FALSE, nullptr));
  require(pipeline && source && sink, "create single-tensor re-entry pipeline");
  gst_bin_add_many(GST_BIN(pipeline), source, sink, nullptr);
  InputOptions input;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input.do_timestamp = false;
  InputStreamOptions options;
  options.copy_input = false;
  options.teardown_policy = InputStreamTeardownPolicy::MustReachNull;
  auto stream =
      InputStream::create(pipeline, GST_ELEMENT(gst_object_ref(source)),
                          GST_ELEMENT(gst_object_ref(sink)), spec, input, options, {}, nullptr);
  require(gst_element_link(source, sink), "link single-tensor re-entry pipeline");
  auto caps = std::shared_ptr<GstCaps>(caps_from_spec(spec), gst_caps_unref);
  gst_app_src_set_caps(GST_APP_SRC(source), caps.get());
  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "start single-tensor re-entry pipeline");
  for (const auto* sample : std::array<const Sample*, 2>{&legacy, &set}) {
    require(stream.try_push_message(*sample), "push Owned single-tensor re-entry");
    auto received = std::shared_ptr<GstSample>(
        gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 2 * GST_SECOND), gst_sample_unref);
    require(bool(received), "pull single-tensor re-entry");
    TensorBufferView descriptor;
    std::string error;
    require(tensor_buffer_descriptor_from_sample(received.get(), &descriptor, &error),
            "single-tensor re-entry descriptor: " + error);
    require(descriptor.tensors.size() == 1 && descriptor.tensors[0].byte_offset == 0 &&
                descriptor.tensors[0].size_bytes == expected.size() &&
                descriptor.tensors[0].shape == tensor.shape &&
                gst_buffer_get_size(gst_sample_get_buffer(received.get())) == expected.size(),
            "wrong single-tensor re-entry metadata or payload extent");
    const auto decoded =
        sample_from_gst_envelope(received.get(), "single-tensor re-entry", false, nullptr);
    require(decoded.tensors.size() == 1 && decoded.tensors[0].dtype == tensor.dtype &&
                decoded.tensors[0].copy_dense_bytes_tight() == expected,
            "single-tensor re-entry lost the native values after producer reuse");
  }
}

void exercise_packed_sibling_reentry() {
  enum class Layout { Alignment, Bf16, Fp32, Opaque, Tiled };
  const std::array<std::uint16_t, 16> bf16 = {0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0,
                                              0x40E0, 0x4100, 0x4110, 0xA1A1, 0xA2A2, 0xA3A3,
                                              0xA4A4, 0xA5A5, 0xA6A6, 0xA7A7};
  const std::array<float, 8> fp32 = {1.25F, -2.5F, 3.75F, -4.F, 5.5F, 10.F, 20.F, 30.F};
  constexpr std::size_t kFirstCapacity = 32;
  static_assert(sizeof(bf16) == kFirstCapacity && sizeof(fp32) == kFirstCapacity);
  for (const auto layout :
       {Layout::Fp32, Layout::Bf16, Layout::Alignment, Layout::Opaque, Layout::Tiled}) {
    const bool is_fp32 = layout == Layout::Fp32;
    const auto* feature =
        is_fp32 ? static_cast<const void*>(fp32.data()) : static_cast<const void*>(bf16.data());
    const std::size_t logical_bytes = is_fp32 ? 20U : 18U;
    const int first_dtype = is_fp32 ? SIMA_TENSOR_SET_DTYPE_FP32_V1 : SIMA_TENSOR_SET_DTYPE_BF16_V1;
    const std::array<std::uint16_t, 2> sibling = {0x4180, 0x4200};
    constexpr std::size_t kSiblingCapacity = 16;
    const auto backing = [](std::size_t bytes, const void* payload, std::size_t payload_bytes) {
      auto* producer = g_malloc(bytes);
      std::memset(producer, 0xEE, bytes);
      std::memcpy(producer, payload, payload_bytes);
      auto buffer =
          std::shared_ptr<GstBuffer>(gst_buffer_new_wrapped(producer, bytes), gst_buffer_unref);
      require(bool(buffer), "packed sibling producer buffer");
      auto sample = std::shared_ptr<GstSample>(
          gst_sample_new(buffer.get(), nullptr, nullptr, nullptr), gst_sample_unref);
      require(bool(sample), "packed sibling producer sample");
      return std::pair{std::move(sample), producer};
    };
    const auto [first_source, first_bytes] = backing(kFirstCapacity, feature, kFirstCapacity);
    const auto [second_source, second_bytes] =
        backing(kSiblingCapacity, sibling.data(), sizeof(sibling));
    Tensor first;
    first.storage = make_gst_sample_storage(first_source.get());
    first.dtype = is_fp32 ? TensorDType::Float32 : TensorDType::BFloat16;
    first.shape = is_fp32 ? std::vector<int64_t>{1, 5} : std::vector<int64_t>{1, 1, 1, 9};
    first.strides_bytes =
        is_fp32 ? std::vector<int64_t>{20, 4} : std::vector<int64_t>{18, 18, 18, 2};
    first.route.logical_index = 0;
    first.route.physical_index = 7;
    first.route.segment_name = "packed";
    first.route.name = "feature";
    if (is_fp32) {
      first.semantic.tess = TessSpec{{}, "EVXX_FLOAT32"};
    } else if (layout == Layout::Bf16) {
      first.semantic.tess = TessSpec{{}, "BF16"};
    } else if (layout == Layout::Opaque) {
      first.semantic.tess = TessSpec{{}, "MLA"};
    } else if (layout == Layout::Tiled) {
      first.semantic.tess = padded_bf16_layout();
      first.strides_bytes.clear();
    }
    Tensor second = first;
    second.storage = make_gst_sample_storage(second_source.get());
    second.dtype = TensorDType::BFloat16;
    second.shape = {1, 1, 1, 2};
    second.strides_bytes = {4, 4, 4, 2};
    second.route.logical_index = 1;
    second.route.name = "sibling";
    second.semantic.tess.reset();
    std::string error;
    const bool first_valid = first.validate(&error);
    require(first_valid, "invalid packed first fixture: " + error);
    const bool second_valid = second.validate(&error);
    require(second_valid, "invalid packed sibling fixture: " + error);
    require(first.dense_bytes_tight() == logical_bytes && second.dense_bytes_tight() == 4 &&
                first.has_tiled_storage() == (layout == Layout::Tiled),
            "packed fixture must distinguish logical bytes from carrier capacity");
    const std::size_t second_offset =
        layout == Layout::Tiled || layout == Layout::Opaque ? kFirstCapacity : logical_bytes;
    auto owned = sample_from_tensors({first, second});
    if (is_fp32) {
      owned.payload_tag = "EVXX_FLOAT32";
    }
    const std::string format = first.semantic.tess ? first.semantic.tess->format : "untagged";
    reset_tensor_io_stats();
    materialize_owned_output(owned);
    const auto stats = snapshot_tensor_io_stats();
    require(stats.tensor_copy_count == 2 && stats.tensor_copy_bytes == second_offset + 4,
            "packed sibling " + format + ": expected " + std::to_string(second_offset + 4) +
                " copied bytes in two carriers, got " + std::to_string(stats.tensor_copy_bytes));
    sima_test::require_owned_carrier_extent(owned.tensors[0], second_offset, "packed first");
    sima_test::require_owned_carrier_extent(owned.tensors[1], 4, "packed sibling");
    require(owned.tensors[0].has_tiled_storage() == first.has_tiled_storage() &&
                owned.tensors[0].strides_bytes == first.strides_bytes &&
                owned.tensors[0].semantic.tess.has_value() == first.semantic.tess.has_value() &&
                (!first.semantic.tess ||
                 owned.tensors[0].semantic.tess->format == first.semantic.tess->format),
            "Owned first tensor must retain its layout metadata");
    (void)sima_test::require_owned_output(owned, "packed sibling independent output");
    // The samples keep the producer bytes alive. Overwrite them only after
    // materialization has finished reading, without write-mapping shared buffers.
    std::memset(first_bytes, 0xEE, kFirstCapacity);
    std::memset(second_bytes, 0xEE, kSiblingCapacity);

    auto holder = make_sample_holder_from_bundle(owned, &error, /*allow_zero_copy=*/false);
    require(bool(holder), "packed sibling re-entry: " + error);
    auto* sample = static_cast<GstSample*>(holder.get());
    auto* buffer = gst_sample_get_buffer(sample);
    require(gst_buffer_n_memory(buffer) == 1 && gst_buffer_get_size(buffer) == second_offset + 4,
            "packed sibling re-entry must produce one real parent");
    if (layout == Layout::Tiled) {
      // This legacy writer can build the parent, but its tiled descriptor is
      // not canonically admissible. Check the bytes without decoding it as linear BF16.
      auto* meta = gst_buffer_get_custom_meta(buffer, SIMA_TENSOR_SET_META_NAME);
      require(meta != nullptr, "packed tiled parent has no raw tensor metadata");
      const auto* structure = gst_custom_meta_get_structure(meta);
      guint count = 0;
      guint descriptor_size = 0;
      require(
          structure &&
              gst_structure_get_uint(structure, SIMA_TENSOR_SET_META_FIELD_TENSOR_COUNT, &count) &&
              count == 2 &&
              gst_structure_get_uint(structure, SIMA_TENSOR_SET_META_FIELD_DESCRIPTOR_SIZE,
                                     &descriptor_size) &&
              descriptor_size == sizeof(SimaTensorDescriptorV2),
          "packed tiled parent has wrong descriptor count or element size");
      const auto* value =
          gst_structure_get_value(structure, SIMA_TENSOR_SET_META_FIELD_DESCRIPTORS);
      require(value && G_VALUE_HOLDS(value, G_TYPE_BYTES), "missing packed tiled descriptor bytes");
      auto* bytes = static_cast<GBytes*>(g_value_get_boxed(value));
      require(bytes != nullptr, "missing packed tiled descriptor payload");
      gsize size = 0;
      const auto* data = g_bytes_get_data(bytes, &size);
      std::array<SimaTensorDescriptorV2, 2> raw{};
      require(data && size == raw.size() * sizeof(raw[0]), "wrong raw descriptor bytes length");
      std::memcpy(raw.data(), data, size);
      require(raw[0].logical_index == first.route.logical_index &&
                  raw[1].logical_index == second.route.logical_index &&
                  raw[0].physical_index == first.route.physical_index &&
                  raw[1].physical_index == second.route.physical_index &&
                  raw[0].memory_index == 0 && raw[1].memory_index == 0 && raw[0].byte_offset == 0 &&
                  raw[0].size_bytes == kFirstCapacity &&
                  raw[1].byte_offset == static_cast<int64_t>(second_offset) &&
                  raw[1].size_bytes == sizeof(sibling) &&
                  raw[0].dtype == SIMA_TENSOR_SET_DTYPE_BF16_V1 &&
                  raw[1].dtype == SIMA_TENSOR_SET_DTYPE_BF16_V1 &&
                  raw[0].rank == first.shape.size() && raw[1].rank == second.shape.size() &&
                  std::equal(first.shape.begin(), first.shape.end(), raw[0].shape) &&
                  std::equal(second.shape.begin(), second.shape.end(), raw[1].shape) &&
                  std::equal(second.strides_bytes.begin(), second.strides_bytes.end(),
                             raw[1].stride_bytes),
              "raw tiled descriptors changed the first extent or the packed sibling binding");

      std::array<std::uint8_t, kFirstCapacity + sizeof(sibling)> payload{};
      const auto sibling_offset = static_cast<std::size_t>(raw[1].byte_offset);
      require(gst_buffer_extract(buffer, 0, payload.data(), payload.size()) == payload.size() &&
                  std::memcmp(payload.data(), feature, kFirstCapacity) == 0 &&
                  std::memcmp(payload.data() + sibling_offset, sibling.data(), sizeof(sibling)) ==
                      0,
              "tiled parent lost physical payload, padding or sibling bytes after producer reuse");
      Tensor native_sibling;
      native_sibling.dtype = second.dtype;
      native_sibling.shape = second.shape;
      native_sibling.strides_bytes = second.strides_bytes;
      native_sibling.storage =
          make_cpu_external_storage(payload.data() + sibling_offset, sizeof(sibling));
      const auto native = native_sibling.copy_dense_bytes_tight();
      require(native.size() == sizeof(sibling) &&
                  std::memcmp(native.data(), sibling.data(), sizeof(sibling)) == 0,
              "raw tiled parent's independent BF16 sibling changed after producer reuse");

      TensorBufferView rejected;
      error.clear();
      const bool admitted = tensor_buffer_descriptor_from_sample(sample, &rejected, &error);
      require(!admitted && error == "tensor buffer view logical bytes do not match shape/dtype",
              "expected unchanged rejection of the packed tiled descriptor: " + error);
      std::string decode_error;
      try {
        (void)sample_from_gst_envelope(sample, "packed tiled re-entry", false, nullptr);
      } catch (const std::runtime_error& failure) {
        decode_error = failure.what();
      }
      require(decode_error == "packed tiled re-entry: invalid canonical TensorSet: " + error,
              "canonical decode must reject the packed tiled descriptor: " + decode_error);
      continue;
    }

    TensorBufferView descriptor;
    const bool admitted = tensor_buffer_descriptor_from_sample(sample, &descriptor, &error);
    require(admitted,
            "packed sibling descriptor at offset " + std::to_string(second_offset) + ": " + error);
    require(descriptor.tensors.size() == 2 && descriptor.tensors[0].memory_index == 0 &&
                descriptor.tensors[1].memory_index == 0 && descriptor.tensors[0].byte_offset == 0 &&
                descriptor.tensors[0].logical_index == first.route.logical_index &&
                descriptor.tensors[1].logical_index == second.route.logical_index &&
                descriptor.tensors[0].physical_index == first.route.physical_index &&
                descriptor.tensors[1].physical_index == second.route.physical_index &&
                descriptor.tensors[0].logical_name == "feature" &&
                descriptor.tensors[0].segment_name == "packed" &&
                descriptor.tensors[0].size_bytes == logical_bytes &&
                descriptor.tensors[0].shape == first.shape &&
                descriptor.tensors[0].stride_bytes == first.strides_bytes &&
                descriptor.tensors[0].dtype == first_dtype &&
                descriptor.tensors[1].logical_name == "sibling" &&
                descriptor.tensors[1].segment_name == "packed" &&
                descriptor.tensors[1].byte_offset == static_cast<int64_t>(second_offset) &&
                descriptor.tensors[1].size_bytes == 4 &&
                descriptor.tensors[1].dtype == SIMA_TENSOR_SET_DTYPE_BF16_V1 &&
                descriptor.tensors[1].stride_bytes == second.strides_bytes &&
                descriptor.tensors[1].shape == second.shape,
            "packed sibling descriptor lost identity, shared parent, offset or size");
    TensorBufferPhysicalBinding head{}, tail{};
    require(tensor_buffer_physical_binding_at(buffer, 0, &head, &error) &&
                tensor_buffer_physical_binding_at(buffer, 1, &tail, &error) &&
                head.memory_index == 0 && head.byte_offset == 0 &&
                head.size_bytes == second_offset && tail.memory_index == 0 &&
                tail.byte_offset == second_offset && tail.size_bytes == 4,
            "packed sibling re-entry has no binding per pushed position: " + error);
    const auto decoded =
        sample_from_gst_envelope(sample, "packed sibling re-entry", false, nullptr);
    require(decoded.tensors.size() == 2 && decoded.tensors[0].dtype == first.dtype &&
                decoded.tensors[0].byte_offset == 0 && decoded.tensors[1].dtype == second.dtype &&
                decoded.tensors[1].byte_offset == static_cast<int64_t>(second_offset),
            "packed sibling native tensor binding");
    const auto packed_bytes = decoded.tensors[0].storage->map(MapMode::Read);
    require(packed_bytes.data && packed_bytes.size_bytes == second_offset + 4 &&
                std::memcmp(packed_bytes.data, feature, second_offset) == 0 &&
                std::memcmp(static_cast<const std::uint8_t*>(packed_bytes.data) + second_offset,
                            sibling.data(), sizeof(sibling)) == 0,
            "packed parent lost first payload/padding or second payload after producer reuse");
    const auto native_first = decoded.tensors[0].copy_dense_bytes_tight();
    require(native_first.size() == logical_bytes &&
                std::memcmp(native_first.data(), feature, logical_bytes) == 0,
            "native first tensor values changed after producer reuse");
    const auto native = decoded.tensors[1].copy_dense_bytes_tight();
    require(native.size() == sizeof(sibling) &&
                std::memcmp(native.data(), sibling.data(), sizeof(sibling)) == 0,
            "native BF16 sibling values changed after producer reuse");
    if (layout != Layout::Opaque) {
      const auto* data = static_cast<const std::uint8_t*>(feature);
      exercise_tight_single_reentry(owned.tensors[0], first, {data, data + logical_bytes});
    }
  }
}

void exercise_packed_runtime_whole() {
  // The installed Runtime allocator admits one synchronized ownership root for
  // the complete packed Y/UV allocation, not unrelated child allocations.
  gst_simaai_segment_memory_init_once();
  auto allocator = std::shared_ptr<GstAllocator>(gst_simaai_memory_get_segment_allocator(),
                                                 [](GstAllocator* p) { gst_object_unref(p); });
  require(allocator != nullptr, "packed Runtime allocator is unavailable");
  GstSimaaiAllocationParams parameters;
  gst_simaai_memory_allocation_params_init(&parameters);
  parameters.parent.flags = static_cast<GstMemoryFlags>(GST_SIMAAI_MEMORY_FLAG_DEFAULT);
  require(gst_simaai_memory_allocation_params_add_segment(&parameters, 16U, "Y") &&
              gst_simaai_memory_allocation_params_add_segment(&parameters, 8U, "UV"),
          "packed Runtime plane parameters");
  auto* memory = gst_allocator_alloc(allocator.get(), 24U, &parameters.parent);
  require(memory != nullptr, "packed Runtime plane allocation failed");
  {
    // Initialize the uniquely owned memory before the Sample adds buffer refs.
    // Runtime's allocator brackets this complete ownership-root CPU write.
    GstMapInfo map{};
    require(gst_memory_map(memory, &map, GST_MAP_WRITE),
            "packed Runtime synchronized root initialization");
    const bool complete = map.data && map.size == 24U;
    if (complete) {
      for (unsigned i = 0; i < 24U; ++i) {
        map.data[i] = static_cast<unsigned char>(i + 1U);
      }
    }
    gst_memory_unmap(memory, &map);
    require(complete, "packed Runtime root initialization extent");
  }

  bool released = false;
  auto buffer = std::shared_ptr<GstBuffer>(gst_buffer_new(), gst_buffer_unref);
  gst_buffer_append_memory(buffer.get(), memory);
  gst_mini_object_weak_ref(
      GST_MINI_OBJECT(buffer.get()),
      [](gpointer flag, GstMiniObject*) { *static_cast<bool*>(flag) = true; }, &released);
  auto source = std::shared_ptr<GstSample>(gst_sample_new(buffer.get(), nullptr, nullptr, nullptr),
                                           gst_sample_unref);
  Tensor tensor;
  tensor.storage = make_gst_sample_storage(source.get());
  tensor.shape = {4, 4};
  tensor.strides_bytes = {4, 1};
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::HW;
  tensor.planes = {{PlaneRole::Y, {4, 4}, {4, 1}, 0}, {PlaneRole::UV, {2, 4}, {4, 1}, 16}};
  tensor.route.physical_index = 7;
  require(tensor.storage && tensor.storage->size_bytes == 24U, "packed Runtime root extent");
  {
    // A partial GstMemory view still publishes its original typed segment table.
    // It is not authority for inventing a new packed plane layout or offsets.
    auto* partial = gst_memory_share(memory, 1, 23);
    require(partial != nullptr, "packed Runtime partial-view fixture");
    auto partial_buffer = std::shared_ptr<GstBuffer>(gst_buffer_new(), gst_buffer_unref);
    gst_buffer_append_memory(partial_buffer.get(), partial);
    auto partial_sample = std::shared_ptr<GstSample>(
        gst_sample_new(partial_buffer.get(), nullptr, nullptr, nullptr), gst_sample_unref);
    Sample invalid;
    invalid.kind = SampleKind::Tensor;
    invalid.tensor = tensor;
    invalid.tensor->storage = make_gst_sample_storage(partial_sample.get());
    reset_tensor_io_stats();
    require_rejected([&] { materialize_owned_output(invalid); },
                     "partial packed Runtime root authority");
    require(snapshot_tensor_io_stats().tensor_copy_count == 0U,
            "invalid packed Runtime whole view allocated/copied before rejection");
  }
  Sample owned;
  owned.kind = SampleKind::Tensor;
  owned.tensor = tensor;
  reset_tensor_io_stats();
  materialize_owned_output(owned);
  require(owned.owned && owned.tensor && snapshot_tensor_io_stats().tensor_copy_count == 1U &&
              snapshot_tensor_io_stats().tensor_copy_bytes == 24U,
          "copy packed Runtime ownership root once, including all planes");
  require(owned.tensor->route.memory_index == 0 && owned.tensor->route.physical_index == 7 &&
              owned.tensor->planes.size() == 2U && owned.tensor->planes[1].byte_offset == 16 &&
              owned.tensor->planes[1].strides_bytes == std::vector<int64_t>({4, 1}),
          "preserve packed Runtime plane offsets, strides and physical provenance");
  (void)sima_test::require_owned_output(owned, "packed Runtime independent output");
  tensor.storage.reset();
  source.reset();
  buffer.reset();
  require(released, "packed Runtime output retained its producer root");
  auto map = owned.tensor->storage->map(MapMode::Read);
  require(map.data && map.size_bytes == 24U, "packed Runtime independent mapping");
  for (unsigned i = 0; i < 24U; ++i) {
    require(static_cast<const unsigned char*>(map.data)[i] == i + 1U,
            "packed Runtime Y/UV copied payload");
  }
}

} // namespace

RUN_TEST("unit_owned_output_storage_test", ([] {
           gst_init_once();
           exercise_overlapping_owned_views();
           exercise_packed_sibling_reentry();
           exercise_owned_span_boundaries();
           exercise_packed_runtime_whole();
           for (bool dma_source : {false, true})
             for (bool compact : {false, true})
               exercise(dma_source, compact);
         }));
