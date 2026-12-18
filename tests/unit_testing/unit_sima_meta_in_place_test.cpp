// In-place updates preserve the meta, structure and sequence number.
// Shared direct writes fail without GLib criticals, and copies own independent structures.
#include "gst/GstSampleAttributes.h"
#include "nodes/io/Input.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/UxLogging.h"
#include "model_archive_test_utils.h"
#include "support/CompactFrameFixture.h"
#include "support/SimaMetaFixture.h"
#include "test_main.h"

#include <gstsimaaitensorbuffer_meta.h>

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace simaai::neat::test_support;

gint64 int64_field(GstBuffer* buffer, const char* field) {
  gint64 value = -1;
  auto* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  require(meta && gst_structure_get_int64(gst_custom_meta_get_structure(meta), field, &value),
          std::string("missing int64 field ") + field);
  return value;
}

guint64 uint64_field(GstBuffer* buffer, const char* field) {
  guint64 value = 0;
  auto* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  require(meta && gst_structure_get_uint64(gst_custom_meta_get_structure(meta), field, &value),
          std::string("missing uint64 field ") + field);
  return value;
}

std::string string_field(GstBuffer* buffer, const char* field) {
  auto* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  const char* value =
      meta ? gst_structure_get_string(gst_custom_meta_get_structure(meta), field) : nullptr;
  require(value != nullptr, std::string("missing string field ") + field);
  return value;
}

// The filler fields a writer never names must survive every write unchanged.
void require_fillers_kept(GstBuffer* buffer, int fields, const std::string& writer) {
  auto* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  GstStructure* s = gst_custom_meta_get_structure(meta);
  for (int i = 11; i < fields; ++i) {
    char name[32];
    std::snprintf(name, sizeof(name), "extra_field_%02d", i);
    int value = -1;
    require(gst_structure_get_int(s, name, &value) && value == i,
            writer + " lost or changed " + name);
  }
}

PreprocessRuntimeMeta preprocess_meta() {
  PreprocessRuntimeMeta meta;
  meta.original_width = 1920;
  meta.original_height = 1080;
  meta.resized_width = meta.scaled_width = 640;
  meta.resized_height = meta.scaled_height = 360;
  meta.pad_top = meta.pad_bottom = 140;
  meta.resize_mode = "letterbox";
  meta.color_in = "nv12";
  meta.color_out = "rgb";
  meta.normalize = true;
  meta.affine_m00 = meta.affine_m11 = meta.affine_scale_x = meta.affine_scale_y = 3.0;
  meta.affine_m12 = meta.affine_offset_y = -420.0;
  return meta;
}

InputOptions input_options() {
  InputOptions opt;
  opt.buffer_name = "validate_in";
  return opt;
}

SampleTimingOverrides timing() {
  SampleTimingOverrides out;
  out.frame_id = 11;
  out.pts_ns = 2000;
  out.dts_ns = 1900;
  out.duration_ns = 33;
  return out;
}

using HeaderTimes = std::array<GstClockTime, 3>;
constexpr HeaderTimes kOriginalTimes{7000, 6800, 77};

HeaderTimes header_times(GstBuffer* b) {
  return {GST_BUFFER_PTS(b), GST_BUFFER_DTS(b), GST_BUFFER_DURATION(b)};
}

void set_header_times(GstBuffer* b, const HeaderTimes& times) {
  GST_BUFFER_PTS(b) = times[0];
  GST_BUFFER_DTS(b) = times[1];
  GST_BUFFER_DURATION(b) = times[2];
}

// One writer, its expected result on a buffer that already carries GstSimaMeta,
// and the fields it must have written.
struct Writer {
  const char* name;
  std::function<bool(GstBuffer*)> write;
  std::function<void(GstBuffer*)> check;
};

std::vector<Writer> writers() {
  return {
      {"sima_meta_structure_for_write(Existing)",
       [](GstBuffer* b) {
         GstStructure* s = sima_meta_structure_for_write(b, SimaMetaWrite::Existing);
         if (s)
           gst_structure_set(s, "buffer-id", G_TYPE_INT64, gint64(42), nullptr);
         return s != nullptr;
       },
       [](GstBuffer* b) { require(int64_field(b, "buffer-id") == 42, "accessor write"); }},
      {"write_sample_timing_to_gst_buffer",
       [](GstBuffer* b) { return write_sample_timing_to_gst_buffer(b, timing()); },
       [](GstBuffer* b) {
         require(int64_field(b, "sample-frame-id") == 11 &&
                     uint64_field(b, "sample-pts-ns") == 2000 &&
                     uint64_field(b, "sample-dts-ns") == 1900 &&
                     uint64_field(b, "sample-duration-ns") == 33 &&
                     uint64_field(b, "timestamp") == 2000,
                 "timing writer fields");
       }},
      {"update_simaai_meta_fields",
       [](GstBuffer* b) {
         return update_simaai_meta_fields(b, 12, 13, 14, std::string("cam1"),
                                          std::string("model_out"), uint64_t{3000},
                                          std::string("model_stage"), 1);
       },
       [](GstBuffer* b) {
         require(int64_field(b, "frame-id") == 12 && int64_field(b, "input-seq") == 13 &&
                     int64_field(b, "orig-input-seq") == 14 &&
                     string_field(b, "stream-id") == "cam1" &&
                     string_field(b, "orig-stream-id") == "cam1" &&
                     string_field(b, "buffer-name") == "model_out" &&
                     string_field(b, "origin_stage_id") == "model_stage" &&
                     uint64_field(b, "timestamp") == 3000,
                 "update_simaai_meta_fields fields");
       }},
      {"ensure_sima_meta_fields",
       [](GstBuffer* b) {
         Sample bundle;
         bundle.frame_id = 0;
         bundle.input_seq = 12;
         bundle.stream_id = "cam2";
         Sample field;
         field.input_seq = 16;
         field.orig_input_seq = 0;
         return ensure_sima_meta_fields(b, bundle, &field, "boxes") != nullptr;
       },
       [](GstBuffer* b) {
         require(int64_field(b, "frame-id") == 0 && int64_field(b, "input-seq") == 12 &&
                     int64_field(b, "orig-input-seq") == 0 &&
                     string_field(b, "stream-id") == "cam2" &&
                     string_field(b, "orig-stream-id") == "cam2" &&
                     string_field(b, "buffer-name") == "boxes" &&
                     string_field(b, "origin_stage_id") == "boxes" &&
                     int64_field(b, "buffer-id") == 0 && int64_field(b, "buffer-offset") == 32 &&
                     uint64_field(b, "timestamp") == 1000,
                 "bundle field identity or physical defaults");
       }},
      {"write_simaai_preprocess_meta",
       [](GstBuffer* b) { return write_simaai_preprocess_meta(b, preprocess_meta()); },
       [](GstBuffer* b) {
         const auto read = read_simaai_preprocess_meta(b);
         const auto want = preprocess_meta();
         require(read && read->original_width == 1920 && read->original_height == 1080 &&
                     read->scaled_height == 360 && read->pad_top == 140 &&
                     read->resize_mode == "letterbox" && read->color_in == "nv12" &&
                     read->normalize && read->affine_m00 == want.affine_m00 &&
                     read->affine_offset_y == want.affine_offset_y,
                 "preprocess writer fields");
       }},
      {"merge_simaai_preprocess_axis_perm",
       [](GstBuffer* b) { return merge_simaai_preprocess_axis_perm(b, {0, 2, 3, 1}); },
       [](GstBuffer* b) {
         auto* meta = gst_buffer_get_custom_meta(b, "GstSimaMeta");
         require(gst_structure_has_field(gst_custom_meta_get_structure(meta), "preproc_axis_perm"),
                 "axis perm field");
       }},
      {"maybe_add_simaai_meta",
       [](GstBuffer* b) { return maybe_add_simaai_meta(b, 15, input_options()); },
       [](GstBuffer* b) {
         require(int64_field(b, "frame-id") == 15 && int64_field(b, "orig-input-seq") == 15 &&
                     string_field(b, "buffer-name") == "validate_in" &&
                     string_field(b, "stream-id") == "0",
                 "maybe_add_simaai_meta fields");
       }},
  };
}

guint meta_count(GstBuffer* buffer) {
  guint count = 0;
  gpointer state = nullptr;
  while (gst_buffer_iterate_meta(buffer, &state))
    ++count;
  return count;
}

Sample tensor_field(GstBuffer* buffer) {
  g_autoptr(GstSample) sample = gst_sample_new(buffer, nullptr, nullptr, nullptr);
  Tensor tensor;
  tensor.dtype = TensorDType::UInt8;
  tensor.shape = {4, 4};
  tensor.storage = pipeline_internal::make_gst_sample_storage(sample);
  return sample_from_tensors({tensor});
}

// Before registration nothing is found or added; the accessor must not cache
// that answer, so the same calls succeed once GstSimaMeta is registered.
void unregistered_then_registered() {
  require(gst_meta_get_info("GstSimaMeta") == nullptr,
          "GstSimaMeta registered before the test registered it");
  auto buffer = plain_buffer();
  require(sima_meta_find(buffer.get()) == nullptr &&
              sima_meta_structure_for_write(buffer.get(), SimaMetaWrite::AddIfMissing) == nullptr &&
              meta_count(buffer.get()) == 0,
          "unregistered GstSimaMeta was found or added");
  require(!write_sample_timing_to_gst_buffer(buffer.get(), timing()) &&
              header_times(buffer.get()) == HeaderTimes{2000, 1900, 33} &&
              meta_count(buffer.get()) == 0,
          "a writable header must still receive timing before GstSimaMeta is registered");
  const gchar* tags[] = {nullptr};
  require(gst_meta_register_custom("GstSimaSampleMeta", tags, nullptr, nullptr, nullptr),
          "sample list registration");
  auto source = plain_buffer();
  const auto bundle = make_bundle_sample({tensor_field(source.get())});
  const auto refs = GST_MINI_OBJECT_REFCOUNT_VALUE(source.get());
  GLogCounter logs;
  std::string err;
  auto holder = pipeline_internal::make_sample_holder_from_bundle(bundle, &err);
  require(!holder && err == "Sample outer metadata write failed",
          "missing registration must refuse outer identity: " + err);
  require(!pipeline_internal::make_sample_holder_from_bundle(bundle, nullptr) &&
              GST_MINI_OBJECT_REFCOUNT_VALUE(source.get()) == refs && logs.count() == 0,
          "refusal without diagnostics leaked or logged");
  register_sima_meta();
  holder = pipeline_internal::make_sample_holder_from_bundle(bundle, &err);
  require(holder != nullptr, "holder did not recover after registration: " + err);
  GstStructure* s = sima_meta_structure_for_write(buffer.get(), SimaMetaWrite::AddIfMissing);
  require(s != nullptr && sima_meta_find(buffer.get()) != nullptr,
          "registered GstSimaMeta not found after an unregistered lookup");
}

void writable_writes_in_place() {
  for (const int fields : {20, 28, 40}) {
    for (const auto& writer : writers()) {
      auto buffer = sima_meta_buffer(fields);
      const auto before = sima_meta_identity(buffer.get());
      gst_structure_set(before.structure, "buffer-id", G_TYPE_INT64, gint64(77), "buffer-offset",
                        G_TYPE_INT64, gint64(32), nullptr);
      require(gst_buffer_is_writable(buffer.get()), "fixture buffer not writable");
      require(writer.write(buffer.get()), std::string(writer.name) + " refused a writable buffer");
      require(sima_meta_identity(buffer.get()) == before && before.count == 1,
              std::string(writer.name) + " replaced GstSimaMeta instead of editing it in place");
      writer.check(buffer.get());
      require_fillers_kept(buffer.get(), fields, writer.name);
    }
    // attach_simaai_meta_inplace owns the reference; a writable buffer stays the same buffer.
    auto buffer = sima_meta_buffer(fields);
    const auto before = sima_meta_identity(buffer.get());
    InputBufferPoolGuard guard;
    GstBuffer* raw = buffer.release();
    GstBuffer* out = attach_simaai_meta_inplace(raw, input_options(), guard, "test", 16);
    buffer.reset(out);
    require(out == raw && sima_meta_identity(out) == before && int64_field(out, "frame-id") == 16 &&
                string_field(out, "stream-id") == "cam0",
            "attach_simaai_meta_inplace replaced GstSimaMeta");
    require_fillers_kept(out, fields, "attach_simaai_meta_inplace");
  }
}

void shared_buffer_refused() {
  GLogCounter logs;
  for (const auto& writer : writers()) {
    auto buffer = sima_meta_buffer(28);
    set_header_times(buffer.get(), kOriginalTimes);
    GstBufferPtr observer(gst_buffer_ref(buffer.get()), gst_buffer_unref);
    const auto before = sima_meta_identity(buffer.get());
    const auto text = sima_meta_string(buffer.get());
    require(!writer.write(buffer.get()), std::string(writer.name) + " wrote a shared buffer");
    require(header_times(observer.get()) == kOriginalTimes &&
                sima_meta_identity(observer.get()) == before &&
                sima_meta_string(observer.get()) == text,
            std::string(writer.name) + " changed a shared buffer's GstSimaMeta");
    require(write_sample_timing_to_gst_buffer(buffer.get(), {}) &&
                header_times(observer.get()) == kOriginalTimes &&
                sima_meta_string(observer.get()) == text,
            "empty shared timing write must not change the legacy envelope");
  }
  // Without a meta: a shared buffer gets none, a writable one gets one only from adding writers.
  for (const auto& writer : writers()) {
    auto buffer = plain_buffer();
    set_header_times(buffer.get(), kOriginalTimes);
    GstBufferPtr observer(gst_buffer_ref(buffer.get()), gst_buffer_unref);
    require(!writer.write(buffer.get()) && !sima_meta_find(observer.get()) &&
                header_times(observer.get()) == kOriginalTimes,
            std::string(writer.name) + " changed a plain shared buffer");
    require(write_sample_timing_to_gst_buffer(buffer.get(), {}) &&
                header_times(observer.get()) == kOriginalTimes && !sima_meta_find(observer.get()),
            "empty shared timing write must not change the plain envelope");
  }
  require(logs.count() == 0, "a refused write logged GLib warnings or criticals");

  auto existing_only = plain_buffer();
  require(
      !sima_meta_structure_for_write(existing_only.get(), SimaMetaWrite::Existing) &&
          !update_simaai_meta_fields(existing_only.get(), 1, 1, 1, std::nullopt, std::nullopt) &&
          !sima_meta_find(existing_only.get()),
      "an Existing-only write added GstSimaMeta");
  auto adding = plain_buffer();
  require(write_sample_timing_to_gst_buffer(adding.get(), timing()) &&
              sima_meta_identity(adding.get()).count == 1 &&
              int64_field(adding.get(), "sample-frame-id") == 11,
          "the timing writer did not add GstSimaMeta to a writable buffer");
  SampleTimingOverrides frame_only;
  frame_only.frame_id = 144;
  {
    GstBufferPtr observer(gst_buffer_ref(adding.get()), gst_buffer_unref);
    const auto text = sima_meta_string(observer.get());
    require(!write_sample_timing_to_gst_buffer(adding.get(), frame_only) &&
                sima_meta_string(observer.get()) == text,
            "shared frame-only write must be refused");
  }
  require(write_sample_timing_to_gst_buffer(adding.get(), {}) &&
              header_times(adding.get()) == HeaderTimes{2000, 1900, 33},
          "empty writable timing write must preserve transport headers");
  gboolean valid = TRUE;
  require(gst_structure_get_boolean(sima_meta_identity(adding.get()).structure, "sample-pts-valid",
                                    &valid) &&
              !valid,
          "empty writable timing write must clear legacy validity");
  require(!write_sample_timing_to_gst_buffer(nullptr, {}), "null is not an empty timing target");
}

void copy_is_independent() {
  auto original = sima_meta_buffer(28);
  const auto text = sima_meta_string(original.get());
  GstBufferPtr copy(gst_buffer_copy(original.get()), gst_buffer_unref);
  require(sima_meta_string(copy.get()) == text, "copy lost GstSimaMeta fields");
  require(update_simaai_meta_fields(copy.get(), 99, 99, 99, std::string("copy"), std::nullopt),
          "writable copy refused");
  require(sima_meta_string(original.get()) == text && int64_field(copy.get(), "frame-id") == 99 &&
              sima_meta_identity(copy.get()).structure !=
                  sima_meta_identity(original.get()).structure,
          "copy shares its GstSimaMeta structure with the original");
}

void bundle_holder_identity() {
  GLogCounter logs;
  auto original = sima_meta_buffer(20);
  set_header_times(original.get(), kOriginalTimes);
  require(gst_internal::write_attributes(original.get(), {{"old", "value"}}), "seed attributes");
  const auto before = sima_meta_identity(original.get());
  const auto text = sima_meta_string(original.get());
  auto fresh = plain_buffer();
  auto bundle = make_bundle_sample({tensor_field(original.get()), tensor_field(fresh.get())});
  bundle.frame_id = 21;
  bundle.stream_id = "cam3";
  bundle.attributes = {{"scope", "outer"}};
  bundle.fields[0].segment_name = "boxes";
  bundle.fields[0].stream_label = "label";
  bundle.fields[0].input_seq = 0;
  bundle.fields[1].stream_label = "scores";
  bundle.fields[1].input_seq = 9;
  bundle.fields[1].orig_input_seq = 8;
  bundle.fields[1].attributes = {{"scope", "inner"}};
  const auto refs = GST_MINI_OBJECT_REFCOUNT_VALUE(original.get());
  std::string err;
  for (bool zero_copy : {true, false}) {
    auto holder = pipeline_internal::make_sample_holder_from_bundle(bundle, &err, zero_copy);
    require(holder != nullptr, "bundle holder: " + err);
    auto* outer = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
    auto* meta = gst_buffer_get_custom_meta(outer, "GstSimaSampleMeta");
    const auto* list =
        meta ? gst_structure_get_value(gst_custom_meta_get_structure(meta), "fields") : nullptr;
    require(list && GST_VALUE_HOLDS_LIST(list) && gst_value_list_get_size(list) == 2,
            "bundle list");
    auto child = [&](guint index) {
      const auto* entry = gst_value_get_structure(gst_value_list_get_value(list, index));
      const auto* value = gst_structure_get_value(entry, "buffer");
      require(value && GST_VALUE_HOLDS_BUFFER(value), "missing child buffer");
      return gst_value_get_buffer(value);
    };
    auto* first = child(0);
    auto* second = child(1);
    auto check = [&](GstBuffer* b, const Sample& sample, const char* name, gint64 seq,
                     gint64 orig) {
      gst_internal::GstSampleAttributes attrs;
      gst_internal::read_attributes(b, &attrs);
      require(sima_meta_identity(b).count == 1 && int64_field(b, "frame-id") == 21 &&
                  string_field(b, "stream-id") == "cam3" &&
                  string_field(b, "buffer-name") == name && int64_field(b, "input-seq") == seq &&
                  int64_field(b, "orig-input-seq") == orig && attrs == sample.attributes,
              std::string("identity or attributes: ") + name);
    };
    check(outer, bundle, "bundle", 21, 21);
    check(first, bundle.fields[0], "boxes", 0, 0);
    check(second, bundle.fields[1], "scores", 9, 8);
    require(!gst_structure_has_field(sima_meta_identity(second).structure, "origin_stage_id"),
            "invented origin on fresh field");
    require(first != original.get() && sima_meta_identity(original.get()) == before &&
                sima_meta_string(original.get()) == text && !sima_meta_find(fresh.get()),
            "bundle changed its inputs");
    if (zero_copy) {
      auto* memory = gst_buffer_peek_memory(original.get(), 0);
      require(string_field(first, "origin_stage_id") == "boxes" &&
                  header_times(first) == kOriginalTimes &&
                  gst_buffer_peek_memory(first, 0) == memory &&
                  gst_buffer_peek_memory(outer, 0) == memory &&
                  gst_buffer_get_n_meta(outer, GST_PARENT_BUFFER_META_API_TYPE) == 2,
              "bundle lost field origin, timestamps, memory or parents");
    }
  }
  {
    auto tensor_set = bundle.fields[0];
    tensor_set.frame_id = 42;
    auto holder = pipeline_internal::make_sample_holder_from_bundle(tensor_set, &err);
    require(holder != nullptr, "tensor-set holder: " + err);
    auto* outer = gst_sample_get_buffer(static_cast<GstSample*>(holder.get()));
    auto* parent = gst_buffer_get_parent_buffer_meta(outer);
    require(parent && parent->buffer == original.get() &&
                gst_buffer_peek_memory(outer, 0) == gst_buffer_peek_memory(original.get(), 0) &&
                string_field(outer, "buffer-name") == "bundle" &&
                int64_field(outer, "frame-id") == 42 && sima_meta_string(original.get()) == text,
            "tensor set lost parent, memory or outer identity");
  }
  require(GST_MINI_OBJECT_REFCOUNT_VALUE(original.get()) == refs && logs.count() == 0,
          "bundle leaked references or logged warnings");
}

void bundle_defaults() {
  require(!ensure_sima_meta_fields(nullptr, {}, nullptr, "bundle"), "null identity target");
  auto buffer = plain_buffer();
  auto* b = buffer.get();
  Sample field;
  field.stream_id = "ignored";
  auto* s = ensure_sima_meta_fields(b, {}, &field, "field");
  require(s && s == sima_meta_identity(b).structure &&
              !gst_structure_has_field(s, "origin_stage_id"),
          "fresh field should have no origin");
  const auto frame = int64_field(b, "frame-id");
  require(frame >= 0 && int64_field(b, "input-seq") == frame &&
              int64_field(b, "orig-input-seq") == frame && string_field(b, "stream-id") == "0" &&
              string_field(b, "orig-stream-id") == "0" &&
              string_field(b, "buffer-name") == "field" && int64_field(b, "buffer-id") == 0 &&
              int64_field(b, "buffer-offset") == 0 && uint64_field(b, "timestamp") == 0,
          "missing bundle defaults");

  gst_structure_set(s, "stream-id", G_TYPE_STRING, "kept", "input-seq", G_TYPE_INT64, gint64(5),
                    "orig-input-seq", G_TYPE_INT64, gint64(3), "origin_stage_id", G_TYPE_STRING,
                    "source", "origin_output_slot", G_TYPE_INT, 4, nullptr);
  gst_structure_remove_field(s, "orig-stream-id");
  int slot = -1;
  require(ensure_sima_meta_fields(b, {}, nullptr, "bundle") == s &&
              int64_field(b, "frame-id") == frame && int64_field(b, "input-seq") == 5 &&
              int64_field(b, "orig-input-seq") == 3 &&
              string_field(b, "orig-stream-id") == "kept" &&
              string_field(b, "origin_stage_id") == "source" &&
              gst_structure_get_int(s, "origin_output_slot", &slot) && slot == 4,
          "outer write changed existing identity");
  Sample bundle;
  bundle.orig_input_seq = 0;
  field.input_seq = 8;
  field.orig_input_seq = 6;
  require(ensure_sima_meta_fields(b, bundle, &field, "field") == s &&
              int64_field(b, "input-seq") == 8 && int64_field(b, "orig-input-seq") == 0 &&
              gst_structure_get_int(s, "origin_output_slot", &slot) && slot == 4,
          "field write ignored original sequence override or changed output slot");
}

// Legacy writers materialise the compact frame header first.
void compact_header_path() {
  using namespace simaai::gst;
  std::string error;
  auto make = [&] {
    auto buffer = plain_buffer();
    attach_compact_frame_carrier(buffer.get());
    TensorBufferFrameMetadata frame;
    frame.frame_id = 987;
    frame.stream_id = "cam0";
    require(tensor_buffer_attach_frame_metadata(buffer.get(), std::move(frame), &error), error);
    return buffer;
  };
  auto writable = make();
  require(write_sample_timing_to_gst_buffer(writable.get(), timing()), "compact timing write");
  require(!tensor_buffer_frame_metadata(writable.get(), &error) && error.empty(),
          "legacy writer left a compact dynamic authority");
  require(int64_field(writable.get(), "frame-id") == 987 &&
              int64_field(writable.get(), "sample-frame-id") == 11 &&
              sima_meta_identity(writable.get()).count == 1,
          "materialised GstSimaMeta lost the compact frame facts");

  GLogCounter logs;
  Sample field;
  field.frame_id = 999;
  auto compact = make();
  auto* s = ensure_sima_meta_fields(compact.get(), {}, &field, "field");
  require(s && !tensor_buffer_frame_metadata(compact.get(), &error) && error.empty() &&
              sima_meta_identity(compact.get()).count == 1 &&
              int64_field(compact.get(), "frame-id") == 987 &&
              string_field(compact.get(), "stream-id") == "cam0" &&
              !gst_structure_has_field(s, "origin_stage_id"),
          "compact field identity");

  auto mixed = make();
  require(gst_buffer_add_custom_meta(mixed.get(), "GstSimaMeta"), "mixed frame fixture");
  const auto before = sima_meta_identity(mixed.get());
  const auto text = sima_meta_string(mixed.get());
  std::string detail;
  try {
    (void)ensure_sima_meta_fields(mixed.get(), {}, &field, "field");
  } catch (const std::runtime_error& e) {
    detail = e.what();
  }
  require(!detail.empty() && sima_meta_identity(mixed.get()) == before &&
              sima_meta_string(mixed.get()) == text,
          "mixed frame accepted or changed");

  auto malformed = tensor_field(mixed.get());
  const auto refs = GST_MINI_OBJECT_REFCOUNT_VALUE(mixed.get());
  require(!ensure_sima_meta_fields(mixed.get(), {}, &field, "field"),
          "a shared buffer must be refused before compact validation");
  auto holder = pipeline_internal::make_sample_holder_from_bundle(malformed, &error);
  require(!holder && error.find(detail) != std::string::npos &&
              !pipeline_internal::make_sample_holder_from_bundle(malformed, nullptr) &&
              GST_MINI_OBJECT_REFCOUNT_VALUE(mixed.get()) == refs,
          "mixed outer: " + error);
  error.clear();
  auto bundle = make_bundle_sample({tensor_field(writable.get()), malformed});
  holder = pipeline_internal::make_sample_holder_from_bundle(bundle, &error);
  require(!holder && error.starts_with("Sample field assembly failed: ") &&
              error.find(detail) != std::string::npos,
          "mixed second field: " + error);
  error.clear();

  auto shared = make();
  set_header_times(shared.get(), kOriginalTimes);
  GstBufferPtr observer(gst_buffer_ref(shared.get()), gst_buffer_unref);
  require(!ensure_sima_meta_fields(shared.get(), {}, &field, "field") && logs.count() == 0 &&
              !write_sample_timing_to_gst_buffer(shared.get(), timing()) &&
              write_sample_timing_to_gst_buffer(shared.get(), {}) &&
              !sima_meta_find(observer.get()),
          "legacy writer materialised or mishandled a shared compact buffer");
  const auto* kept = tensor_buffer_frame_metadata(shared.get(), &error);
  require(kept && error.empty() && kept->frame_id == 987 && kept->stream_id == "cam0" &&
              header_times(observer.get()) == kOriginalTimes,
          "shared compact header or transport timestamps changed");
}

struct ProbeBuffer {
  explicit ProbeBuffer(GstBuffer* value) {
    info.type = GST_PAD_PROBE_TYPE_BUFFER;
    info.data = value;
  }
  ProbeBuffer(const ProbeBuffer&) = delete;
  ProbeBuffer& operator=(const ProbeBuffer&) = delete;
  ~ProbeBuffer() {
    if (auto* buffer = get())
      gst_buffer_unref(buffer);
  }
  GstBuffer* get() const {
    return GST_PAD_PROBE_INFO_BUFFER(&info);
  }
  GstPadProbeInfo info{};
};

void source_probe_keeps_structure() {
  using namespace simaai::neat::graph_build_internal;
  SourceSimaMetaProbeCtx ctx;
  ctx.buffer_name = "synthetic-source";
  GLogCounter logs;
  for (const int fields : {20, 28, 40}) {
    // The first real timing write installs eight fields.
    auto buffer = sima_meta_buffer(fields - 8);
    set_header_times(buffer.get(), kOriginalTimes);
    auto* original = buffer.get();
    const auto before = sima_meta_identity(original);
    ProbeBuffer slot(buffer.release());
    require(source_sima_meta_probe_cb(nullptr, &slot.info, &ctx) == GST_PAD_PROBE_OK,
            "source prime failed");
    require(sima_meta_identity(slot.get()) == before &&
                gst_structure_n_fields(before.structure) == fields,
            "source prime did not meet the steady field/identity contract");
    for (int i = 0; i < 1000; ++i) {
      require(source_sima_meta_probe_cb(nullptr, &slot.info, &ctx) == GST_PAD_PROBE_OK &&
                  slot.get() == original && sima_meta_identity(slot.get()) == before,
              "production source probe replaced the writable envelope or its GstSimaMeta");
    }
    require(gst_structure_n_fields(before.structure) == fields &&
                int64_field(original, "sample-frame-id") >= 0 &&
                int64_field(original, "frame-id") == 7 &&
                string_field(original, "stream-id") == "cam0" &&
                header_times(original) == kOriginalTimes,
            "source probe lost the existing frame/stream policy or timing");
    require_fillers_kept(original, fields - 8, "production source probe");
  }
  require(logs.count() == 0, "source probe emitted a GLib warning or critical");
}

void shared_source_probe_keeps_observer() {
  using namespace simaai::neat::graph_build_internal;
  SourceSimaMetaProbeCtx ctx;
  ctx.buffer_name = "synthetic-source";
  ctx.opt.width = 16;
  ctx.opt.height = 8;
  PreprocessMetaTemplate tmpl;
  tmpl.enabled = true;
  tmpl.target_width = tmpl.scaled_width = 8;
  tmpl.target_height = tmpl.scaled_height = 4;
  tmpl.resize_mode = "stretch";
  ctx.opt.preprocess_meta = tmpl;

  GLogCounter logs;
  for (const bool existing : {false, true}) {
    bool released = false;
    auto observer = existing ? sima_meta_buffer(28) : plain_buffer();
    auto* held = observer.get();
    gst_mini_object_weak_ref(
        GST_MINI_OBJECT_CAST(held),
        +[](gpointer data, GstMiniObject*) { *static_cast<bool*>(data) = true; }, &released);
    set_header_times(held, kOriginalTimes);
    const auto held_identity = sima_meta_identity(held);
    const auto held_meta = sima_meta_string(held);
    ProbeBuffer slot(gst_buffer_ref(held));
    require(source_sima_meta_probe_cb(nullptr, &slot.info, &ctx) == GST_PAD_PROBE_OK,
            "source probe failed to publish a writable replacement");
    auto* output = slot.get();
    require(output && output != held && gst_buffer_is_writable(output) && !released &&
                GST_MINI_OBJECT_REFCOUNT_VALUE(held) == 1 &&
                gst_buffer_peek_memory(output, 0) == gst_buffer_peek_memory(held, 0),
            "source probe failed to consume only the slot reference or copied the payload");
    require(sima_meta_identity(held) == held_identity && sima_meta_string(held) == held_meta &&
                header_times(held) == kOriginalTimes && !has_simaai_preprocess_meta(held),
            "source probe mutated the retained observer");
    const auto out_meta = read_simaai_preprocess_meta(output);
    require(out_meta && out_meta->original_width == 16 && out_meta->original_height == 8 &&
                out_meta->scaled_width == 8 && out_meta->scaled_height == 4 &&
                header_times(output) == kOriginalTimes,
            "source probe lost the ingress template or header values");
    const auto* structure = sima_meta_identity(output).structure;
    if (existing) {
      require(int64_field(output, "frame-id") == 7 && string_field(output, "stream-id") == "cam0",
              "shared source replaced an existing identity");
      require_fillers_kept(output, 28, "shared source probe");
    } else {
      require(structure && !gst_structure_has_field(structure, "stream-id") &&
                  int64_field(output, "frame-id") == int64_field(output, "sample-frame-id") &&
                  string_field(output, "buffer-name") == ctx.buffer_name,
              "first source stamp synthesized stream identity or lost frame/buffer identity");
    }
    observer.reset();
    require(released, "source probe leaked the consumed envelope");
  }
  require(logs.count() == 0, "shared source probe emitted a GLib warning or critical");
}

void fused_timing_probe_keeps_observer() {
  GLogCounter logs;
  for (const bool match_by_pts : {true, false}) {
    bool released = false;
    auto au_buffer = plain_buffer();
    set_header_times(au_buffer.get(), {2000, 1900, 33});
    ProbeBuffer input(au_buffer.release());
    auto unmatched = sima_meta_buffer(20);
    set_header_times(unmatched.get(), kOriginalTimes);
    const auto unmatched_meta = sima_meta_string(unmatched.get());
    ProbeBuffer miss(gst_buffer_ref(unmatched.get()));

    auto observer = sima_meta_buffer(28);
    const HeaderTimes observed_times =
        match_by_pts ? HeaderTimes{2000, 1700, 77} : HeaderTimes{2800, 1900, 77};
    set_header_times(observer.get(), observed_times);
    const auto original_meta = sima_meta_string(observer.get());
    gst_mini_object_weak_ref(
        GST_MINI_OBJECT_CAST(observer.get()),
        +[](gpointer data, GstMiniObject*) { *static_cast<bool*>(data) = true; }, &released);
    ProbeBuffer match(gst_buffer_ref(observer.get()));
    const std::array<GstPadProbeInfo*, 2> outputs{&miss.info, &match.info};
    require(session_test::run_fused_decoder_timing_probes_for_test(&input.info, outputs) ==
                GST_PAD_PROBE_OK,
            "fused timing probe failed");
    require(miss.get() == unmatched.get() && header_times(miss.get()) == kOriginalTimes &&
                sima_meta_string(miss.get()) == unmatched_meta,
            "unmatched fused output must not be replaced or modified");
    auto* stamped = match.get();
    require(stamped && stamped != observer.get() &&
                header_times(stamped) == HeaderTimes{2000, 1900, 33} &&
                gst_buffer_peek_memory(stamped, 0) == gst_buffer_peek_memory(observer.get(), 0) &&
                uint64_field(stamped, "sample-dts-ns") == 1900 &&
                uint64_field(stamped, "sample-duration-ns") == 33,
            "matched fused output lost timing or copied payload");
    require(header_times(observer.get()) == observed_times &&
                sima_meta_string(observer.get()) == original_meta && !released &&
                GST_MINI_OBJECT_REFCOUNT_VALUE(observer.get()) == 1,
            "fused timing probe changed or leaked the retained original");
    observer.reset();
    require(released, "fused timing probe leaked the consumed reference");
  }
  require(logs.count() == 0, "fused timing probe emitted a GLib warning or critical");
}

// GraphOptions::verbose.inputstream switches the metadata dump per graph: every lease change is
// seen at once by the per-frame helper and by a fresh source probe.
void meta_debug_follows_verbose_leases() {
  using namespace simaai::neat::graph_build_internal;
  using pipeline_internal::ux::acquire_runtime_verbosity;
  VerboseOptions verbose = VerboseOptions::production();
  verbose.inputstream = true;
  const VerboseOptions quiet = VerboseOptions::quiet();

  const auto source_probe_logs = [] {
    SourceSimaMetaProbeCtx ctx;
    ctx.buffer_name = "synthetic-source";
    ProbeBuffer slot(sima_meta_buffer(20).release());
    require(source_sima_meta_probe_cb(nullptr, &slot.info, &ctx) == GST_PAD_PROBE_OK,
            "source probe failed");
    return ctx.logged.load();
  };
  const auto expect = [&](bool on, const std::string& when) {
    require(pipeline_internal::inputstream_meta_debug_enabled() == on,
            std::string("metadata dump helper is ") + (on ? "off" : "on") + " " + when);
    require(source_probe_logs() == on,
            std::string("fresh source probe dump is ") + (on ? "off" : "on") + " " + when);
  };

  {
    const auto lease = acquire_runtime_verbosity(quiet);
    expect(false, "under one quiet lease");
  }
  {
    const auto lease = acquire_runtime_verbosity(verbose);
    expect(true, "under one verbose lease");
  }
  expect(false, "after the only verbose lease was released");

  auto quiet_lease = acquire_runtime_verbosity(quiet);
  auto verbose_lease = acquire_runtime_verbosity(verbose);
  expect(true, "with a quiet and a verbose lease");
  verbose_lease.reset();
  expect(false, "after the verbose lease left the quiet one");
  verbose_lease = acquire_runtime_verbosity(verbose);
  quiet_lease.reset();
  expect(true, "after the quiet lease left the verbose one");
  verbose_lease.reset();
  expect(false, "after the last lease was released");
}

} // namespace

RUN_TEST("unit_sima_meta_in_place_test", ([] {
           // Process-static debug flags read these before any case runs; every reader treats
           // an empty value as unset.
           const sima_test::ScopedEnvVar meta_debug_env[] = {
               {"SIMA_INPUTSTREAM_META_DEBUG", ""}, {"SIMA_SOURCE_META_DEBUG", ""},
               {"SIMA_DEBUG_PROFILE", ""},          {"SIMA_DEBUG_LEVEL", ""},
               {"SIMA_NEAT_VERBOSE_LEVEL", ""},     {"SIMA_NEAT_VERBOSE_TOPICS", ""}};
           // This test must see unregistered metadata before it registers it explicitly.
           require(g_setenv("GST_PLUGIN_PATH", "", TRUE) &&
                       g_setenv("GST_PLUGIN_PATH_1_0", "", TRUE) &&
                       g_setenv("GST_PLUGIN_SYSTEM_PATH", "", TRUE) &&
                       g_setenv("GST_PLUGIN_SYSTEM_PATH_1_0", "", TRUE),
                   "could not isolate metadata-only GStreamer plugin discovery");
           gst_init(nullptr, nullptr);
           unregistered_then_registered();
           shared_buffer_refused();
           writable_writes_in_place();
           copy_is_independent();
           bundle_holder_identity();
           bundle_defaults();
           compact_header_path();
           source_probe_keeps_structure();
           shared_source_probe_keeps_observer();
           fused_timing_probe_keeps_observer();
           meta_debug_follows_verbose_leases();
         }));
