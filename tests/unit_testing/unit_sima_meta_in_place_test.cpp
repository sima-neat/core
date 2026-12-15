// GstSimaMeta writers edit the meta in place (issue #1867): a GstCustomMeta
// structure is writable exactly when its buffer is, so a write to a writable
// buffer keeps the same meta, structure and sequence number; a shared buffer is
// refused without GLib criticals; a buffer copy owns an independent structure.
#include "nodes/io/Input.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "support/CompactFrameFixture.h"
#include "support/SimaMetaFixture.h"
#include "test_main.h"

#include <gstsimaaitensorbuffer_meta.h>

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
  meta.affine_offset_y = -420.0;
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
           gst_structure_set(s, "buffer-id", G_TYPE_INT64, gint64(0), nullptr);
         return s != nullptr;
       },
       [](GstBuffer* b) { require(int64_field(b, "buffer-id") == 0, "accessor write"); }},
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
  register_sima_meta();
  GstStructure* s = sima_meta_structure_for_write(buffer.get(), SimaMetaWrite::AddIfMissing);
  require(s != nullptr && sima_meta_find(buffer.get()) != nullptr,
          "registered GstSimaMeta not found after an unregistered lookup");
}

void writable_writes_in_place() {
  for (const int fields : {20, 28, 40}) {
    for (const auto& writer : writers()) {
      auto buffer = sima_meta_buffer(fields);
      const auto before = sima_meta_identity(buffer.get());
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
    gst_buffer_ref(buffer.get());
    const auto before = sima_meta_identity(buffer.get());
    const auto text = sima_meta_string(buffer.get());
    require(!writer.write(buffer.get()), std::string(writer.name) + " wrote a shared buffer");
    require(sima_meta_identity(buffer.get()) == before && sima_meta_string(buffer.get()) == text,
            std::string(writer.name) + " changed a shared buffer's GstSimaMeta");
    gst_buffer_unref(buffer.get());
  }
  // Without a meta: a shared buffer gets none, a writable one gets one only from adding writers.
  for (const auto& writer : writers()) {
    auto buffer = plain_buffer();
    gst_buffer_ref(buffer.get());
    require(!writer.write(buffer.get()) && !sima_meta_find(buffer.get()),
            std::string(writer.name) + " added GstSimaMeta to a shared buffer");
    gst_buffer_unref(buffer.get());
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

// Legacy writers materialise the compact frame header first, unchanged by #1867.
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

  auto shared = make();
  gst_buffer_ref(shared.get());
  require(!write_sample_timing_to_gst_buffer(shared.get(), timing()) &&
              !sima_meta_find(shared.get()),
          "legacy writer materialised a shared compact buffer");
  const auto* kept = tensor_buffer_frame_metadata(shared.get(), &error);
  require(kept && kept->frame_id == 987, "shared compact header changed");
  gst_buffer_unref(shared.get());
}

// The source probe's per-buffer writes on a Preproc/Model/BoxDecode output that
// already carries GstSimaMeta: structural proof that no write rebuilds the meta.
void probe_sequence_is_structural() {
  for (const int fields : {20, 28, 40}) {
    auto buffer = sima_meta_buffer(fields);
    const auto before = sima_meta_identity(buffer.get());
    for (int i = 0; i < 1000; ++i) {
      GstStructure* s = sima_meta_structure_for_write(buffer.get(), SimaMetaWrite::Existing);
      require(s == before.structure, "probe accessor returned another structure");
      gst_structure_set(s, "buffer-id", G_TYPE_INT64, gint64(0), nullptr);
      SampleTimingOverrides t;
      t.frame_id = i;
      t.pts_ns = static_cast<uint64_t>(i) * 33;
      require(write_sample_timing_to_gst_buffer(buffer.get(), t), "probe timing write");
      require(!has_simaai_preprocess_meta(buffer.get()), "probe preprocess read");
      require(sima_meta_identity(buffer.get()) == before,
              "probe sequence replaced GstSimaMeta at iteration " + std::to_string(i));
    }
    require(int64_field(buffer.get(), "sample-frame-id") == 999, "probe sequence last write");
  }
}

} // namespace

RUN_TEST("unit_sima_meta_in_place_test", ([] {
           gst_init(nullptr, nullptr);
           unregistered_then_registered();
           writable_writes_in_place();
           shared_buffer_refused();
           copy_is_independent();
           compact_header_path();
           probe_sequence_is_structural();
         }));
