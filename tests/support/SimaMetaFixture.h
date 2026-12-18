#pragma once

#include <gstsimaaitensorbuffer_meta.h>
#include <gst/gst.h>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace simaai::neat::test_support {

using GstBufferPtr = std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)>;

// Registers GstSimaMeta the way Core startup does (Scheduler's tensor metadata).
inline void register_sima_meta() {
  simaai::gst::tensor_buffer_register_meta();
  if (!gst_meta_get_info("GstSimaMeta"))
    throw std::runtime_error("tensor_buffer_register_meta did not register GstSimaMeta");
}

inline GstBufferPtr plain_buffer() {
  return GstBufferPtr(gst_buffer_new_allocate(nullptr, 16, nullptr), gst_buffer_unref);
}

// A writable buffer whose GstSimaMeta carries `fields` fields: the source probe's
// stamped set plus integer fillers, as a Preproc/Model/BoxDecode output would.
inline GstBufferPtr sima_meta_buffer(int fields) {
  auto buffer = plain_buffer();
  auto* meta = gst_buffer_add_custom_meta(buffer.get(), "GstSimaMeta");
  if (!meta)
    throw std::runtime_error("GstSimaMeta is not registered");
  GstStructure* s = gst_custom_meta_get_structure(meta);
  gst_structure_set(s, "frame-id", G_TYPE_INT64, gint64(7), "input-seq", G_TYPE_INT64, gint64(7),
                    "orig-input-seq", G_TYPE_INT64, gint64(7), "stream-id", G_TYPE_STRING, "cam0",
                    "orig-stream-id", G_TYPE_STRING, "cam0", "buffer-name", G_TYPE_STRING,
                    "preproc_out", "origin_stage_id", G_TYPE_STRING, "preproc_out",
                    "origin_output_slot", G_TYPE_INT, 0, "buffer-id", G_TYPE_INT64, gint64(0),
                    "buffer-offset", G_TYPE_INT64, gint64(0), "timestamp", G_TYPE_UINT64,
                    guint64(1000), nullptr);
  for (int i = gst_structure_n_fields(s); i < fields; ++i) {
    char name[32];
    std::snprintf(name, sizeof(name), "extra_field_%02d", i);
    gst_structure_set(s, name, G_TYPE_INT, i, nullptr);
  }
  return buffer;
}

inline std::string sima_meta_string(GstBuffer* buffer) {
  auto* meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  if (!meta)
    return "<none>";
  gchar* text = gst_structure_to_string(gst_custom_meta_get_structure(meta));
  std::string out = text ? text : "";
  g_free(text);
  return out;
}

// Identity of a buffer's GstSimaMeta: a remove + add changes the meta, its
// structure and its sequence number.
struct SimaMetaIdentity {
  GstCustomMeta* meta = nullptr;
  GstStructure* structure = nullptr;
  guint64 seqnum = 0;
  guint count = 0;

  bool operator==(const SimaMetaIdentity&) const = default;
};

inline SimaMetaIdentity sima_meta_identity(GstBuffer* buffer) {
  SimaMetaIdentity out;
  out.meta = gst_buffer_get_custom_meta(buffer, "GstSimaMeta");
  if (!out.meta)
    return out;
  out.structure = gst_custom_meta_get_structure(out.meta);
  out.seqnum = gst_meta_get_seqnum(&out.meta->meta);
  out.count = gst_buffer_get_n_meta(buffer, out.meta->meta.info->api);
  return out;
}

// Counts GLib criticals and warnings (a refused write on a shared buffer must not log any).
class GLogCounter {
public:
  GLogCounter() {
    previous_ = g_log_set_default_handler(&GLogCounter::handler, this);
  }
  ~GLogCounter() {
    g_log_set_default_handler(previous_, nullptr);
  }
  GLogCounter(const GLogCounter&) = delete;
  GLogCounter& operator=(const GLogCounter&) = delete;
  int count() const {
    return count_;
  }

private:
  static void handler(const gchar*, GLogLevelFlags level, const gchar* message, gpointer self) {
    if (level & (G_LOG_LEVEL_CRITICAL | G_LOG_LEVEL_WARNING | G_LOG_LEVEL_ERROR)) {
      ++static_cast<GLogCounter*>(self)->count_;
      std::fprintf(stderr, "[glog] %s\n", message ? message : "");
    }
  }
  GLogFunc previous_ = nullptr;
  int count_ = 0;
};

} // namespace simaai::neat::test_support
