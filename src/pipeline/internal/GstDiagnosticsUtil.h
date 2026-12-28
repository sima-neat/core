// include/pipeline/internal/GstDiagnosticsUtil.h
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/Diagnostics.h" // provides simaai::neat::pipeline_internal::DiagCtx
#include "pipeline/internal/InputStreamTeardownPolicy.h"
#include "pipeline/GraphReport.h"

#include <gst/gst.h>
#include <gst/video/video.h>

#include <memory>
#include <optional>
#include <string>

namespace simaai::neat::pipeline_internal {

struct SampleHolder {
  GstSample* sample = nullptr;
  GstVideoInfo vinfo{};
  GstVideoFrame frame{};
  bool mapped = false;

  explicit SampleHolder(GstSample* s) : sample(s) {}
  ~SampleHolder() {
    if (mapped)
      gst_video_frame_unmap(&frame);
    if (sample)
      gst_sample_unref(sample);
  }

  SampleHolder(const SampleHolder&) = delete;
  SampleHolder& operator=(const SampleHolder&) = delete;
};

bool map_video_frame_read(SampleHolder& h, std::string& err);

// -----------------------------
// GStreamer stringify helpers
// -----------------------------
std::string gst_caps_to_string_safe(GstCaps* caps);

// Optional convenience for caps formatting
std::string caps_features_string(GstCaps* caps);

// -----------------------------
// DOT dump helper
// -----------------------------
void maybe_dump_dot(GstElement* pipeline, const std::string& tag);

// -----------------------------
// Diagnostics helpers
// -----------------------------
std::string boundary_summary(const std::shared_ptr<DiagCtx>& diag);
std::string stage_timing_summary(const std::shared_ptr<DiagCtx>& diag);
std::string element_timing_summary(const std::shared_ptr<DiagCtx>& diag);
std::string element_flow_summary(const std::shared_ptr<DiagCtx>& diag);

void drain_bus(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag,
               const char* where = nullptr, bool* eos_seen = nullptr);

void throw_if_bus_error(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag,
                        const char* where);

// Decoder pool shortfall (#1562): a probe records each neatdecoder's first output frame, and
// throw_if_bus_error() checks whether a decoder's recorded shortfall became a stall.
void note_decoder_output(GstElement* decoder);
// Call with each delivered sample, so a decoder that stalls behind a delivering stream is still
// reported. Checks at most once per 200 ms and releases `sample` when it throws.
void throw_if_decoder_pool_stalled_on_delivery(GstElement* pipeline,
                                               const std::shared_ptr<DiagCtx>& diag,
                                               const char* where, GstSample* sample);

// Sees the ERROR messages posted on a pipeline's bus and leaves every message on the bus, for
// pipelines whose bus the application may read too (a pop would take its ERROR or discard EOS).
class BusErrorObserver {
public:
  // Attach before PLAYING; a message posted earlier is not seen. Null when there is no bus.
  static std::shared_ptr<BusErrorObserver> attach(GstElement* pipeline);
  ~BusErrorObserver();
  BusErrorObserver(const BusErrorObserver&) = delete;
  BusErrorObserver& operator=(const BusErrorObserver&) = delete;

  // Throws the errors seen since the last call, or a stalled decoder pool, as throw_if_bus_error()
  // would. Takes no pipeline or teardown lock, so it is safe while the stream is stopping.
  void throw_if_error(const std::shared_ptr<DiagCtx>& diag, const char* where);
  // Stops recording and drops what was not reported. Call it when the last reader ends.
  void close();

private:
  struct Seen;
  BusErrorObserver() = default;

  GstBus* bus_ = nullptr;
  gulong handler_ = 0;
  std::shared_ptr<Seen> seen_;
};

// -----------------------------
// Appsink polling helper
// Returns a GstSample* that the caller must gst_sample_unref().
// -----------------------------
std::optional<GstSample*> try_pull_sample_sliced(GstElement* pipeline, GstElement* appsink,
                                                 int timeout_ms,
                                                 const std::shared_ptr<DiagCtx>& diag,
                                                 const char* where, bool* eos_seen = nullptr);

// -----------------------------
// Teardown helper (best-effort, avoids deadlocks)
// SIMA_GST_TEARDOWN_TIMEOUT_MS: base wait for NULL (ms); synchronous RTSP
// pipelines add their effective per-source TEARDOWN waits, capped at 30s
// SIMA_GST_TEARDOWN_ASYNC: skip wait, defer to reaper
// SIMA_GST_TEARDOWN_REAPER_MS: retry interval (ms)
// SIMA_GST_TEARDOWN_DEFER_NO_FLUSH: defer eligible no-flush teardowns to reaper;
// ignored for InputStreamTeardownPolicy::MustReachNull
// -----------------------------
void stop_and_unref(GstElement*& e);
// Skip flush events during teardown (avoid gst_element_send_event deadlocks).
void stop_and_unref_no_flush(
    GstElement*& e, InputStreamTeardownPolicy policy = InputStreamTeardownPolicy::Deferred);

// Internal observability/test hook for the bounded synchronous live-source
// teardown policy. Adds each rtspsrc's effective TEARDOWN wait to the supplied
// base timeout, plus a bounded scheduler margin.
int effective_synchronous_teardown_timeout_ms(GstElement* pipeline, int base_timeout_ms);

} // namespace simaai::neat::pipeline_internal
