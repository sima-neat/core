#include "pipeline/internal/RtspReconnect.h"
// src/pipeline/internal/GstDiagnosticsUtil.cpp
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/GstErrorNormalizer.h"
#include "pipeline/internal/GstTeardownBudget.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/UxLogging.h"

#include "gst/GstBusWatch.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

#include <gst/app/gstappsink.h>
#include <gst/gstdebugutils.h>
#include <glib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace simaai::neat::pipeline_internal {
namespace {
void note_bus_warning(GstElement* pipeline, GstMessage* msg);
} // namespace
namespace {

const char* state_name(GstState s) {
  switch (s) {
  case GST_STATE_VOID_PENDING:
    return "VOID_PENDING";
  case GST_STATE_NULL:
    return "NULL";
  case GST_STATE_READY:
    return "READY";
  case GST_STATE_PAUSED:
    return "PAUSED";
  case GST_STATE_PLAYING:
    return "PLAYING";
  default:
    return "UNKNOWN";
  }
}

void log_appsink_pull_state(GstElement* appsink, GstSample* sample, const char* tag) {
  static const bool enabled = env_bool("SIMA_APPSINK_PULL_DEBUG", false);
  if (!enabled)
    return;
  if (!appsink || !sample)
    return;
  GstBuffer* buf = gst_sample_get_buffer(sample);
  const guint sample_ref = GST_MINI_OBJECT_REFCOUNT_VALUE(sample);
  const guint buf_ref = buf ? GST_MINI_OBJECT_REFCOUNT_VALUE(buf) : 0u;
  const gboolean buf_writable = buf ? gst_buffer_is_writable(buf) : FALSE;
  gboolean mem_readonly = FALSE;
  if (buf && gst_buffer_n_memory(buf) > 0) {
    GstMemory* mem = gst_buffer_peek_memory(buf, 0);
    if (mem) {
      mem_readonly = GST_MEMORY_IS_READONLY(mem);
    }
  }
  const char* pool_type = (buf && buf->pool) ? G_OBJECT_TYPE_NAME(buf->pool) : "<none>";
  std::fprintf(stderr,
               "[APPSINK_PULL] %s sample=%p sample_ref=%u buffer=%p buf_ref=%u "
               "writable=%s mem_readonly=%s pool=%p type=%s\n",
               tag ? tag : "pull", static_cast<void*>(sample), sample_ref, static_cast<void*>(buf),
               buf_ref, buf_writable ? "true" : "false", mem_readonly ? "true" : "false",
               buf ? static_cast<void*>(buf->pool) : nullptr, pool_type ? pool_type : "<null>");
}

void log_appsink_last_sample(GstElement* appsink, const char* tag) {
  static const bool enabled = env_bool("SIMA_APPSINK_LAST_SAMPLE_DEBUG", false);
  if (!enabled)
    return;
  if (!appsink)
    return;
  GstSample* last = nullptr;
  GParamSpec* pspec = g_object_class_find_property(G_OBJECT_GET_CLASS(appsink), "last-sample");
  if (pspec) {
    g_object_get(appsink, "last-sample", &last, nullptr);
  }
  if (!last) {
    std::fprintf(stderr, "[APPSINK_LAST] %s last_sample=<null>\n", tag ? tag : "last");
    return;
  }
  GstBuffer* buf = gst_sample_get_buffer(last);
  const guint sample_ref = GST_MINI_OBJECT_REFCOUNT_VALUE(last);
  const guint buf_ref = buf ? GST_MINI_OBJECT_REFCOUNT_VALUE(buf) : 0u;
  const gboolean buf_writable = buf ? gst_buffer_is_writable(buf) : FALSE;
  std::fprintf(stderr, "[APPSINK_LAST] %s last_sample=%p ref=%u buffer=%p buf_ref=%u writable=%s\n",
               tag ? tag : "last", static_cast<void*>(last), sample_ref, static_cast<void*>(buf),
               buf_ref, buf_writable ? "true" : "false");
  gst_sample_unref(last);
}

int teardown_timeout_ms() {
  const int val = env_int("SIMA_GST_TEARDOWN_TIMEOUT_MS", 2000);
  return (val < 0) ? 0 : val;
}

struct RtspTeardownTimeouts {
  std::uint64_t total_ns = 0;
  std::size_t sources = 0;
};

void add_rtsp_teardown_timeout(GstElement* element, RtspTeardownTimeouts& result) {
  if (!element)
    return;

  GstElementFactory* factory = gst_element_get_factory(element); // borrowed
  const gchar* factory_name =
      factory ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)) : nullptr;
  if (g_strcmp0(factory_name, "rtspsrc") != 0)
    return;

  GParamSpec* property =
      g_object_class_find_property(G_OBJECT_GET_CLASS(element), "teardown-timeout");
  if (!property || G_PARAM_SPEC_VALUE_TYPE(property) != G_TYPE_UINT64 ||
      (property->flags & G_PARAM_READABLE) == 0) {
    return;
  }

  guint64 timeout_ns = 0;
  g_object_get(G_OBJECT(element), "teardown-timeout", &timeout_ns, nullptr);
  constexpr std::uint64_t kMaximumAccumulatedNs = 30ULL * GST_SECOND;
  result.total_ns = std::min(result.total_ns, kMaximumAccumulatedNs);
  const std::uint64_t remaining_ns = kMaximumAccumulatedNs - result.total_ns;
  result.total_ns =
      timeout_ns >= remaining_ns ? kMaximumAccumulatedNs : result.total_ns + timeout_ns;
  ++result.sources;
}

RtspTeardownTimeouts rtsp_teardown_timeouts(GstElement* pipeline) {
  RtspTeardownTimeouts result;
  add_rtsp_teardown_timeout(pipeline, result);
  if (!pipeline || !GST_IS_BIN(pipeline))
    return result;

  GstIterator* iterator = gst_bin_iterate_recurse(GST_BIN(pipeline));
  if (!iterator)
    return result;

  GValue item = G_VALUE_INIT;
  bool done = false;
  while (!done) {
    switch (gst_iterator_next(iterator, &item)) {
    case GST_ITERATOR_OK:
      add_rtsp_teardown_timeout(GST_ELEMENT(g_value_get_object(&item)), result);
      g_value_reset(&item);
      break;
    case GST_ITERATOR_RESYNC:
      gst_iterator_resync(iterator);
      result = RtspTeardownTimeouts{};
      add_rtsp_teardown_timeout(pipeline, result);
      break;
    case GST_ITERATOR_ERROR:
    case GST_ITERATOR_DONE:
      done = true;
      break;
    }
  }
  g_value_unset(&item);
  gst_iterator_free(iterator);
  return result;
}

int reaper_sleep_ms() {
  return std::max(10, env_int("SIMA_GST_TEARDOWN_REAPER_MS", 250));
}

struct TeardownReaperState {
  std::mutex mu;
  std::condition_variable cv;
  struct Pending {
    GstElement* pipeline = nullptr;
    bool flush = true;
  };
  std::vector<Pending> zombies;
  std::atomic<bool> started{false};
};

TeardownReaperState& teardown_reaper_state() {
  static auto* state = new TeardownReaperState();
  return *state;
}

GstStateChangeReturn begin_teardown(GstElement* pipeline, bool flush) {
  if (!pipeline)
    return GST_STATE_CHANGE_SUCCESS;
  stop_rtsp_reconnect(pipeline);
  if (flush) {
    gst_element_send_event(pipeline, gst_event_new_flush_start());
    gst_element_send_event(pipeline, gst_event_new_flush_stop(TRUE));
  }
  return gst_element_set_state(pipeline, GST_STATE_NULL);
}

enum class TeardownStatus {
  Complete,
  TimedOut,
  StateChangeFailure,
};

struct TeardownResult {
  TeardownStatus status = TeardownStatus::Complete;
  GstStateChangeReturn begin_result = GST_STATE_CHANGE_SUCCESS;
  GstStateChangeReturn wait_result = GST_STATE_CHANGE_SUCCESS;
  GstState current = GST_STATE_NULL;
  GstState pending = GST_STATE_VOID_PENDING;
};

TeardownResult finish_teardown(GstElement* pipeline, GstStateChangeReturn begin_result,
                               int timeout_ms) {
  if (!pipeline)
    return {};
  GstState cur = GST_STATE_VOID_PENDING;
  GstState pend = GST_STATE_VOID_PENDING;
  const GstClockTime timeout = static_cast<GstClockTime>(timeout_ms) * GST_MSECOND;
  const GstStateChangeReturn wait_result = gst_element_get_state(pipeline, &cur, &pend, timeout);
  TeardownResult result;
  result.begin_result = begin_result;
  result.wait_result = wait_result;
  result.current = cur;
  result.pending = pend;
  const bool stable_null =
      cur == GST_STATE_NULL && (pend == GST_STATE_VOID_PENDING || pend == GST_STATE_NULL);
  if (!stable_null) {
    result.status =
        begin_result == GST_STATE_CHANGE_FAILURE || wait_result == GST_STATE_CHANGE_FAILURE
            ? TeardownStatus::StateChangeFailure
            : TeardownStatus::TimedOut;
    return result;
  }
  gst_object_unref(pipeline);
  return result;
}

void log_incomplete_element_states(GstElement* pipeline) {
  if (!pipeline || !GST_IS_BIN(pipeline))
    return;

  constexpr std::size_t kMaximumReportedElements = 16;
  std::size_t incomplete = 0;
  std::size_t reported = 0;
  GstIterator* iterator = gst_bin_iterate_recurse(GST_BIN(pipeline));
  if (!iterator)
    return;

  GValue item = G_VALUE_INIT;
  bool done = false;
  while (!done) {
    switch (gst_iterator_next(iterator, &item)) {
    case GST_ITERATOR_OK: {
      auto* element = GST_ELEMENT(g_value_get_object(&item));
      GstState current = GST_STATE_VOID_PENDING;
      GstState pending = GST_STATE_VOID_PENDING;
      GstStateChangeReturn last_return = GST_STATE_CHANGE_SUCCESS;
      if (!GST_STATE_TRYLOCK(element)) {
        ++incomplete;
        if (reported < kMaximumReportedElements) {
          std::cerr << "[WARN] stop_and_unref(): incomplete element name="
                    << GST_OBJECT_NAME(element) << " type=" << G_OBJECT_TYPE_NAME(element)
                    << " state-lock=busy\n";
          ++reported;
        }
        g_value_reset(&item);
        break;
      }
      current = GST_STATE(element);
      pending = GST_STATE_PENDING(element);
      last_return = GST_STATE_RETURN(element);
      GST_STATE_UNLOCK(element);
      if (current != GST_STATE_NULL ||
          (pending != GST_STATE_VOID_PENDING && pending != GST_STATE_NULL)) {
        ++incomplete;
        if (reported < kMaximumReportedElements) {
          std::cerr << "[WARN] stop_and_unref(): incomplete element name="
                    << GST_OBJECT_NAME(element) << " type=" << G_OBJECT_TYPE_NAME(element)
                    << " current=" << state_name(current) << " pending=" << state_name(pending)
                    << " state_return=" << static_cast<int>(last_return) << "\n";
          ++reported;
        }
      }
      g_value_reset(&item);
      break;
    }
    case GST_ITERATOR_RESYNC:
      gst_iterator_resync(iterator);
      incomplete = 0;
      reported = 0;
      break;
    case GST_ITERATOR_ERROR:
    case GST_ITERATOR_DONE:
      done = true;
      break;
    }
  }
  g_value_unset(&item);
  gst_iterator_free(iterator);
  if (incomplete > reported) {
    std::cerr << "[WARN] stop_and_unref(): " << (incomplete - reported)
              << " additional incomplete elements omitted\n";
  }
}

void warn_incomplete_teardown(GstElement* pipeline, const TeardownResult& result, int timeout_ms,
                              bool defer_to_reaper = true) {
  const char* reason = result.status == TeardownStatus::StateChangeFailure
                           ? "teardown state change failed"
                           : "teardown timed out";
  std::cerr << "[WARN] stop_and_unref(): " << reason << " after " << timeout_ms
            << "ms; begin_return=" << static_cast<int>(result.begin_result)
            << " wait_return=" << static_cast<int>(result.wait_result)
            << " current=" << state_name(result.current)
            << " pending=" << state_name(result.pending)
            << (defer_to_reaper ? "; deferring to reaper.\n"
                                : "; retaining ownership until NULL.\n");
  log_incomplete_element_states(pipeline);
}

void reaper_main() {
  auto& state = teardown_reaper_state();
  while (true) {
    std::vector<TeardownReaperState::Pending> work;
    {
      std::unique_lock<std::mutex> lock(state.mu);
      if (state.zombies.empty()) {
        state.cv.wait_for(lock, std::chrono::milliseconds(reaper_sleep_ms()));
      }
      if (state.zombies.empty())
        continue;
      work.swap(state.zombies);
    }

    std::vector<TeardownReaperState::Pending> retry;
    const int timeout_ms = teardown_timeout_ms();
    for (const auto& item : work) {
      const GstStateChangeReturn begin_result = begin_teardown(item.pipeline, item.flush);
      if (finish_teardown(item.pipeline, begin_result, timeout_ms).status !=
          TeardownStatus::Complete) {
        retry.push_back(item);
      }
    }

    if (!retry.empty()) {
      std::lock_guard<std::mutex> lock(state.mu);
      state.zombies.insert(state.zombies.end(), retry.begin(), retry.end());
    }
  }
}

void ensure_reaper_thread() {
  auto& state = teardown_reaper_state();
  bool expected = false;
  if (!state.started.compare_exchange_strong(expected, true))
    return;
  std::thread(reaper_main).detach();
}

void enqueue_teardown(GstElement* pipeline, bool flush) {
  if (!pipeline)
    return;
  ensure_reaper_thread();
  auto& state = teardown_reaper_state();
  {
    std::lock_guard<std::mutex> lock(state.mu);
    state.zombies.push_back(TeardownReaperState::Pending{pipeline, flush});
  }
  state.cv.notify_one();
}

} // namespace

int effective_synchronous_teardown_timeout_ms(GstElement* pipeline, int base_timeout_ms) {
  const RtspTeardownTimeouts rtsp = rtsp_teardown_timeouts(pipeline);
  return synchronous_live_teardown_budget_ms(base_timeout_ms, rtsp.total_ns, rtsp.sources);
}

bool map_video_frame_read(SampleHolder& h, std::string& err) {
  err.clear();
  if (!h.sample) {
    err = "missing sample";
    return false;
  }

  GstCaps* caps = gst_sample_get_caps(h.sample);
  if (!caps) {
    err = "missing caps";
    return false;
  }

  GstBuffer* buf = gst_sample_get_buffer(h.sample);
  if (!buf) {
    err = "missing buffer";
    return false;
  }

  if (!gst_video_info_from_caps(&h.vinfo, caps)) {
    err = "gst_video_info_from_caps failed";
    return false;
  }

  if (!gst_video_frame_map(&h.frame, &h.vinfo, buf, GST_MAP_READ)) {
    err = "gst_video_frame_map failed (non-mappable memory?)";
    return false;
  }

  h.mapped = true;
  return true;
}

std::string gst_caps_to_string_safe(GstCaps* caps) {
  if (!caps)
    return "<null caps>";
  gchar* s = gst_caps_to_string(caps);
  if (!s)
    return "<caps_to_string failed>";
  std::string out = s;
  g_free(s);
  return out;
}

std::string caps_features_string(GstCaps* caps) {
  if (!caps)
    return "<none>";
  GstCapsFeatures* f = gst_caps_get_features(caps, 0);
  if (!f)
    return "<none>";

#if GST_CHECK_VERSION(1, 16, 0)
  gchar* s = gst_caps_features_to_string(f);
  if (!s)
    return "<none>";
  std::string out = s;
  g_free(s);
  return out;
#else
  if (gst_caps_features_is_any(f))
    return "ANY";
  if (gst_caps_features_contains(f, GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY))
    return "memory:SystemMemory";
  return "<features>";
#endif
}

void maybe_dump_dot(GstElement* pipeline, const std::string& tag) {
  if (!pipeline)
    return;

  const std::string dir = env_str("SIMA_GST_DOT_DIR", "");
  if (dir.empty())
    return;

  // Tell GStreamer where to dump dot graphs.
  g_setenv("GST_DEBUG_DUMP_DOT_DIR", dir.c_str(), TRUE);

  const std::string t = "sima_" + sanitize_name(tag);
  gst_debug_bin_to_dot_file_with_ts(GST_BIN(pipeline), GST_DEBUG_GRAPH_SHOW_ALL, t.c_str());
}

std::string boundary_summary(const std::shared_ptr<DiagCtx>& diag) {
  if (!diag || diag->boundaries.empty())
    return "";

  const int64_t now = (int64_t)g_get_monotonic_time();

  int best_idx = -1;
  int64_t best_t = 0;
  bool best_out = false;

  // Use snapshots to keep this readable and consistent.
  std::vector<BoundaryFlowStats> snaps;
  snaps.reserve(diag->boundaries.size());
  for (const auto& bp : diag->boundaries) {
    if (!bp)
      continue;
    snaps.push_back(bp->snapshot());
  }
  if (snaps.empty())
    return "";

  for (size_t i = 0; i < snaps.size(); ++i) {
    const auto& b = snaps[i];
    if (b.last_out_wall_us > best_t) {
      best_t = b.last_out_wall_us;
      best_idx = (int)i;
      best_out = true;
    }
    if (b.last_in_wall_us > best_t) {
      best_t = b.last_in_wall_us;
      best_idx = (int)i;
      best_out = false;
    }
  }

  std::ostringstream ss;
  ss << "BoundaryFlow:\n";
  for (const auto& b : snaps) {
    ss << "  - " << b.boundary_name << " after=" << b.after_node_index
       << " before=" << b.before_node_index << " in=" << b.in_buffers << " out=" << b.out_buffers
       << " last_in_age_ms=" << (b.last_in_wall_us ? ((now - b.last_in_wall_us) / 1000) : 0)
       << " last_out_age_ms=" << (b.last_out_wall_us ? ((now - b.last_out_wall_us) / 1000) : 0)
       << "\n";
  }

  if (best_idx >= 0 && best_t > 0) {
    const auto& b = snaps[(size_t)best_idx];
    ss << "LikelyStall: last activity " << (best_out ? "leaving " : "entering ") << b.boundary_name
       << " age_ms=" << ((now - best_t) / 1000) << " (after node " << b.after_node_index
       << ", before node " << b.before_node_index << ")\n";
  }

  return ss.str();
}

std::string stage_timing_summary(const std::shared_ptr<DiagCtx>& diag) {
  if (!diag || diag->stage_timings.empty())
    return "";

  std::vector<StageTimingStats> snaps;
  snaps.reserve(diag->stage_timings.size());
  for (const auto& s : diag->stage_timings) {
    if (!s)
      continue;
    snaps.push_back(s->snapshot());
  }
  if (snaps.empty())
    return "";

  std::sort(snaps.begin(), snaps.end(), [](const StageTimingStats& a, const StageTimingStats& b) {
    const double avg_a = (a.samples == 0) ? 0.0 : (double)a.total_us / (double)a.samples;
    const double avg_b = (b.samples == 0) ? 0.0 : (double)b.total_us / (double)b.samples;
    return avg_a > avg_b;
  });

  std::ostringstream ss;
  ss << "StageTiming:\n";
  for (const auto& s : snaps) {
    const double avg_ms = (s.samples == 0) ? 0.0 : (double)s.total_us / (double)s.samples / 1000.0;
    const double max_ms = (double)s.max_us / 1000.0;
    ss << "  - " << s.stage_name << " samples=" << s.samples << " avg_ms=" << avg_ms
       << " max_ms=" << max_ms << "\n";
  }
  return ss.str();
}

std::string element_timing_summary(const std::shared_ptr<DiagCtx>& diag) {
  if (!diag || diag->element_timings.empty())
    return "";

  std::vector<ElementTimingStats> snaps;
  snaps.reserve(diag->element_timings.size());
  for (const auto& s : diag->element_timings) {
    if (!s)
      continue;
    snaps.push_back(s->snapshot());
  }
  if (snaps.empty())
    return "";

  std::sort(snaps.begin(), snaps.end(),
            [](const ElementTimingStats& a, const ElementTimingStats& b) {
              const double avg_a = (a.samples == 0) ? 0.0 : (double)a.total_us / (double)a.samples;
              const double avg_b = (b.samples == 0) ? 0.0 : (double)b.total_us / (double)b.samples;
              return avg_a > avg_b;
            });

  std::ostringstream ss;
  ss << "ElementTiming (residency = sink-arrival -> src-emit, INCLUDES backpressure wait):\n";
  for (const auto& s : snaps) {
    const double avg_ms = (s.samples == 0) ? 0.0 : (double)s.total_us / (double)s.samples / 1000.0;
    const double max_ms = (double)s.max_us / 1000.0;
    const double min_ms = (double)s.min_us / 1000.0;
    ss << "  - " << s.element_name << " samples=" << s.samples << " avg_ms=" << avg_ms
       << " min_ms=" << min_ms << " max_ms=" << max_ms << " missed_in=" << s.missed_in
       << " missed_out=" << s.missed_out;
    ss << "\n";
  }
  return ss.str();
}

std::string element_flow_summary(const std::shared_ptr<DiagCtx>& diag) {
  if (!diag || diag->element_flows.empty())
    return "";

  std::vector<ElementFlowStats> snaps;
  snaps.reserve(diag->element_flows.size());
  for (const auto& s : diag->element_flows) {
    if (!s)
      continue;
    snaps.push_back(s->snapshot());
  }
  if (snaps.empty())
    return "";

  std::sort(snaps.begin(), snaps.end(), [](const ElementFlowStats& a, const ElementFlowStats& b) {
    return a.in_bytes > b.in_bytes;
  });

  std::ostringstream ss;
  ss << "ElementFlow:\n";
  for (const auto& s : snaps) {
    ss << "  - " << s.element_name << " in_buffers=" << s.in_buffers
       << " out_buffers=" << s.out_buffers << " in_bytes=" << s.in_bytes
       << " out_bytes=" << s.out_bytes << " caps_changes=" << s.caps_changes << "\n";
  }
  return ss.str();
}

void drain_bus(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag, const char* /*where*/,
               bool* eos_seen) {
  if (!pipeline)
    return;

  GstBus* bus = gst_element_get_bus(pipeline);
  if (!bus)
    return;

  while (GstMessage* head = gst_bus_peek(bus)) {
    // An ERROR stays at the head for throw_if_bus_error(), which names the first of equal
    // priority. Popping and re-posting it would move it behind a later ERROR.
    const bool error_next = GST_MESSAGE_TYPE(head) == GST_MESSAGE_ERROR;
    gst_message_unref(head);
    GstMessage* msg = error_next ? nullptr : gst_bus_pop(bus);
    if (!msg)
      break;
    const GstMessageType t = GST_MESSAGE_TYPE(msg);
    // Another reader took the peeked message: hand the ERROR back rather than discard it.
    if (t == GST_MESSAGE_ERROR) {
      gst_bus_post(bus, msg);
      break;
    }
    const char* src = (GST_MESSAGE_SRC(msg) && GST_IS_OBJECT(GST_MESSAGE_SRC(msg)))
                          ? GST_OBJECT_NAME(GST_MESSAGE_SRC(msg))
                          : "<unknown>";

    std::string line = sanitize_gst_diagnostic_text(gst_message_to_string(msg));
    if (diag)
      diag->push_bus(gst_message_type_get_name(t), src ? src : "<unknown>", line);
    if (t == GST_MESSAGE_WARNING)
      note_bus_warning(pipeline, msg);
    if (eos_seen && t == GST_MESSAGE_EOS) {
      *eos_seen = true;
    }

    gst_message_unref(msg);
  }

  gst_object_unref(bus);
}

namespace {

GQuark reported_failure_quark() {
  static const GQuark quark = g_quark_from_static_string("simaai-neat-failure-reported");
  return quark;
}

void mark_failure_reported(GstElement* pipeline) {
  g_object_set_qdata(G_OBJECT(pipeline), reported_failure_quark(), GINT_TO_POINTER(1));
}

bool failure_reported(GstElement* pipeline) {
  return g_object_get_qdata(G_OBJECT(pipeline), reported_failure_quark()) != nullptr;
}

bool claim_failure_report(GstElement* pipeline) {
  return g_object_replace_qdata(G_OBJECT(pipeline), reported_failure_quark(), nullptr,
                                GINT_TO_POINTER(1), nullptr, nullptr) != FALSE;
}

// #1562: the shortfall warning and the first output are recorded on each decoder element, so one
// decoder's progress never hides another's stall.
struct DecoderPoolShortfall {
  std::string message;
  std::string debug;
  // g_get_monotonic_time() of the first check that saw a pool's worth of frames accepted, else 0.
  std::atomic<gint64> stalled_since_us{0};
};

GQuark decoder_pool_shortfall_quark() {
  static const GQuark quark = g_quark_from_static_string("simaai-neat-decoder-pool-shortfall");
  return quark;
}

// Set on the pipeline while a decoder with a recorded shortfall has not output a frame.
GQuark decoder_pool_shortfall_pending_quark() {
  static const GQuark quark =
      g_quark_from_static_string("simaai-neat-decoder-pool-shortfall-pending");
  return quark;
}

GQuark decoder_output_quark() {
  static const GQuark quark = g_quark_from_static_string("simaai-neat-decoder-output");
  return quark;
}

DecoderPoolShortfall* decoder_pool_shortfall_of(GstElement* decoder) {
  return static_cast<DecoderPoolShortfall*>(
      g_object_get_qdata(G_OBJECT(decoder), decoder_pool_shortfall_quark()));
}

std::chrono::milliseconds decoder_pool_stall_window() {
  static const int ms =
      std::max(100, std::atoi(env_str("SIMA_DECODER_POOL_STALL_MS", "3000").c_str()));
  return std::chrono::milliseconds(ms);
}

// Mirrors the plugin's warning as an ERROR from the same element so the normal bus error path
// classifies and reports it.
GstMessage* make_decoder_pool_shortfall_error_message(GstElement* decoder,
                                                      const DecoderPoolShortfall& shortfall,
                                                      std::chrono::milliseconds stalled) {
  const std::string text = shortfall.message + " No decoded frame was delivered in the " +
                           std::to_string(stalled.count()) +
                           " ms after the decoder took in num-buffers frames.";
  GError* error =
      g_error_new_literal(GST_RESOURCE_ERROR, GST_RESOURCE_ERROR_SETTINGS, text.c_str());
  GstStructure* details = gst_structure_new(
      "details", "neat-diagnostic-id", G_TYPE_STRING, kDecoderOutputPoolBelowRecommendationId,
      "stalled-ms", G_TYPE_INT, static_cast<gint>(stalled.count()), nullptr);
  GstMessage* msg = gst_message_new_error_with_details(GST_OBJECT(decoder), error,
                                                       shortfall.debug.c_str(), details);
  g_error_free(error);
  return msg;
}

// A pool of num-buffers pictures cannot run out before that many compressed frames went in. A
// decoder that accepted fewer is still waiting for input, such as a live source before its IDR.
bool decoder_accepted_input(GstElement* decoder) {
  guint64 accepted = 0;
  for (const char* counter : {"copy-count", "passthrough-count"}) {
    GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(decoder), counter);
    if (spec && spec->value_type == G_TYPE_UINT64) {
      guint64 value = 0;
      g_object_get(decoder, counter, &value, nullptr);
      accepted += value;
    }
  }
  gint pool = 1;
  GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(decoder), "num-buffers");
  if (spec && spec->value_type == G_TYPE_INT)
    g_object_get(decoder, "num-buffers", &pool, nullptr);
  return accepted >= static_cast<guint64>(std::max(pool, 1));
}

// The stall error for the first decoder whose recorded shortfall has passed the window with frames
// accepted and none output, or null. Reported once per pipeline, like the parked queue flow.
GstMessage* pop_error_for_decoder_pool_shortfall(GstElement* pipeline) {
  // The graph is walked only while a warned decoder has no output yet. The flag is taken before
  // the walk, so a warning noted during it is not lost.
  if (failure_reported(pipeline) ||
      !g_object_steal_qdata(G_OBJECT(pipeline), decoder_pool_shortfall_pending_quark()))
    return nullptr;
  bool pending = false;
  GstMessage* stall = nullptr;
  GstIterator* it = gst_bin_iterate_recurse(GST_BIN(pipeline));
  GValue item = G_VALUE_INIT;
  GstIteratorResult walked = GST_ITERATOR_OK;
  while (!stall && it && (walked = gst_iterator_next(it, &item)) == GST_ITERATOR_OK) {
    GstElement* decoder = GST_ELEMENT(g_value_get_object(&item));
    DecoderPoolShortfall* shortfall = decoder_pool_shortfall_of(decoder);
    if (shortfall && !g_object_get_qdata(G_OBJECT(decoder), decoder_output_quark())) {
      pending = true;
      if (decoder_accepted_input(decoder)) {
        // The window starts once a pool's worth has gone in: the decoder cannot stall before.
        const gint64 now = g_get_monotonic_time();
        gint64 since = 0;
        if (shortfall->stalled_since_us.compare_exchange_strong(since, now))
          since = now;
        const std::chrono::milliseconds stalled((now - since) / 1000);
        if (stalled >= decoder_pool_stall_window() && claim_failure_report(pipeline))
          stall = make_decoder_pool_shortfall_error_message(decoder, *shortfall, stalled);
      } else {
        shortfall->stalled_since_us.store(0); // a flush or restart reset the count
      }
    }
    g_value_reset(&item);
  }
  g_value_unset(&item);
  if (it)
    gst_iterator_free(it);
  // A walk that did not finish may have missed a decoder, so it stays pending too.
  if (pending || walked != GST_ITERATOR_DONE)
    g_object_set_qdata(G_OBJECT(pipeline), decoder_pool_shortfall_pending_quark(),
                       GINT_TO_POINTER(1));
  return stall;
}

// Pops the next ERROR, recording and reporting the WARNINGs ahead of it. A filtered pop
// discards everything it skips, so this is the only place those warnings can be seen.
GstMessage* pop_error_noting_warnings(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag,
                                      GstBus* bus) {
  constexpr auto kTypes = static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_WARNING);
  while (GstMessage* msg = gst_bus_pop_filtered(bus, kTypes)) {
    if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR)
      return msg;
    if (diag) {
      const char* src = (GST_MESSAGE_SRC(msg) && GST_IS_OBJECT(GST_MESSAGE_SRC(msg)))
                            ? GST_OBJECT_NAME(GST_MESSAGE_SRC(msg))
                            : "<unknown>";
      diag->push_bus(gst_message_type_get_name(GST_MESSAGE_WARNING), src ? src : "<unknown>",
                     sanitize_gst_diagnostic_text(gst_message_to_string(msg)));
    }
    note_bus_warning(pipeline, msg);
    gst_message_unref(msg);
  }
  return nullptr;
}

bool pipeline_target_at_least_paused(GstElement* pipeline) {
  GST_OBJECT_LOCK(pipeline);
  const GstState target = GST_STATE_TARGET(pipeline);
  GST_OBJECT_UNLOCK(pipeline);
  return target >= GST_STATE_PAUSED;
}

bool is_queue_element(GstElement* element) {
  GstElementFactory* factory = gst_element_get_factory(element); // borrowed
  const gchar* factory_name =
      factory ? gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)) : nullptr;
  return g_strcmp0(factory_name, "queue") == 0 || g_strcmp0(factory_name, "queue2") == 0;
}

// A queue whose src pad is live but whose last downstream flow was not-negotiated holds buffers
// it can never deliver. GstIterator matches when the comparator returns zero.
gint match_not_negotiated_queue(gconstpointer item, gconstpointer) {
  GstElement* element = GST_ELEMENT(g_value_get_object(static_cast<const GValue*>(item)));
  if (!is_queue_element(element))
    return 1;

  g_autoptr(GstPad) pad = gst_element_get_static_pad(element, "src");
  if (!pad)
    return 1;

  const GstFlowReturn last = gst_pad_get_last_flow_return(pad);
  GST_OBJECT_LOCK(pad);
  const bool flushing = GST_PAD_IS_FLUSHING(pad);
  GST_OBJECT_UNLOCK(pad);
  return (!flushing && last == GST_FLOW_NOT_NEGOTIATED) ? 0 : 1;
}

// Mirrors the error GstQueue posts at EOS for a not-negotiated downstream flow, without
// posting it.
GstMessage* make_queue_flow_error_message(GstElement* queue) {
  constexpr GstFlowReturn flow = GST_FLOW_NOT_NEGOTIATED;
  GError* error =
      g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED, "Internal data stream error.");
  const std::string debug = std::string("streaming stopped, reason ") + gst_flow_get_name(flow) +
                            " (" + std::to_string(static_cast<int>(flow)) + ")";
  GstStructure* details =
      gst_structure_new("details", "flow-return", G_TYPE_INT, static_cast<gint>(flow), nullptr);
  GstMessage* msg =
      gst_message_new_error_with_details(GST_OBJECT(queue), error, debug.c_str(), details);
  g_error_free(error);
  return msg;
}

void note_bus_warning(GstElement* pipeline, GstMessage* msg) {
  if (!pipeline || !msg || GST_MESSAGE_TYPE(msg) != GST_MESSAGE_WARNING)
    return;
  RawGstError raw = parse_gst_warning_message(msg);
  const NormalizedDiagnostic diagnostic = classify_gst_error(raw);
  if (diagnostic.diagnostic_id != kDecoderOutputPoolBelowRecommendationId)
    return;
  GstObject* source = GST_MESSAGE_SRC(msg);
  if (!source || !GST_IS_ELEMENT(source) || decoder_pool_shortfall_of(GST_ELEMENT(source)))
    return; // Already reported for this decoder.
  auto* shortfall = new DecoderPoolShortfall{};
  shortfall->message = raw.message;
  shortfall->debug = raw.debug;
  g_object_set_qdata_full(G_OBJECT(source), decoder_pool_shortfall_quark(), shortfall,
                          [](gpointer data) { delete static_cast<DecoderPoolShortfall*>(data); });
  g_object_set_qdata(G_OBJECT(pipeline), decoder_pool_shortfall_pending_quark(),
                     GINT_TO_POINTER(1));
  // The plugin's own hedged text: a stream can still flow with fewer buffers than recommended, so
  // the definite diagnostic title is kept for the stall error.
  std::cerr << "[WARN] " << (raw.source_name.empty() ? "decoder" : raw.source_name) << ": "
            << raw.message << "\n";
}

GstMessage* pop_error_for_parked_queue_flow(GstElement* pipeline, GstBus* bus,
                                            const std::shared_ptr<DiagCtx>& diag) {
  if (failure_reported(pipeline) || !pipeline_target_at_least_paused(pipeline))
    return nullptr;

  g_autoptr(GstIterator) queues = gst_bin_iterate_recurse(GST_BIN(pipeline));
  g_auto(GValue) parked = G_VALUE_INIT; // holds a ref on the queue while it is used
  if (!queues || !gst_iterator_find_custom(queues, match_not_negotiated_queue, &parked, nullptr))
    return nullptr;

  // Elements post their ERROR before returning the flow the queue records, so a real error
  // that raced in after the first pop takes precedence.
  GstMessage* msg = pop_error_noting_warnings(pipeline, diag, bus);
  if (msg) {
    mark_failure_reported(pipeline);
  } else if (claim_failure_report(pipeline)) {
    msg = make_queue_flow_error_message(GST_ELEMENT(g_value_get_object(&parked)));
  }
  return msg;
}

} // namespace

namespace {

// Takes ownership of the messages. `pipeline` only feeds the optional dot dump.
[[noreturn]] void throw_error_messages(std::vector<GstMessage*> messages, GstElement* pipeline,
                                       const std::shared_ptr<DiagCtx>& diag, const char* where) {
  std::optional<NormalizedDiagnostic> primary;
  int primary_priority = -1;
  for (GstMessage* msg : messages) {
    const GstMessageType type = GST_MESSAGE_TYPE(msg);
    RawGstError raw = parse_gst_error_message(msg);
    const std::string source = raw.source_name.empty() ? "<unknown>" : raw.source_name;
    NormalizedDiagnostic candidate = classify_gst_error(std::move(raw));
    if (diag) {
      // souphttpsrc embeds the entire request and redirect URIs in its debug message.
      const auto detail = candidate.raw.factory_name == "souphttpsrc"
                              ? render_diagnostic_body(candidate, false)
                              : sanitize_gst_diagnostic_text(gst_message_to_string(msg));
      diag->push_bus(gst_message_type_get_name(type), source, detail);
    }
    gst_message_unref(msg);

    const int priority = diagnostic_priority(candidate);
    if (!primary.has_value() || priority > primary_priority) {
      primary = std::move(candidate);
      primary_priority = priority;
    }
  }

  maybe_dump_dot(pipeline, std::string(where) + "_error");

  NormalizedDiagnostic diagnostic = std::move(*primary);
  GraphReport rep = diag ? diag->snapshot_basic() : GraphReport{};
  rep.error_code = diagnostic.error_code;
  rep.repro_note =
      render_diagnostic_body(diagnostic, ux::should_emit_gstreamer_for_current_context());
  const std::string message =
      pipeline_internal::error_util::decorate_error(rep.error_code, rep.repro_note);
  throw NeatError(message, std::move(rep));
}

} // namespace

void throw_if_bus_error(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag,
                        const char* where) {
  if (!pipeline)
    return;

  GstBus* bus = gst_element_get_bus(pipeline);
  if (!bus)
    return;

  GstMessage* msg = pop_error_noting_warnings(pipeline, diag, bus);
  if (msg) {
    // A parked queue flow is reported once per pipeline and never after a bus ERROR.
    mark_failure_reported(pipeline);
  } else {
    msg = pop_error_for_parked_queue_flow(pipeline, bus, diag);
    if (!msg)
      msg = pop_error_for_decoder_pool_shortfall(pipeline);
    if (!msg) {
      gst_object_unref(bus);
      return;
    }
  }

  std::vector<GstMessage*> messages;
  do {
    messages.push_back(msg);
    msg = pop_error_noting_warnings(pipeline, diag, bus);
  } while (msg);
  gst_object_unref(bus);

  throw_error_messages(std::move(messages), pipeline, diag, where);
}

struct BusErrorObserver::Seen {
  std::mutex mu;
  std::vector<GstMessage*> errors; // owned references
  bool closed = false;
  GWeakRef pipeline; // for a decoder pool stall, which posts only a WARNING (#1562)

  ~Seen() {
    for (GstMessage* msg : errors)
      gst_message_unref(msg);
    g_weak_ref_clear(&pipeline);
  }
};

std::shared_ptr<BusErrorObserver> BusErrorObserver::attach(GstElement* pipeline) {
  GstBus* bus = pipeline ? gst_element_get_bus(pipeline) : nullptr;
  if (!bus)
    return nullptr;

  auto observer = std::shared_ptr<BusErrorObserver>(new BusErrorObserver());
  observer->seen_ = std::make_shared<Seen>();
  g_weak_ref_init(&observer->seen_->pipeline, pipeline);
  observer->bus_ = bus;
  // The signal runs on the posting thread and leaves the message on the bus. The handler owns
  // a reference to Seen, so an emission still running after the disconnect stays valid.
  gst_bus_enable_sync_message_emission(bus);
  const auto on_message = +[](GstBus*, GstMessage* msg, gpointer data) {
    Seen& seen = **static_cast<std::shared_ptr<Seen>*>(data);
    if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_WARNING) {
      GstElement* pipeline = GST_ELEMENT(g_weak_ref_get(&seen.pipeline));
      note_bus_warning(pipeline, msg);
      if (pipeline)
        gst_object_unref(pipeline);
      return;
    }
    if (GST_MESSAGE_TYPE(msg) != GST_MESSAGE_ERROR)
      return;
    std::lock_guard<std::mutex> lock(seen.mu);
    // drain_bus() posts a popped ERROR back, which emits the signal for it a second time.
    if (seen.closed || std::find(seen.errors.begin(), seen.errors.end(), msg) != seen.errors.end())
      return;
    seen.errors.push_back(gst_message_ref(msg));
  };
  const auto drop_seen =
      +[](gpointer data, GClosure*) { delete static_cast<std::shared_ptr<Seen>*>(data); };
  observer->handler_ =
      g_signal_connect_data(bus, "sync-message", G_CALLBACK(on_message),
                            new std::shared_ptr<Seen>(observer->seen_), drop_seen, GConnectFlags{});
  return observer;
}

BusErrorObserver::~BusErrorObserver() {
  close();
}

void BusErrorObserver::close() {
  std::vector<GstMessage*> dropped;
  GstBus* bus = nullptr;
  {
    std::lock_guard<std::mutex> lock(seen_->mu);
    seen_->closed = true;
    dropped.swap(seen_->errors);
    bus = std::exchange(bus_, nullptr);
  }
  for (GstMessage* msg : dropped)
    gst_message_unref(msg);
  if (!bus)
    return;
  g_signal_handler_disconnect(bus, handler_);
  gst_bus_disable_sync_message_emission(bus);
  gst_object_unref(bus);
}

void BusErrorObserver::throw_if_error(const std::shared_ptr<DiagCtx>& diag, const char* where) {
  std::vector<GstMessage*> messages;
  {
    std::lock_guard<std::mutex> lock(seen_->mu);
    messages.swap(seen_->errors);
  }
  if (messages.empty()) {
    GstElement* pipeline = GST_ELEMENT(g_weak_ref_get(&seen_->pipeline));
    GstMessage* stall = pipeline ? pop_error_for_decoder_pool_shortfall(pipeline) : nullptr;
    if (pipeline)
      gst_object_unref(pipeline);
    if (!stall)
      return;
    messages.push_back(stall);
  }
  throw_error_messages(std::move(messages), nullptr, diag, where);
}

void note_decoder_output(GstElement* decoder) {
  if (decoder && !g_object_get_qdata(G_OBJECT(decoder), decoder_output_quark()))
    g_object_set_qdata(G_OBJECT(decoder), decoder_output_quark(), GINT_TO_POINTER(1));
}

namespace {

// Raises a stall as the bus error it is, without raising a bus ERROR that is only pending.
void throw_if_decoder_pool_stalled(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag,
                                   const char* where) {
  GstMessage* stall = pop_error_for_decoder_pool_shortfall(pipeline);
  if (!stall)
    return;
  GstBus* bus = gst_element_get_bus(pipeline);
  if (!bus) {
    gst_message_unref(stall);
    return;
  }
  gst_bus_post(bus, stall);
  gst_object_unref(bus);
  throw_if_bus_error(pipeline, diag, where);
}

} // namespace

void throw_if_decoder_pool_stalled_on_delivery(GstElement* pipeline,
                                               const std::shared_ptr<DiagCtx>& diag,
                                               const char* where, GstSample* sample) {
  if (!pipeline)
    return;
  // Bounded: delivery must not read the bus and walk the graph for every frame.
  static const GQuark serviced = g_quark_from_static_string("simaai-neat-decoder-stall-serviced");
  constexpr gsize kIntervalMs = 200;
  const gsize now = static_cast<gsize>(g_get_monotonic_time() / 1000) | 1U;
  const gsize last = GPOINTER_TO_SIZE(g_object_get_qdata(G_OBJECT(pipeline), serviced));
  if (last != 0 && now - last < kIntervalMs)
    return;
  g_object_set_qdata(G_OBJECT(pipeline), serviced, GSIZE_TO_POINTER(now));
  try {
    // A bus ERROR stays for the empty poll; EOS read here is also seen at the appsink. Nothing is
    // logged: a stream can deliver for days and the diagnostics log has no limit.
    drain_bus(pipeline, nullptr, where, nullptr);
    throw_if_decoder_pool_stalled(pipeline, diag, where);
  } catch (...) {
    if (sample)
      gst_sample_unref(sample);
    throw;
  }
}

std::optional<GstSample*> try_pull_sample_sliced(GstElement* pipeline, GstElement* appsink,
                                                 int timeout_ms,
                                                 const std::shared_ptr<DiagCtx>& diag,
                                                 const char* where, bool* eos_seen) {
  if (!pipeline || !appsink)
    return std::nullopt;

  static const int slice_ms =
      std::max(10, std::atoi(env_str("SIMA_GST_POLL_SLICE_MS", "200").c_str()));

  const bool infinite = (timeout_ms < 0);
  int remaining = timeout_ms;

  auto maybe_log_caps = [&](const char* reason) {
    if (!env_bool("SIMA_APPSINK_CAPS_DEBUG", false))
      return;
    if (!appsink)
      return;
    GstPad* pad = gst_element_get_static_pad(appsink, "sink");
    if (!pad) {
      std::fprintf(stderr, "[DBG] %s: appsink has no sink pad (%s)\n",
                   where ? where : "try_pull_sample_sliced", reason ? reason : "no_reason");
      return;
    }
    GstCaps* cur = gst_pad_get_current_caps(pad);
    GstCaps* allowed = gst_pad_get_allowed_caps(pad);
    std::string cur_str = gst_caps_to_string_safe(cur);
    std::string allowed_str = gst_caps_to_string_safe(allowed);
    if (cur)
      gst_caps_unref(cur);
    if (allowed)
      gst_caps_unref(allowed);
    gst_object_unref(pad);

    std::fprintf(stderr, "[DBG] %s: appsink caps (%s) current='%s' allowed='%s'\n",
                 where ? where : "try_pull_sample_sliced", reason ? reason : "unknown",
                 cur_str.c_str(), allowed_str.c_str());
    if (diag && !diag->pipeline_string.empty()) {
      std::fprintf(stderr, "[DBG] %s: pipeline=%s\n", where ? where : "try_pull_sample_sliced",
                   diag->redacted_pipeline_string().c_str());
    }
  };

  while (true) {
    int this_ms = 0;
    if (timeout_ms == 0)
      this_ms = 0;
    else if (infinite)
      this_ms = slice_ms;
    else
      this_ms = std::min(slice_ms, remaining);

    GstSample* s =
        gst_app_sink_try_pull_sample(GST_APP_SINK(appsink), (guint64)this_ms * GST_MSECOND);
    if (s) {
      log_appsink_pull_state(appsink, s, where);
      log_appsink_last_sample(appsink, where);
      throw_if_decoder_pool_stalled_on_delivery(pipeline, diag, where, s);
      return s;
    }

    throw_if_bus_error(pipeline, diag, where);
    drain_bus(pipeline, diag, where, eos_seen);

    if (timeout_ms == 0) {
      maybe_log_caps("timeout=0");
      return std::nullopt;
    }

    if (!infinite) {
      remaining -= this_ms;
      if (remaining <= 0) {
        maybe_log_caps("timeout");
        return std::nullopt;
      }
    }
  }
}

void stop_and_unref(GstElement*& e) {
  if (!e)
    return;

  GstElement* local = e;
  e = nullptr;

  const GstStateChangeReturn begin_result = begin_teardown(local, /*flush=*/true);

  const bool async_only = env_bool("SIMA_GST_TEARDOWN_ASYNC", false);
  if (!async_only) {
    const int timeout_ms = teardown_timeout_ms();
    const TeardownResult result = finish_teardown(local, begin_result, timeout_ms);
    if (result.status == TeardownStatus::Complete)
      return;
    warn_incomplete_teardown(local, result, timeout_ms);
  }

  enqueue_teardown(local, /*flush=*/true);
}

void stop_and_unref_no_flush(GstElement*& e, InputStreamTeardownPolicy policy) {
  if (!e)
    return;

  GstElement* local = e;
  e = nullptr;

  // Preserve the normal 2s behavior for non-live/legacy pipelines. A fused
  // live graph can contain many rtspsrc instances, each of which may wait for
  // its configured RTSP TEARDOWN timeout during PAUSED -> READY. Account for
  // those waits before initiating NULL; after the transition starts, dynamic
  // rtspsrc children may already be disappearing.
  const bool prefer_synchronous = policy != InputStreamTeardownPolicy::Deferred;
  const bool must_reach_null = policy == InputStreamTeardownPolicy::MustReachNull;
  const int timeout_ms =
      prefer_synchronous ? effective_synchronous_teardown_timeout_ms(local, teardown_timeout_ms())
                         : teardown_timeout_ms();

  // Defer teardown to the reaper to avoid blocking in gst_element_set_state for
  // legacy push/appsrc paths.  Live/source pipelines (CameraInput/RTSP/etc.)
  // prefer a bounded synchronous NULL attempt before using the reaper. The env
  // var remains an escape hatch for deferred and bounded-live teardown, but
  // cannot bypass a driver's exact-once stop callback.
  const bool defer_no_flush =
      !must_reach_null && env_bool("SIMA_GST_TEARDOWN_DEFER_NO_FLUSH", !prefer_synchronous);
  if (defer_no_flush) {
    enqueue_teardown(local, /*flush=*/false);
    return;
  }

  const auto teardown_started_at = std::chrono::steady_clock::now();
  const GstStateChangeReturn begin_result = begin_teardown(local, /*flush=*/false);

  const bool async_only = !prefer_synchronous && env_bool("SIMA_GST_TEARDOWN_ASYNC", false);
  if (!async_only) {
    int wait_timeout_ms = timeout_ms;
    if (prefer_synchronous) {
      // gst_element_set_state() can itself synchronously execute each
      // rtspsrc PAUSED -> READY wait. Charge that time to the one computed
      // budget instead of allowing the subsequent get_state() wait to spend
      // the full budget a second time.
      const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - teardown_started_at)
                                  .count();
      wait_timeout_ms = elapsed_ms >= timeout_ms ? 0 : timeout_ms - static_cast<int>(elapsed_ms);
    }
    TeardownResult result = finish_teardown(local, begin_result, wait_timeout_ms);
    if (result.status == TeardownStatus::Complete)
      return;
    warn_incomplete_teardown(local, result, timeout_ms, !must_reach_null);
    if (must_reach_null) {
      // Do not transfer driver-backed pipelines to the process-global reaper:
      // their element stop callbacks own the submitted DMA jobs and runtime
      // references. RunCore may bound its caller-visible wait by detaching the
      // stop task, but that task retains RunCore/InputStream ownership until
      // this transition completes, so waiting here cannot create a UAF.
      GstStateChangeReturn retry_begin_result = begin_result;
      const int retry_wait_ms = std::max(1, timeout_ms);
      while (result.status != TeardownStatus::Complete) {
        if (result.status == TeardownStatus::StateChangeFailure) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          retry_begin_result = begin_teardown(local, /*flush=*/false);
        }
        result = finish_teardown(local, retry_begin_result, retry_wait_ms);
      }
      return;
    }
  }

  enqueue_teardown(local, /*flush=*/false);
}

} // namespace simaai::neat::pipeline_internal
