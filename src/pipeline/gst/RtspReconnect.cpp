#include "pipeline/internal/RtspReconnect.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/GstErrorNormalizer.h"

#include <gst/gst.h>
#include <gst/rtp/gstrtpbuffer.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace simaai::neat::pipeline_internal {
namespace {
using Clock = std::chrono::steady_clock;
constexpr GstClockTime kVideoRtpClockTick = (GST_SECOND + 89999) / 90000;

GQuark controller_key() {
  static const GQuark key = g_quark_from_static_string("neat-rtsp-reconnect");
  return key;
}

GQuark source_bin_key() {
  static const GQuark key = g_quark_from_static_string("neat-rtsp-source-bin");
  return key;
}

class RtspReconnectController {
  struct RtpPlaybackClock {
    guint64 start;
    guint64 timestamp;
    int rate;
  };

  struct Source {
    RtspReconnectSource settings;
    GstElement* bin = nullptr;
    GstElement* source = nullptr;
    GstElement* handoff = nullptr;
    GstBus* message_bus = nullptr;
    GstPad* boundary = nullptr;
    GstPad* rtp_sink = nullptr;
    GstPad* output = nullptr;
    gulong activity_probe = 0;
    gulong boundary_probe = 0;
    gulong pad_added = 0;
    std::atomic<Clock::time_point> last_activity{};
    std::atomic<bool> awaiting_media{false};
    std::atomic<GstClockTime> playback_stop{GST_CLOCK_TIME_NONE};
    std::atomic<GstClockTime> frame_period{0};
    std::atomic<bool> reached_playback_stop{false};
    std::optional<RtpPlaybackClock> rtp_playback;
    bool failed = false; // Protected by the controller mutex.
    std::atomic<bool> resetting{false};
    std::atomic<bool> exhausted{false};
    Clock::time_point next_attempt{};
    std::optional<PullError> close_error;
    int retries = 0;
    std::string reason;
    RtspReconnectController* owner = nullptr;

    Clock::time_point inactivity_deadline(Clock::time_point now, std::chrono::seconds interval) {
      if (interval.count() == 0)
        return Clock::time_point::max();
      const auto due = last_activity.load() + interval;
      if (now < due)
        return due;
      // A chain call holds this sink pad's stream lock until downstream accepts the packet.
      // Give the reader another interval when it is applying backpressure.
      if (!GST_PAD_STREAM_TRYLOCK(rtp_sink)) {
        last_activity.store(now);
        return now + interval;
      }
      GST_PAD_STREAM_UNLOCK(rtp_sink);
      return last_activity.load() + interval;
    }

    void notify(SourceStatus status) const {
      if (settings.events)
        settings.events->push({settings.label, status});
    }
    void interrupt_encoded_push(bool interrupted) const {
      if (settings.interrupt_encoded_push)
        settings.interrupt_encoded_push->store(interrupted);
    }
    ~Source() {
      if (message_bus)
        gst_bus_set_sync_handler(message_bus, forward_bin_message, bin, nullptr);
      if (boundary_probe)
        gst_pad_remove_probe(boundary, boundary_probe);
      if (activity_probe)
        gst_pad_remove_probe(rtp_sink, activity_probe);
      if (pad_added)
        g_signal_handler_disconnect(source, pad_added);
      gst_clear_object(&message_bus);
      gst_clear_object(&boundary);
      gst_clear_object(&rtp_sink);
      gst_clear_object(&output);
      gst_clear_object(&handoff);
      gst_clear_object(&source);
      gst_clear_object(&bin);
    }
  };

public:
  RtspReconnectController(GstElement* pipeline, const std::vector<RtspReconnectSource>& settings) {
    for (const auto& spec : settings) {
      auto slot = std::make_unique<Source>();
      slot->settings = spec;
      slot->owner = this;
      slot->bin = gst_bin_get_by_name(GST_BIN(pipeline), spec.bin_name.c_str());
      slot->source = gst_bin_get_by_name(GST_BIN(pipeline), spec.source_name.c_str());
      g_autoptr(GstElement) boundary =
          gst_bin_get_by_name(GST_BIN(pipeline), spec.boundary_name.c_str());
      if (boundary)
        slot->boundary = gst_element_get_static_pad(boundary, "src");
      if (!slot->bin || !slot->source || !slot->boundary)
        throw std::runtime_error("RTSP reconnect: source boundary is missing for " +
                                 spec.source_name);
      g_object_set_qdata(G_OBJECT(slot->bin), source_bin_key(), GINT_TO_POINTER(1));
      if (!spec.handoff_name.empty()) {
        slot->handoff = gst_bin_get_by_name(GST_BIN(pipeline), spec.handoff_name.c_str());
        if (!slot->handoff)
          throw std::runtime_error("RTSP reconnect: output handoff missing for " +
                                   spec.source_name);
      }
      gst_element_foreach_src_pad(
          slot->bin,
          +[](GstElement*, GstPad* pad, gpointer data) -> gboolean {
            static_cast<Source*>(data)->output = GST_PAD(gst_object_ref(pad));
            return FALSE;
          },
          slot.get());
      if (!slot->output)
        throw std::runtime_error("RTSP reconnect: source bin has no output");
      // Async scheduling can insert a queue immediately after rtspsrc.
      // Its first dynamic RTP pad will link to this exact entry on each restart.
      slot->rtp_sink = gst_bin_find_unlinked_pad(GST_BIN(slot->bin), GST_PAD_SINK);
      if (!slot->rtp_sink)
        throw std::runtime_error("RTSP reconnect: RTP input boundary is missing");
      if (spec.interval_sec > 0) {
        slot->activity_probe = gst_pad_add_probe(
            slot->rtp_sink,
            static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
                                         GST_PAD_PROBE_TYPE_BUFFER_LIST),
            +[](GstPad*, GstPadProbeInfo*, gpointer data) {
              static_cast<Source*>(data)->last_activity.store(Clock::now(),
                                                              std::memory_order_relaxed);
              return GST_PAD_PROBE_OK;
            },
            slot.get(), nullptr);
      }
      const auto probe_types = GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM |
                               GST_PAD_PROBE_TYPE_EVENT_FLUSH | GST_PAD_PROBE_TYPE_BUFFER;
      slot->boundary_probe =
          gst_pad_add_probe(slot->boundary, static_cast<GstPadProbeType>(probe_types),
                            boundary_probe, slot.get(), nullptr);
      slot->pad_added =
          g_signal_connect(slot->source, "pad-added", G_CALLBACK(source_pad_added), slot.get());
      // Intercept connection errors before GstBin aborts its state transition.
      // Other messages still go through the ordinary bin's message handler.
      slot->message_bus = gst_element_get_bus(slot->source);
      gst_bus_set_sync_handler(slot->message_bus, source_message, slot.get(), nullptr);
      sources_.push_back(std::move(slot));
    }
  }

  ~RtspReconnectController() {
    stop();
  }

  void start() {
    std::lock_guard lock(mutex_);
    if (started_ || stopping_.load())
      return;
    started_ = true;
    const auto now = Clock::now();
    for (const auto& slot : sources_) {
      slot->last_activity.store(now);
      if (slot->settings.interval_sec || slot->failed)
        ensure_worker();
    }
  }

  void stop() {
    std::lock_guard<std::mutex> lock(stop_mutex_);
    {
      std::lock_guard state_lock(mutex_);
      stopping_.store(true);
      for (const auto& slot : sources_)
        slot->interrupt_encoded_push(true);
    }
    cv_.notify_all();
    if (worker_.joinable())
      worker_.join();
  }

  std::optional<PullError> close_detail() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Fused branches close their own outputs. A pipeline-level EOS belongs
    // to all producers; never attribute it to one lost peer.
    if (sources_.size() == 1)
      return sources_.front()->close_error;
    return std::nullopt;
  }

private:
  // Caller holds mutex_. Healthy sources with retries disabled need no timer thread.
  void ensure_worker() {
    if (!worker_.joinable())
      worker_ = std::thread([this] { run(); });
  }

  static void source_pad_added(GstElement*, GstPad* pad, gpointer data) {
    auto& slot = *static_cast<Source*>(data);
    // gst_parse's delayed link may be gone after a failed first connection.
    if (!gst_pad_is_linked(pad) && !gst_pad_is_linked(slot.rtp_sink))
      gst_pad_link(pad, slot.rtp_sink);
  }

  static GstClockTime rtp_playback_position(RtpPlaybackClock& clock, GstBuffer* buffer) {
    GstRTPBuffer packet = GST_RTP_BUFFER_INIT;
    if (!gst_rtp_buffer_map(buffer, GST_MAP_READ, &packet))
      return GST_CLOCK_TIME_NONE;
    const bool frame_end = gst_rtp_buffer_get_marker(&packet);
    const auto timestamp = gst_rtp_buffer_get_timestamp(&packet);
    gst_rtp_buffer_unmap(&packet);
    const auto position = gst_rtp_buffer_ext_timestamp(&clock.timestamp, timestamp);
    if (!frame_end || position < clock.start)
      return GST_CLOCK_TIME_NONE;
    return gst_util_uint64_scale(position - clock.start, GST_SECOND, clock.rate);
  }

  static void set_rtp_playback_range(Source& slot, const GstStructure* caps) {
    slot.rtp_playback.reset();
    slot.reached_playback_stop.store(false);
    slot.playback_stop.store(GST_CLOCK_TIME_NONE);
    guint64 start = 0, stop = 0;
    guint clock_base = 0;
    int clock_rate = 0;
    if (g_strcmp0(gst_structure_get_string(caps, "media"), "video") != 0 ||
        !gst_structure_get_uint64(caps, "npt-start", &start) ||
        !gst_structure_get_uint64(caps, "npt-stop", &stop) || !GST_CLOCK_TIME_IS_VALID(stop) ||
        stop <= start || !gst_structure_get_uint(caps, "clock-base", &clock_base) ||
        !gst_structure_get_int(caps, "clock-rate", &clock_rate) || clock_rate <= 0)
      return;
    guint64 timestamp = GST_CLOCK_TIME_NONE;
    const auto base = gst_rtp_buffer_ext_timestamp(&timestamp, clock_base);
    slot.rtp_playback = RtpPlaybackClock{base, timestamp, clock_rate};
    slot.playback_stop.store(stop - start);
  }

  static GstPadProbeReturn boundary_probe(GstPad*, GstPadProbeInfo* info, gpointer data) {
    auto& slot = *static_cast<Source*>(data);
    if (slot.owner->stopping_.load() || slot.exhausted.load())
      return GST_PAD_PROBE_OK;
    if (GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) {
      if (slot.resetting.load())
        return GST_PAD_PROBE_DROP;
      const auto stop = slot.playback_stop.load();
      if (GST_CLOCK_TIME_IS_VALID(stop) && !slot.reached_playback_stop.load()) {
        auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
        const auto pts = slot.rtp_playback ? rtp_playback_position(*slot.rtp_playback, buffer)
                                           : GST_BUFFER_PTS(buffer);
        const auto duration = GST_BUFFER_DURATION(buffer);
        if (GST_CLOCK_TIME_IS_VALID(pts)) {
          const auto remaining = pts < stop ? stop - pts : 0;
          // RTSP frames such as MJPEG can carry PTS without a duration.
          const auto covered =
              GST_CLOCK_TIME_IS_VALID(duration) ? duration : slot.frame_period.load();
          // A frame end can round down when converting between RTP and nanoseconds.
          if (remaining <= covered || remaining - covered <= kVideoRtpClockTick)
            slot.reached_playback_stop.store(true);
        }
      }
      if (slot.awaiting_media.exchange(false)) {
        GstBuffer* buffer = gst_buffer_make_writable(GST_PAD_PROBE_INFO_BUFFER(info));
        GST_BUFFER_FLAG_SET(buffer, GST_BUFFER_FLAG_DISCONT);
        GST_PAD_PROBE_INFO_DATA(info) = buffer;
        std::lock_guard lock(slot.owner->mutex_);
        if (!slot.failed && !slot.resetting.load() && !slot.exhausted.load()) {
          slot.retries = 0;
          slot.next_attempt = {};
          slot.notify(SourceStatus::Recovered);
        }
      }
      return GST_PAD_PROBE_OK;
    }
    GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
    switch (GST_EVENT_TYPE(event)) {
    case GST_EVENT_CAPS: {
      GstCaps* caps = nullptr;
      gst_event_parse_caps(event, &caps);
      int numerator = 0, denominator = 0;
      const auto* structure = gst_caps_get_structure(caps, 0);
      gst_structure_get_fraction(structure, "framerate", &numerator, &denominator);
      if (gst_structure_has_name(structure, "application/x-rtp")) {
        set_rtp_playback_range(slot, structure);
        if (slot.rtp_playback && numerator <= 0) {
          if (const char* rate = gst_structure_get_string(structure, "a-framerate")) {
            char* end = nullptr;
            const double fps = g_ascii_strtod(rate, &end);
            if (*end == '\0' && fps > 0 && fps <= G_MAXINT)
              gst_util_double_to_fraction(fps, &numerator, &denominator);
          }
        }
      }
      if (numerator > 0) {
        slot.frame_period.store(gst_util_uint64_scale_round(GST_SECOND, denominator, numerator));
      } else {
        slot.frame_period.store(0);
      }
      return GST_PAD_PROBE_OK;
    }
    case GST_EVENT_SEGMENT: {
      // Only the depayloader translates the finite RTSP range into a segment stop.
      slot.reached_playback_stop.store(false);
      if (slot.rtp_playback)
        return GST_PAD_PROBE_OK;
      const GstSegment* segment = nullptr;
      gst_event_parse_segment(event, &segment);
      slot.playback_stop.store(segment->format == GST_FORMAT_TIME ? segment->stop
                                                                  : GST_CLOCK_TIME_NONE);
      return GST_PAD_PROBE_OK;
    }
    case GST_EVENT_EOS:
      if (slot.reached_playback_stop.load() && slot.owner->finish_playback(slot))
        return GST_PAD_PROBE_OK;
      if (!slot.resetting.load())
        slot.owner->failure(slot, "source reached end of stream");
      return GST_PAD_PROBE_DROP;
    case GST_EVENT_FLUSH_START:
    case GST_EVENT_FLUSH_STOP:
      return slot.resetting.load() ? GST_PAD_PROBE_DROP : GST_PAD_PROBE_OK;
    default:
      return GST_PAD_PROBE_OK;
    }
  }

  static GstBusSyncReply forward_bin_message(GstBus*, GstMessage* message, gpointer data) {
    auto* bin = GST_BIN(data);
    GST_BIN_GET_CLASS(bin)->handle_message(bin, message);
    return GST_BUS_DROP;
  }

  static bool is_connection_error(int code) {
    return code == GST_RESOURCE_ERROR_READ || code == GST_RESOURCE_ERROR_WRITE ||
           code == GST_RESOURCE_ERROR_OPEN_READ || code == GST_RESOURCE_ERROR_OPEN_READ_WRITE ||
           code == GST_RESOURCE_ERROR_NOT_FOUND;
  }

  bool finish_playback(Source& source) {
    {
      std::lock_guard lock(mutex_);
      if (stopping_.load() || source.exhausted.load() || source.resetting.load() || source.failed)
        return false;
      source.exhausted.store(true);
      ++generation_;
    }
    cv_.notify_one();
    if (source.settings.on_closed) {
      PullError ended;
      ended.code = error_codes::kSourceEnded;
      ended.message = "RTSP playback reached the end of its advertised range";
      source.settings.on_closed(ended);
    }
    return true;
  }

  static GstBusSyncReply source_message(GstBus* bus, GstMessage* message, gpointer data) {
    auto& slot = *static_cast<Source*>(data);
    auto& owner = *slot.owner;
    const auto type = GST_MESSAGE_TYPE(message);
    if (!owner.stopping_.load() && (type == GST_MESSAGE_ERROR || type == GST_MESSAGE_WARNING) &&
        GST_MESSAGE_SRC(message) == GST_OBJECT(slot.source)) {
      g_autoptr(GError) error = nullptr;
      g_autofree gchar* debug = nullptr;
      if (type == GST_MESSAGE_ERROR)
        gst_message_parse_error(message, &error, nullptr);
      else
        gst_message_parse_warning(message, &error, &debug);
      const bool server_closed = debug && g_strstr_len(debug, -1, "server closed the connection");
      // rtspsrc reports a server EOF as RESOURCE/READ warning. Other
      // warnings (including UDP transport fallback) remain diagnostic.
      if (error && error->domain == GST_RESOURCE_ERROR &&
          ((server_closed && error->code == GST_RESOURCE_ERROR_READ) ||
           (type == GST_MESSAGE_ERROR && is_connection_error(error->code)))) {
        // For finite playback, classify the following EOS after the queued media arrives.
        if (!server_closed || !GST_CLOCK_TIME_IS_VALID(slot.playback_stop.load()))
          owner.failure(slot, sanitize_gst_diagnostic_text(error->message));
        gst_message_unref(message);
        return GST_BUS_DROP;
      }
    }
    return forward_bin_message(bus, message, slot.bin);
  }

  void failure(Source& source, std::string reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_.load() || source.exhausted.load() || source.resetting.load() || source.failed)
      return;
    source.failed = true;
    source.reason = std::move(reason);
    if (started_)
      ensure_worker();
    ++generation_;
    cv_.notify_one();
  }

  void run() {
    std::unique_lock lock(mutex_);
    while (!stopping_.load()) {
      const auto generation = generation_;
      auto next = Clock::time_point::max();
      for (const auto& entry : sources_) {
        auto& slot = *entry;
        if (slot.exhausted.load())
          continue;
        const auto interval = std::chrono::seconds(slot.settings.interval_sec);
        const auto now = Clock::now();
        const auto due = slot.failed ? slot.next_attempt : slot.inactivity_deadline(now, interval);
        if (now < due) {
          next = std::min(next, due);
          continue;
        }
        if (!slot.failed)
          slot.reason = "no media received";
        const bool terminal = interval.count() == 0 || slot.retries == slot.settings.attempts;
        if (terminal) {
          slot.close_error = PullError{};
          slot.close_error->source = slot.settings.label;
          slot.close_error->code = error_codes::kRtspConnectionFailed;
          slot.close_error->message = "RTSP source " + slot.settings.label + ": " + slot.reason;
          slot.exhausted.store(true);
          slot.notify(SourceStatus::Disconnected);
        } else {
          if (slot.retries == 0)
            slot.notify(SourceStatus::Reconnecting);
          slot.awaiting_media.store(false);
          slot.next_attempt = now + interval;
          ++slot.retries;
          next = std::min(next, slot.next_attempt);
        }
        // The source state change joins its streaming task. Let a blocked
        // EveryFrame tap leave the queue before waiting for that task.
        slot.interrupt_encoded_push(true);
        slot.resetting.store(true);
        slot.failed = false;
        lock.unlock(); // GStreamer can synchronously deliver messages during state changes.
        reset(slot, terminal);
        lock.lock();
        if (stopping_.load())
          return;
      }
      if (!stopping_.load())
        cv_.wait_until(lock, next, [&] { return stopping_.load() || generation_ != generation; });
    }
  }

  void reset(Source& slot, bool terminal) {
    gst_element_set_locked_state(slot.bin, TRUE);
    // A lossless reader may hold the handoff's downstream task. Release only
    // its private pending buffer so the old source task can finish its push.
    // Setting the capacity wakes a producer already asleep on the full queue.
    if (slot.handoff)
      g_object_set(slot.handoff, "leaky", 2, "max-size-buffers", 1U, nullptr);
    gst_element_set_state(slot.bin, GST_STATE_NULL);
    slot.rtp_playback.reset();
    slot.playback_stop.store(GST_CLOCK_TIME_NONE);
    slot.frame_period.store(0);
    slot.reached_playback_stop.store(false);
    if (slot.handoff)
      g_object_set(slot.handoff, "leaky", 0, nullptr);
    if (stopping_.load())
      return;
    if (terminal) {
      if (slot.settings.on_closed)
        slot.settings.on_closed(*slot.close_error);
      g_autoptr(GstPad) peer = gst_pad_get_peer(slot.output);
      g_autoptr(GstElement) downstream = peer ? gst_pad_get_parent_element(peer) : nullptr;
      if (downstream) {
        // EOS can wait for preroll. Keep the worker available to stop other sources.
        gst_element_call_async(
            downstream,
            +[](GstElement*, gpointer pad) {
              gst_pad_send_event(GST_PAD(pad), gst_event_new_eos());
            },
            g_steal_pointer(&peer), +[](gpointer pad) { gst_object_unref(pad); });
      }
      return;
    }
    {
      std::lock_guard lock(mutex_);
      if (stopping_.load())
        return;
      slot.interrupt_encoded_push(false);
    }
    slot.last_activity.store(Clock::now());
    slot.awaiting_media.store(true);
    slot.resetting.store(false);
    gst_element_set_state(slot.bin, GST_STATE_PLAYING);
    gst_element_set_locked_state(slot.bin, FALSE);
  }

  std::vector<std::unique_ptr<Source>> sources_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;

  bool started_ = false;
  unsigned generation_ = 0;
  std::mutex stop_mutex_;
  std::condition_variable cv_;
  std::thread worker_;
};

RtspReconnectController* controller(GstElement* pipeline) {
  return pipeline ? static_cast<RtspReconnectController*>(
                        g_object_get_qdata(G_OBJECT(pipeline), controller_key()))
                  : nullptr;
}
} // namespace

bool is_rtsp_reconnect_bin(GstElement* element) {
  return g_object_get_qdata(G_OBJECT(element), source_bin_key()) != nullptr;
}

void attach_rtsp_reconnect(GstElement* pipeline, const std::vector<RtspReconnectSource>& sources) {
  if (sources.empty())
    return;
  auto owner = std::make_unique<RtspReconnectController>(pipeline, sources);
  g_object_set_qdata_full(
      G_OBJECT(pipeline), controller_key(), owner.release(),
      +[](gpointer data) { delete static_cast<RtspReconnectController*>(data); });
}

void start_rtsp_reconnect(GstElement* pipeline) {
  if (auto* owner = controller(pipeline))
    owner->start();
}

void stop_rtsp_reconnect(GstElement* pipeline) {
  if (auto* owner = controller(pipeline))
    owner->stop();
}

std::optional<PullError> rtsp_reconnect_close_detail(GstElement* pipeline) {
  if (auto* owner = controller(pipeline))
    return owner->close_detail();
  return std::nullopt;
}
} // namespace simaai::neat::pipeline_internal
