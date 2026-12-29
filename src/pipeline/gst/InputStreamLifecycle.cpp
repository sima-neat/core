#include "pipeline/internal/RtspReconnect.h"
#include "InputStreamInternal.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/GstErrorNormalizer.h"

namespace simaai::neat {
namespace {

void release_input_stream_resources_once(InputStream::State& state) {
  if (state.resources_released.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  state.lifetime_token.reset();
  if (state.pending_buffer) {
    release_input_buffer(state.pending_buffer, "InputStream::close:pending_buffer");
    state.pending_buffer = nullptr;
    state.pending_spec.reset();
    state.pending_alloc_ns = 0;
    state.pending_map_ns = 0;
    state.pending_copy_ns = 0;
  }
  if (state.reusable_buffer) {
    release_input_buffer(state.reusable_buffer, "InputStream::close:reusable_buffer");
    state.reusable_buffer = nullptr;
    state.reusable_bytes = 0;
  }
  if (state.current_caps) {
    gst_caps_unref(state.current_caps);
    state.current_caps = nullptr;
  }
  if (state.appsrc) {
    gst_object_unref(state.appsrc);
    state.appsrc = nullptr;
  }
  if (state.appsink) {
    gst_object_unref(state.appsink);
    state.appsink = nullptr;
  }
  // Under the teardown lock, as stop() releases it: acquire_pipeline_ref() must not race this.
  std::lock_guard<std::mutex> lock(state.pipeline_mu);
  if (state.pipeline) {
    if (!state.teardown_started.exchange(true)) {
      GstElement* pipeline = state.pipeline;
      state.pipeline = nullptr;
      pipeline_internal::stop_and_unref_no_flush(pipeline, state.opt.teardown_policy);
    } else {
      state.pipeline = nullptr;
    }
  }
}

// A non-live pipeline has no running time until its first frame prerolled the sink: a frame
// pushed before that is stamped here, when it leaves the queue.
GstPadProbeReturn stamp_untimed_on_dequeue(GstPad* pad, GstPadProbeInfo* info, gpointer data) {
  auto& handoff = **static_cast<std::shared_ptr<InputUntimedHandoff>*>(data);
  GstElement* appsrc = GST_PAD_PARENT(pad);
  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  const bool stamped = stamp_untimed_non_live(appsrc, handoff, &buffer, false);
  // make_writable consumed the probe's reference: the slot holds the result, even null.
  GST_PAD_PROBE_INFO_DATA(info) = buffer;
  if (stamped) {
    return GST_PAD_PROBE_OK;
  }
  GST_ELEMENT_ERROR(appsrc, STREAM, FAILED,
                    ("Input: could not copy a shared frame without PTS and DTS to give it a time; "
                     "pass pts_ns, or set InputOptions.do_timestamp to false"),
                    (nullptr));
  GST_PAD_PROBE_INFO_FLOW_RETURN(info) = GST_FLOW_ERROR;
  return GST_PAD_PROBE_HANDLED;
}

} // namespace

InputStream InputStream::create(GstElement* pipeline, GstElement* appsrc, GstElement* appsink,
                                const SampleSpec& spec, const InputOptions& src_opt,
                                const InputStreamOptions& opt, std::shared_ptr<DiagCtx> diag,
                                std::shared_ptr<void> guard) {
  auto state = std::make_shared<State>();
  state->pipeline = pipeline;
  state->appsrc = appsrc;
  state->appsink = appsink;
  state->src_opt = src_opt;
  state->opt = opt;
  state->dynamic_capability = opt.dynamic_capability;
  state->shape_policy = opt.shape_policy;
  state->shape_limits = opt.shape_limits;
  state->byte_guard_origin = opt.byte_guard_origin;
  state->allow_ingress_cvu_format_renegotiation = opt.allow_ingress_cvu_format_renegotiation;
  state->allow_dynamic_growth =
      (state->dynamic_capability != InputStreamOptions::DynamicCapability::StaticOnly) &&
      (state->shape_policy != InputStreamOptions::ShapePolicy::LockedByCapsOverride);
  state->max_input_bytes_guard = opt.max_input_bytes;
  state->diag = std::move(diag);
  state->guard = std::move(guard);
  state->lifetime_token = std::make_shared<int>(0);
  if (opt.holder_loan_credits > 0) {
    state->holder_loan_gate =
        std::make_shared<pipeline_internal::HolderLoanGate>(opt.holder_loan_credits);
  }
  state->timing_enabled = opt.enable_timings;
  state->current_key = spec.caps_key;
  state->last_spec = spec;
  GstCaps* caps = caps_from_spec(spec);
  state->current_caps = gst_caps_ref(caps);
  if (spec.kind == SampleMediaKind::RawVideo) {
    gst_video_info_from_caps(&state->current_vinfo, caps);
  } else if (spec.kind == SampleMediaKind::Tensor) {
    state->current_tensor_spec = spec;
  }
  gst_caps_unref(caps);
  if (state->max_input_bytes_guard > 0 &&
      spec.required_bytes_actual > state->max_input_bytes_guard) {
    std::ostringstream msg;
    msg << "InputStream::create: initial input exceeds max_input_bytes"
        << " (required=" << spec.required_bytes_actual
        << ", max_input_bytes=" << state->max_input_bytes_guard << ")";
    throw std::runtime_error(msg.str());
  }
  state->alloc_bytes = spec.required_bytes_actual;

  if (appsrc) {
    gboolean configured = FALSE;
    gboolean live = TRUE;
    g_object_get(appsrc, "do-timestamp", &configured, "is-live", &live, nullptr);
    state->src_opt.do_timestamp = src_opt.do_timestamp && configured;
    if (configured) {
      // BaseSrc can add a competing DTS even when the caller supplied PTS.
      g_object_set(appsrc, "do-timestamp", FALSE, nullptr);
    }
    if (state->src_opt.do_timestamp && !live) {
      using Handoff = std::shared_ptr<InputUntimedHandoff>;
      state->untimed_handoff = std::make_shared<InputUntimedHandoff>();
      GstPad* pad = gst_element_get_static_pad(appsrc, "src");
      gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, stamp_untimed_on_dequeue,
                        new Handoff(state->untimed_handoff),
                        [](gpointer data) { delete static_cast<Handoff*>(data); });
      gst_object_unref(pad);
    }
  }

  return InputStream(std::move(state));
}

InputStream::InputStream(std::shared_ptr<State> state) : state_(std::move(state)) {}

InputStream::InputStream(InputStream&& other) noexcept : state_(std::move(other.state_)) {}

InputStream& InputStream::operator=(InputStream&& other) noexcept {
  if (this != &other) {
    close();
    state_ = std::move(other.state_);
  }
  return *this;
}

InputStream::~InputStream() {
  close();
}

InputStream::operator bool() const noexcept {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  return state && state->pipeline;
}

bool InputStream::can_push() const noexcept {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  return state && state->appsrc;
}

bool InputStream::can_pull() const noexcept {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  return state && state->appsink;
}

bool InputStream::running() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  return state && state->running.load();
}

bool InputStream::reached_eos() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  return state && state->eos_seen.load();
}

std::optional<PullError> InputStream::source_close_detail() const {
  GstElement* pipeline = acquire_pipeline_ref();
  auto detail = pipeline_internal::rtsp_reconnect_close_detail(pipeline);
  if (pipeline)
    gst_object_unref(pipeline);
  return detail;
}

std::string InputStream::last_error() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return {};
  std::lock_guard<std::mutex> lock(state->error_mu);
  return state->terminal_error.has_value() ? state->terminal_error->message : std::string{};
}

std::optional<PullError> InputStream::last_error_detail() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return std::nullopt;
  std::lock_guard<std::mutex> lock(state->error_mu);
  return state->terminal_error;
}

InputStreamStats InputStream::stats() const {
  InputStreamStats out;
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return out;
  out.push_count = state->push_count.load();
  out.push_failures = state->push_failures.load();
  out.pull_count = state->pull_count.load();
  out.poll_count = state->poll_count.load();
  out.dropped_frames = state->dropped_frames.load();
  out.renegotiations = state->renegotiations.load();
  out.alloc_grows = state->alloc_grows.load();
  out.growth_blocked = state->growth_blocked.load();
  out.renegotiation_blocked = state->renegotiation_blocked.load();
  const auto avg_us = [](std::uint64_t total_ns, std::uint64_t count) -> double {
    if (count == 0)
      return 0.0;
    return static_cast<double>(total_ns) / static_cast<double>(count) / 1000.0;
  };
  out.avg_alloc_us = avg_us(state->alloc_ns.load(), out.push_count);
  out.avg_map_us = avg_us(state->map_ns.load(), out.push_count);
  out.avg_copy_us = avg_us(state->copy_ns.load(), out.push_count);
  out.avg_push_us = avg_us(state->push_ns.load(), out.push_count);
  out.avg_pull_wait_us = avg_us(state->pull_wait_ns.load(), out.pull_count);
  out.avg_decode_us = avg_us(state->decode_ns.load(), out.pull_count);
  return out;
}

std::string InputStream::diagnostics_summary() const {
  const auto diag = diag_ctx();
  if (!diag)
    return {};
  std::ostringstream oss;
  if (!diag->pipeline_string.empty()) {
    oss << "Pipeline:\n" << diag->redacted_pipeline_string() << "\n";
  }
  const std::string boundary = pipeline_internal::boundary_summary(diag);
  if (!boundary.empty())
    oss << boundary;
  const std::string stages = pipeline_internal::stage_timing_summary(diag);
  if (!stages.empty())
    oss << stages;
  const std::string elements = pipeline_internal::element_timing_summary(diag);
  if (!elements.empty())
    oss << elements;
  if (inputstream_debug_enabled()) {
    GraphReport rep = diag->snapshot_basic();
    if (!rep.bus.empty()) {
      oss << "Bus:\n";
      const size_t max_lines = std::min<size_t>(rep.bus.size(), 10);
      for (size_t i = 0; i < max_lines; ++i) {
        const auto& msg = rep.bus[i];
        oss << "  - [" << msg.type << "] " << msg.src << ": " << msg.detail << "\n";
      }
    }
  }
  return oss.str();
}

std::shared_ptr<DiagCtx> InputStream::diag_ctx() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return {};
  return state->diag;
}

std::optional<pipeline_internal::InputStreamTeardownPolicy>
InputStream::effective_teardown_policy() const noexcept {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return std::nullopt;
  // This field is fixed by create(); close may release State, not change its
  // policy. Retaining the snapshot follows diag_ctx()'s existing lifetime rule.
  return state->opt.teardown_policy;
}

GstElement* InputStream::pipeline_handle() const {
  if (!state_)
    return nullptr;
  return state_->pipeline;
}

GstElement* InputStream::acquire_pipeline_ref() const {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return nullptr;
  std::lock_guard<std::mutex> lock(state->pipeline_mu);
  if (!state->pipeline || state->teardown_started.load())
    return nullptr;
  return GST_ELEMENT(gst_object_ref(state->pipeline));
}

void InputStream::set_on_caps_change(std::function<void(const SampleSpec&, const SampleSpec&)> cb) {
  if (!state_)
    return;
  state_->on_caps_change = std::move(cb);
}

void InputStream::start(std::function<void(Sample)> on_output,
                        std::function<void()> on_downstream_eos) {
  if (!state_ || !state_->pipeline) {
    throw std::runtime_error("InputStream::start: stream is closed");
  }
  {
    std::lock_guard<std::mutex> lock(state_->stop_mu);
    state_->stop_started.store(false);
  }
  if (!state_->appsink) {
    throw std::runtime_error("InputStream::start: appsink not available (no Output)");
  }
  if (state_->running.load()) {
    throw std::runtime_error("InputStream::start: stream already running");
  }
  if (state_->opt.reuse_input_buffer) {
    std::fprintf(stderr,
                 "[WARN] InputStream::start: reuse_input_buffer is unsafe for async streams; "
                 "disabling to avoid data races.\n");
    state_->opt.reuse_input_buffer = false;
  }
  state_->callback = std::move(on_output);
  state_->stop_requested.store(false);
  state_->worker_done.store(false);
  state_->eos_seen.store(false);
  state_->teardown_on_exit.store(false);
  state_->use_callbacks = inputstream_use_appsink_callbacks_enabled();
  state_->cb_eos.store(false);
  state_->cb_queue_max =
      state_->opt.explicit_public_output_options && state_->opt.appsink_max_buffers <= 0
          ? 0U
          : std::max<std::size_t>(1, state_->opt.appsink_max_buffers);
  state_->running.store(true);

  auto st = state_;
  st->worker = std::thread([st, on_downstream_eos = std::move(on_downstream_eos)]() {
    const int worker_poll_ms = (st->opt.worker_poll_ms > 0) ? st->opt.worker_poll_ms
                                                            : inputstream_worker_poll_ms_default();
    const bool timings = st->timing_enabled;
    auto cb = st->callback;
    try {
      if (st->use_callbacks && st->appsink) {
        st->cb_handlers = GstAppSinkCallbacks{
            appsink_eos,
            appsink_new_preroll,
            appsink_new_sample,
        };
        st->cb_ctx = std::make_unique<InputStream::State::CallbackCtx>();
        st->cb_ctx->st = st;
        gst_app_sink_set_callbacks(GST_APP_SINK(st->appsink), &st->cb_handlers, st->cb_ctx.get(),
                                   nullptr);
      }
      while (!st->stop_requested.load()) {
        if (st->teardown_started.load() || !st->pipeline || !st->appsink) {
          break;
        }
        std::chrono::steady_clock::time_point t_wait_start{};
        if (timings)
          t_wait_start = std::chrono::steady_clock::now();
        bool eos_seen = false;
        std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(nullptr, gst_sample_unref);
        if (st->use_callbacks) {
          {
            std::unique_lock<std::mutex> lock(st->cb_mu);
            if (st->cb_queue.empty() && !st->stop_requested.load() && !st->cb_eos.load()) {
              st->cb_cv.wait_for(lock, std::chrono::milliseconds(worker_poll_ms));
            }
            if (!st->cb_queue.empty()) {
              sample.reset(st->cb_queue.front());
              st->cb_queue.pop_front();
              st->cb_cv.notify_one();
            } else if (st->cb_eos.load()) {
              eos_seen = true;
            }
          }
          if (!sample) {
            if (!st->teardown_started.load() && st->pipeline) {
              GstCallGuard guard(*st);
              pipeline_internal::throw_if_bus_error(st->pipeline, st->diag, "InputStream::start");
              pipeline_internal::drain_bus(st->pipeline, st->diag, "InputStream::start", &eos_seen);
            }
          }
        } else {
          if (!st->teardown_started.load() && st->pipeline && st->appsink) {
            GstCallGuard guard(*st);
            auto sample_opt = pipeline_internal::try_pull_sample_sliced(
                st->pipeline, st->appsink, worker_poll_ms, st->diag, "InputStream::start",
                &eos_seen);
            if (sample_opt.has_value()) {
              sample.reset(sample_opt.value());
            }
          }
        }
        std::chrono::steady_clock::time_point t_wait_end{};
        if (timings)
          t_wait_end = std::chrono::steady_clock::now();
        if (timings) {
          st->poll_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (!sample) {
          bool sink_eos = false;
          if (!st->teardown_started.load() && st->appsink) {
            GstCallGuard guard(*st);
            sink_eos = gst_app_sink_is_eos(GST_APP_SINK(st->appsink));
          }
          if (eos_seen || sink_eos) {
            // A queue posts its flow ERROR before forwarding a queued EOS, so one may still be
            // pending after the bus check above; surface it rather than end as a clean EOS.
            if (!st->teardown_started.load() && st->pipeline) {
              GstCallGuard guard(*st);
              pipeline_internal::throw_if_bus_error(st->pipeline, st->diag, "InputStream::start");
            }
            if (on_downstream_eos && st->appsrc && !st->eos_sent.load() &&
                !st->stop_requested.load() && !st->teardown_started.load()) {
              on_downstream_eos();
            }
            st->eos_seen.store(true);
            if (eos_debug_enabled()) {
              const char* pipeline_name =
                  st->pipeline ? gst_element_get_name(st->pipeline) : "<null>";
              std::fprintf(stderr, "[INPUTSTREAM] eos_seen=%d sink_eos=%d pipeline=%s\n",
                           static_cast<int>(eos_seen), static_cast<int>(sink_eos), pipeline_name);
            }
            st->stop_requested.store(true);
            break;
          }
          continue;
        }
        if (timings) {
          st->pull_wait_ns.fetch_add(
              static_cast<std::uint64_t>(
                  std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait_end - t_wait_start)
                      .count()),
              std::memory_order_relaxed);
        }
        const std::int64_t inflight = st->inflight.load(std::memory_order_relaxed);
        if (inflight > 0) {
          st->inflight.fetch_sub(1, std::memory_order_relaxed);
        }
        std::chrono::steady_clock::time_point t_decode_start{};
        if (timings)
          t_decode_start = std::chrono::steady_clock::now();
        Sample out = decode_sample_from_inputstream_state(*st, sample.get(), "InputStream::start");
        if (pipeline_or_graph_debug_enabled()) {
          const char* kind = "Unknown";
          if (out.kind == SampleKind::TensorSet)
            kind = "TensorSet";
          else if (out.kind == SampleKind::Bundle)
            kind = "Bundle";
          std::fprintf(
              stderr,
              "[INPUTSTREAM] output kind=%s frame_id=%lld stream_id=%s media=%s format=%s tag=%s\n",
              kind, static_cast<long long>(out.frame_id), out.stream_id.c_str(),
              out.media_type.c_str(), out.format.c_str(), out.payload_tag.c_str());
        }
        std::chrono::steady_clock::time_point t_decode_end{};
        if (timings)
          t_decode_end = std::chrono::steady_clock::now();
        const bool pool_dbg = inputstream_pool_debug_enabled();
        if (pool_dbg) {
          if (out.kind == SampleKind::TensorSet && !out.tensors.empty()) {
            std::size_t gst_tensors = 0;
            for (const auto& tensor : out.tensors) {
              if (tensor.storage && tensor.storage->kind == simaai::neat::StorageKind::GstSample) {
                gst_tensors++;
              }
            }
            const auto& first = out.tensors.front();
            const bool has_holder = first.storage && static_cast<bool>(first.storage->holder);
            std::fprintf(stderr,
                         "[INPUTSTREAM] out tensors=%zu gstsample_tensors=%zu "
                         "first_storage_kind=%d holder=%s\n",
                         out.tensors.size(), gst_tensors,
                         first.storage ? static_cast<int>(first.storage->kind) : -1,
                         has_holder ? "true" : "false");
          }
          GstBuffer* buf = gst_sample_get_buffer(sample.get());
          const guint before = buf ? GST_MINI_OBJECT_REFCOUNT_VALUE(buf) : 0u;
          if (buf) {
            GstSample* sample_ref = gst_sample_ref(sample.get());
            const guint after_sample_ref = GST_MINI_OBJECT_REFCOUNT_VALUE(buf);
            gst_sample_unref(sample_ref);
            const guint after_sample_unref = GST_MINI_OBJECT_REFCOUNT_VALUE(buf);
            std::fprintf(stderr,
                         "[INPUTSTREAM] sample_ref buffer=%p refcnt(before=%u after_ref=%u "
                         "after_unref=%u)\n",
                         static_cast<void*>(buf), before, after_sample_ref, after_sample_unref);
          }
          GstBuffer* buf_ref = buf ? gst_buffer_ref(buf) : nullptr;
          std::fprintf(stderr, "[INPUTSTREAM] before sample_unref buffer=%p refcnt=%u pool=%p\n",
                       static_cast<void*>(buf), before,
                       buf ? static_cast<void*>(buf->pool) : nullptr);
          sample.reset();
          if (buf_ref) {
            const guint after = GST_MINI_OBJECT_REFCOUNT_VALUE(buf_ref);
            std::fprintf(stderr, "[INPUTSTREAM] after sample_unref buffer=%p refcnt=%u pool=%p\n",
                         static_cast<void*>(buf_ref), after,
                         buf_ref ? static_cast<void*>(buf_ref->pool) : nullptr);
            gst_buffer_unref(buf_ref);
          }
        } else {
          sample.reset();
        }
        if (st->stop_requested.load()) {
          break;
        }
        if (timings) {
          st->decode_ns.fetch_add(
              static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             t_decode_end - t_decode_start)
                                             .count()),
              std::memory_order_relaxed);
          st->pull_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (cb)
          cb(std::move(out));
      }
    } catch (const NeatError& e) {
      if (pipeline_or_graph_debug_enabled()) {
        std::fprintf(stderr, "[INPUTSTREAM] worker_error: %s\n", e.what());
      }
      const GraphReport& source_report = e.report();
      const std::string code = source_report.error_code.empty()
                                   ? std::string(error_codes::kInternalPluginFailure)
                                   : source_report.error_code;
      set_stream_error(*st, code, e.what(), source_report);
    } catch (const std::exception& e) {
      if (pipeline_or_graph_debug_enabled()) {
        std::fprintf(stderr, "[INPUTSTREAM] worker_error: %s\n", e.what());
      }
      GraphReport report = st->diag ? st->diag->snapshot_basic() : GraphReport{};
      report.error_code = error_codes::kInternalPluginFailure;
      report.repro_note = "A Neat pipeline stage failed while processing output data.";
      const std::string cause = pipeline_internal::sanitize_gst_diagnostic_text(e.what());
      if (!cause.empty()) {
        report.repro_note += "\n\nCause: " + cause;
      }
      report.repro_note +=
          "\n\n"
          "How to fix:\n"
          "- Stop and restart the pipeline.\n"
          "- Confirm that the pipeline uses supported plugins and a compatible MPK.\n\n"
          "Diagnostic ID: neat.internal_plugin_failure";
      set_stream_error(*st, report.error_code, report.repro_note, std::move(report));
    } catch (...) {
      GraphReport report = st->diag ? st->diag->snapshot_basic() : GraphReport{};
      report.error_code = error_codes::kInternalPluginFailure;
      report.repro_note =
          "A Neat pipeline stage failed unexpectedly.\n\n"
          "How to fix:\n"
          "- Stop and restart the pipeline.\n"
          "- Confirm that the pipeline uses supported plugins and a compatible MPK.\n\n"
          "Diagnostic ID: neat.unknown_plugin_failure";
      set_stream_error(*st, report.error_code, report.repro_note, std::move(report));
    }
    st->running.store(false);
    if (st->teardown_on_exit.load() && st->pipeline) {
      std::lock_guard<std::mutex> lock(st->pipeline_mu);
      if (st->pipeline && !st->teardown_started.exchange(true)) {
        GstElement* pipeline = st->pipeline;
        st->pipeline = nullptr;
        pipeline_internal::stop_and_unref_no_flush(pipeline, st->opt.teardown_policy);
      }
    }
    st->worker_done.store(true, std::memory_order_release);
    if (st->close_requested.load(std::memory_order_acquire)) {
      release_input_stream_resources_once(*st);
    }
  });
}

void InputStream::stop() {
  if (!state_)
    return;
  if (stop_trace_enabled()) {
    std::fprintf(
        stderr, "[STOP] InputStream::stop begin state=%p tid=%zu\n",
        static_cast<void*>(state_.get()),
        static_cast<std::size_t>(std::hash<std::thread::id>{}(std::this_thread::get_id())));
  }
  std::unique_lock<std::mutex> stop_lock(state_->stop_mu);
  if (stop_trace_enabled()) {
    std::fprintf(stderr, "[STOP] InputStream::stop acquired state=%p\n",
                 static_cast<void*>(state_.get()));
  }
  if (state_->stop_started.load()) {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop already_started state=%p\n",
                   static_cast<void*>(state_.get()));
    }
    return;
  }
  state_->stop_started.store(true);
  state_->stop_requested.store(true);
  if (GstElement* pipeline = acquire_pipeline_ref()) {
    pipeline_internal::stop_rtsp_reconnect(pipeline);
    gst_object_unref(pipeline);
  }
  state_->teardown_on_exit.store(false);
  state_->running.store(false);
  GstElement* pipeline_ref = nullptr;
  GstElement* appsrc_ref = nullptr;
  std::unique_ptr<InputStream::State::CallbackCtx> cb_ctx_local;
  std::deque<GstSample*> dropped_samples;
  bool callbacks_active = false;
  {
    std::lock_guard<std::mutex> lock(state_->pipeline_mu);
    if (state_->use_callbacks && state_->pipeline && !state_->teardown_started.load() &&
        state_->appsink) {
      GstAppSinkCallbacks empty{};
      gst_app_sink_set_callbacks(GST_APP_SINK(state_->appsink), &empty, nullptr, nullptr);
      {
        std::lock_guard<std::mutex> qlock(state_->cb_mu);
        dropped_samples.swap(state_->cb_queue);
      }
      state_->cb_eos.store(true);
      cb_ctx_local = std::move(state_->cb_ctx);
      callbacks_active = true;
      state_->cb_cv.notify_all();
    }
    if (state_->pipeline && !state_->teardown_started.load()) {
      pipeline_ref = state_->pipeline;
    }
    if (state_->appsrc) {
      appsrc_ref = state_->appsrc;
    }
  }
  // Unlocked for the same reason as the pipeline teardown below.
  for (GstSample* sample : dropped_samples)
    gst_sample_unref(sample);
  if (callbacks_active) {
    const int timeout_ms = inputstream_cb_stop_timeout_ms();
    if (timeout_ms > 0) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      std::unique_lock<std::mutex> lock(state_->cb_mu);
      while (state_->cb_inflight.load(std::memory_order_acquire) > 0) {
        if (std::chrono::steady_clock::now() >= deadline)
          break;
        state_->cb_cv.wait_for(lock, std::chrono::milliseconds(10));
      }
    }
    if (state_->cb_inflight.load(std::memory_order_acquire) > 0) {
      std::fprintf(stderr, "[INPUTSTREAM] stop: appsink callbacks still in-flight after %dms\n",
                   inputstream_cb_stop_timeout_ms());
      std::terminate();
    }
  }
  // Avoid synchronous flush/EOS events here; they can block while upstream
  // threads hold GStreamer locks. Pipeline teardown will handle flushing.
  if (appsrc_ref) {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop eos state=%p appsrc=%p\n",
                   static_cast<void*>(state_.get()), static_cast<void*>(appsrc_ref));
    }
    bool expected = false;
    if (state_->eos_sent.compare_exchange_strong(expected, true)) {
      GstFlowReturn ret = gst_app_src_end_of_stream(GST_APP_SRC(appsrc_ref));
      (void)ret;
    }
  }
  const bool stop_unblock = inputstream_stop_unblock_enabled();
  if (stop_unblock && appsrc_ref) {
    GstCallGuard guard(*state_);
    g_object_set(G_OBJECT(appsrc_ref), "block", FALSE, nullptr);
    if (inputstream_debug_enabled() || graph_debug_enabled()) {
      std::fprintf(stderr, "[INPUTSTREAM] stop: appsrc block=false\n");
    }
  }
  // Source/live pipelines request bounded synchronous teardown.  Do not send
  // FLUSH_START ahead of their NULL transition: source elements may interpret
  // that event as a runtime restart request and race the state change.  Keep
  // the legacy pre-flush for deferred/appsrc teardown paths.
  const bool stop_flush =
      inputstream_stop_flush_enabled() &&
      state_->opt.teardown_policy == pipeline_internal::InputStreamTeardownPolicy::Deferred;
  if (stop_flush && pipeline_ref) {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop flush state=%p pipeline=%p\n",
                   static_cast<void*>(state_.get()), static_cast<void*>(pipeline_ref));
    }
    // A queue can still have a buffer in flight when teardown begins.  Keep
    // the pipeline flushing until the NULL state transition: FLUSH_STOP would
    // reset downstream segments and allow that stale buffer to reach an RTP
    // payloader/depayloader with an undefined segment.
    const int flush_timeout_ms = inputstream_stop_flush_timeout_ms();
    if (flush_timeout_ms <= 0) {
      GstCallGuard guard(*state_);
      gst_element_send_event(pipeline_ref, gst_event_new_flush_start());
      if (inputstream_debug_enabled() || graph_debug_enabled()) {
        std::fprintf(stderr, "[INPUTSTREAM] stop: flush_start sent\n");
      }
    } else {
      auto done = std::make_shared<std::atomic<bool>>(false);
      GstElement* flush_pipeline = GST_ELEMENT(gst_object_ref(pipeline_ref));
      auto st = state_;
      std::thread flush_thread([flush_pipeline, st, done]() {
        GstCallGuard guard(*st);
        gst_element_send_event(flush_pipeline, gst_event_new_flush_start());
        gst_object_unref(flush_pipeline);
        done->store(true, std::memory_order_relaxed);
      });
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(flush_timeout_ms);
      while (!done->load(std::memory_order_relaxed)) {
        if (std::chrono::steady_clock::now() >= deadline)
          break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (done->load(std::memory_order_relaxed)) {
        flush_thread.join();
        if (inputstream_debug_enabled() || graph_debug_enabled()) {
          std::fprintf(stderr, "[INPUTSTREAM] stop: async flush sent\n");
        }
      } else {
        if (stop_trace_enabled()) {
          std::fprintf(stderr, "[STOP] InputStream::stop flush timeout=%dms; detaching\n",
                       flush_timeout_ms);
        }
        flush_thread.detach();
      }
    }
  }
  const int stop_timeout_ms = inputstream_stop_timeout_ms();
  if (pipeline_ref) {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop wait_gst_calls state=%p\n",
                   static_cast<void*>(state_.get()));
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(stop_timeout_ms);
    std::unique_lock<std::mutex> lock(state_->gst_mu);
    while (state_->gst_calls.load(std::memory_order_relaxed) > 0) {
      if (std::chrono::steady_clock::now() >= deadline)
        break;
      state_->gst_cv.wait_for(lock, std::chrono::milliseconds(10));
    }
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop wait_gst_calls_done state=%p calls=%d\n",
                   static_cast<void*>(state_.get()),
                   state_->gst_calls.load(std::memory_order_relaxed));
    }
  }
  {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop teardown state=%p pipeline=%p\n",
                   static_cast<void*>(state_.get()), static_cast<void*>(pipeline_ref));
    }
    // Unlock before the NULL transition: it can be slow, and it can free Python-owned buffers that
    // need the GIL while the GIL's holder waits in acquire_pipeline_ref().
    GstElement* pipeline = nullptr;
    {
      std::lock_guard<std::mutex> lock(state_->pipeline_mu);
      if (state_->pipeline && !state_->teardown_started.exchange(true))
        pipeline = std::exchange(state_->pipeline, nullptr);
    }
    if (pipeline)
      pipeline_internal::stop_and_unref_no_flush(pipeline, state_->opt.teardown_policy);
  }
  if (state_->worker.joinable()) {
    if (stop_trace_enabled()) {
      std::fprintf(stderr, "[STOP] InputStream::stop join state=%p\n",
                   static_cast<void*>(state_.get()));
    }
    if (stop_timeout_ms > 0) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(stop_timeout_ms);
      while (!state_->worker_done.load()) {
        if (std::chrono::steady_clock::now() >= deadline)
          break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    if (state_->worker_done.load()) {
      state_->worker.join();
    } else {
      if (pipeline_or_graph_debug_enabled()) {
        std::fprintf(stderr, "[INPUTSTREAM] stop: worker did not exit within %dms; detaching\n",
                     inputstream_stop_timeout_ms());
      }
      state_->worker.detach();
      return;
    }
  }
  state_->running.store(false);
  if (stop_trace_enabled()) {
    std::fprintf(stderr, "[STOP] InputStream::stop end state=%p\n",
                 static_cast<void*>(state_.get()));
  }
}

void InputStream::stop_async() {
  if (!state_)
    return;
  if (stop_trace_enabled()) {
    std::fprintf(stderr, "[STOP] InputStream::stop_async\n");
  }
  state_->stop_requested.store(true);
  state_->running.store(false);
  if (state_->use_callbacks) {
    state_->cb_eos.store(true);
    state_->cb_cv.notify_all();
  }
  if (pipeline_or_graph_debug_enabled()) {
    std::fprintf(stderr, "[INPUTSTREAM] stop_async\n");
  }
}

void InputStream::close() {
  if (!state_)
    return;
  if (stop_trace_enabled()) {
    std::fprintf(stderr, "[STOP] InputStream::close begin\n");
  }
  stop();
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state)
    return;
  state->close_requested.store(true, std::memory_order_release);
  if (state->worker_done.load(std::memory_order_acquire)) {
    release_input_stream_resources_once(*state);
  }
  std::atomic_store_explicit(&state_, std::shared_ptr<State>{}, std::memory_order_release);
  if (stop_trace_enabled()) {
    std::fprintf(stderr, "[STOP] InputStream::close end\n");
  }
}

void InputStream::signal_eos() {
  if (!state_ || !state_->appsrc)
    return;
  bool expected = false;
  if (!state_->eos_sent.compare_exchange_strong(expected, true))
    return;
  GstFlowReturn ret = gst_app_src_end_of_stream(GST_APP_SRC(state_->appsrc));
  if (ret != GST_FLOW_OK) {
    const char* flow_name = gst_flow_get_name(ret);
    std::ostringstream oss;
    oss << "InputStream::signal_eos: gst_app_src_end_of_stream failed"
        << " (flow=" << static_cast<int>(ret) << ":" << (flow_name ? flow_name : "<unknown>")
        << "). " << "Hint: pipeline may already be flushing or stopped.";
    throw std::runtime_error(oss.str());
  }
}

void InputStream::drain_before_teardown(int timeout_ms) {
  const auto state = std::atomic_load_explicit(&state_, std::memory_order_acquire);
  if (!state || timeout_ms <= 0)
    return;
  // Another thread may stop() this stream meanwhile; the reference also keeps the appsink alive.
  g_autoptr(GstElement) pipeline = acquire_pipeline_ref();
  GstElement* const appsink = state->appsink;
  if (!pipeline || !appsink)
    return;

  pipeline_internal::stop_rtsp_reconnect(pipeline);
  // Best-effort EOS to let downstream elements flush gracefully.
  if (state->appsrc) {
    try {
      signal_eos();
    } catch (const std::exception&) {
      // Ignore EOS errors during teardown drain.
    }
  } else {
    gst_element_send_event(pipeline, gst_event_new_eos());
  }

  const int worker_poll_ms = std::max(5, std::min(50, timeout_ms / 10));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    bool eos_seen = false;
    auto sample_opt =
        pipeline_internal::try_pull_sample_sliced(pipeline, appsink, worker_poll_ms, state->diag,
                                                  "InputStream::drain_before_teardown", &eos_seen);
    if (sample_opt.has_value()) {
      gst_sample_unref(sample_opt.value());
    }
    if (eos_seen || gst_app_sink_is_eos(GST_APP_SINK(appsink))) {
      break;
    }
  }
}
} // namespace simaai::neat
