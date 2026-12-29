#include "pipeline/Run.h"
#include "RunInternal.h"

#include "internal/InputStream.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/RunExport.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/Diagnostics.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/OutputQueueMemory.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/TensorUtil.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simaai::neat {
using pipeline_internal::env_bool;

namespace {
using run_internal::queue_full;
using run_internal::sample_has_zero_copy_tensor;

class RunCoreStartupGuard {
public:
  explicit RunCoreStartupGuard(std::shared_ptr<runtime::RunCore> core) : core_(std::move(core)) {}

  ~RunCoreStartupGuard() {
    if (!committed_ && core_) {
      try {
        core_->close();
      } catch (...) {
      }
    }
  }

  void commit() noexcept {
    committed_ = true;
  }

private:
  std::shared_ptr<runtime::RunCore> core_;
  bool committed_ = false;
};

std::string read_first_line(const char* path) {
  std::ifstream in(path);
  if (!in.is_open())
    return {};
  std::string line;
  std::getline(in, line);
  return line;
}

bool run_input_thread_timing_enabled() {
  return pipeline_internal::env_bool("SIMA_RUN_INPUT_THREAD_TIMING", false);
}

int run_input_thread_timing_limit() {
  static const int limit =
      std::max(0, pipeline_internal::env_int("SIMA_RUN_INPUT_THREAD_TIMING_LIMIT", 32));
  return limit;
}

const char* queued_input_kind_name(QueuedInputKind kind) {
  switch (kind) {
  case QueuedInputKind::Tensor:
    return "Tensor";
  case QueuedInputKind::Holder:
    return "Holder";
  case QueuedInputKind::Message:
    return "Message";
  case QueuedInputKind::Mat:
    return "Mat";
  }
  return "Unknown";
}

std::vector<std::string> tail_lines(const std::string& path, size_t max_lines) {
  std::ifstream in(path);
  if (!in.is_open())
    return {};
  std::deque<std::string> buf;
  std::string line;
  while (std::getline(in, line)) {
    if (buf.size() == max_lines)
      buf.pop_front();
    buf.push_back(line);
  }
  return std::vector<std::string>(buf.begin(), buf.end());
}

void release_realtime_output_credits(const Sample& sample, const char* mode) {
  pipeline_internal::release_realtime_frame_credits_for_sample(sample, mode);
}

void drop_one_keep_latest_output(std::deque<Sample>& queue, const Sample& incoming) {
  if (queue.empty()) {
    return;
  }

  const auto release_drop_credit = [](const Sample& sample) {
    release_realtime_output_credits(sample, "async-output-drop");
  };

  if (!incoming.stream_id.empty()) {
    const auto same_stream = std::find_if(queue.begin(), queue.end(), [&](const Sample& queued) {
      return queued.stream_id == incoming.stream_id;
    });
    if (same_stream != queue.end()) {
      release_drop_credit(*same_stream);
      queue.erase(same_stream);
      return;
    }

    std::unordered_map<std::string, std::size_t> queued_by_stream;
    for (const Sample& queued : queue) {
      if (!queued.stream_id.empty()) {
        ++queued_by_stream[queued.stream_id];
      }
    }

    const auto duplicate_stream =
        std::find_if(queue.begin(), queue.end(), [&](const Sample& queued) {
          if (queued.stream_id.empty()) {
            return false;
          }
          const auto it = queued_by_stream.find(queued.stream_id);
          return it != queued_by_stream.end() && it->second > 1;
        });
    if (duplicate_stream != queue.end()) {
      release_drop_credit(*duplicate_stream);
      queue.erase(duplicate_stream);
      return;
    }
  }

  release_drop_credit(queue.front());
  queue.pop_front();
}

bool contains_case_insensitive(const std::string& haystack, const std::string& needle) {
  if (needle.empty())
    return true;
  const auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                              [](char a, char b) {
                                return std::tolower(static_cast<unsigned char>(a)) ==
                                       std::tolower(static_cast<unsigned char>(b));
                              });
  return it != haystack.end();
}

std::string collect_system_info() {
  std::ostringstream oss;
  const std::string governor =
      read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
  const std::string loadavg = read_first_line("/proc/loadavg");
  if (!governor.empty()) {
    oss << "cpu_governor=" << governor;
  }
  if (!loadavg.empty()) {
    if (!oss.str().empty())
      oss << " ";
    oss << "loadavg=" << loadavg;
  }

  std::vector<std::string> rpmsg_lines;
  const std::vector<std::string> kern_tail = tail_lines("/var/log/kern.log", 200);
  const auto maybe_add_rpmsg = [&](const std::vector<std::string>& lines) {
    for (const auto& line : lines) {
      if (!contains_case_insensitive(line, "rpmsg"))
        continue;
      if (contains_case_insensitive(line, "error") || contains_case_insensitive(line, "err") ||
          contains_case_insensitive(line, "fail")) {
        rpmsg_lines.push_back(line);
      }
    }
  };

  if (!kern_tail.empty()) {
    maybe_add_rpmsg(kern_tail);
  } else {
    const std::vector<std::string> syslog_tail = tail_lines("/var/log/syslog", 200);
    maybe_add_rpmsg(syslog_tail);
  }

  if (!rpmsg_lines.empty()) {
    if (!oss.str().empty())
      oss << " ";
    oss << "rpmsg_errors=" << rpmsg_lines.size();
    const size_t show = std::min<size_t>(rpmsg_lines.size(), 3);
    for (size_t i = rpmsg_lines.size() - show; i < rpmsg_lines.size(); ++i) {
      oss << "\n  rpmsg: " << rpmsg_lines[i];
    }
  }

  return oss.str();
}

} // namespace

Run::Run(std::shared_ptr<runtime::RunCore> core) : core_(std::move(core)) {
  if (!core_) {
    return;
  }
  const RunAutoExportOptions& export_options =
      !core_->opt.run_export.path.empty() ? core_->opt.run_export : core_->opt.graph_run_export;
  if (export_options.path.empty()) {
    return;
  }

  RunCoreStartupGuard startup_guard(core_);
  RunExportOptions opt;
  opt.label = export_options.label;
  opt.include_metrics = export_options.include_metrics;
  opt.include_power = export_options.include_power;
  opt.include_node_metrics = export_options.include_node_metrics;
  opt.include_plugin_metrics = export_options.include_plugin_metrics;
  opt.include_empty_node_metrics = export_options.include_empty_node_metrics;
  opt.indent = export_options.indent;

  std::string err;
  if (!save_run_json(*this, export_options.path, opt, &err)) {
    // The throw leaves no Run to close the started pipeline, and its watch threads
    // would keep it alive.
    core_->close();
    throw std::runtime_error(err.empty() ? "Run graph export failed" : err);
  }
  startup_guard.commit();
}

std::shared_ptr<runtime::RunCore> run_internal::release_core(Run& run) {
  return std::move(run.core_);
}

std::shared_ptr<runtime::RunCore> run_internal::core(Run& run) {
  return run.core_;
}

std::shared_ptr<const runtime::RunCore> run_internal::core(const Run& run) {
  return run.core_;
}

Run::Run(Run&& other) noexcept : core_(std::move(other.core_)) {}

Run& Run::operator=(Run&& other) noexcept {
  if (this != &other) {
    close();
    core_ = std::move(other.core_);
  }
  return *this;
}

Run::~Run() {
  close();
}

std::shared_ptr<runtime::RunCore> runtime::RunCore::start_single_pipeline(
    InputStream stream, const RunOptions& opt, const InputStreamOptions& stream_opt, RunMode mode,
    const std::optional<PipelineIngress>& tensor_input_opt_for_cv,
    pipeline_internal::InputRouteProcessorPtr input_route_processor,
    std::function<void()> after_pipeline_start_for_test,
    std::function<bool(Sample&)> restore_graph_output) {
  auto st = std::make_shared<runtime::RunCore>();
  runtime::initialize_run_identity(*st);
  RunCoreStartupGuard startup_guard(st);
  st->pipeline.stream = std::move(stream);
  st->opt = opt;
  // Direct starts can bypass graph option resolution. Only an explicit zero is unbounded.
  if (opt.queue_depth < 0)
    st->opt.queue_depth = session_build_resolve_build_opt(mode, opt).queue_depth;
  st->opt.overflow_policy = resolve_overflow_policy(opt);
  st->pipeline.stream_opt = stream_opt;
  st->mode = mode;
  st->pipeline.tensor_input_opt_for_cv = tensor_input_opt_for_cv;
  st->pipeline.input_route_processor = std::move(input_route_processor);
  st->pipeline.supports_push = st->pipeline.stream.can_push();
  st->pipeline.supports_pull = st->pipeline.stream.can_pull();
  st->pipeline.copy_output_latched.store(stream_opt.copy_output, std::memory_order_relaxed);
  // The Balanced fallback is a public-output reliability valve. Graph-internal
  // appsinks are transport edges to downstream EV74/MLA routes, where cloning a
  // zero-copy tensor back to CPU violates the next segment's input contract.
  st->pipeline.zero_copy_fallback_enabled =
      stream_opt.public_output_contract && (opt.preset == RunPreset::Balanced) &&
      stream_opt.output_placement == OutputPlacement::Auto && !stream_opt.copy_output &&
      opt.output_memory != OutputMemory::ZeroCopy;
  if (stream_opt.holder_loan_credits > 0) {
    st->holder_loan_gate =
        std::make_shared<pipeline_internal::HolderLoanGate>(stream_opt.holder_loan_credits);
  }
  st->diag_enabled = env_bool("SIMA_ASYNC_TPUT_DIAG", false);
  if (pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false) ||
      pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false)) {
    std::fprintf(stderr, "[PIPELINE] create supports_push=%s supports_pull=%s\n",
                 st->pipeline.supports_push ? "true" : "false",
                 st->pipeline.supports_pull ? "true" : "false");
  }
  if (st->diag_enabled) {
    st->diag_sysinfo = collect_system_info();
  }
  if (opt.power_monitor.enabled) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    st->power_monitor = std::make_unique<PowerMonitor>(opt.power_monitor);
#pragma GCC diagnostic pop
    st->power_monitor->start();
  }

  auto on_output = [st, restore = std::move(restore_graph_output)](Sample out) {
    // A child queue may discard an output before the graph pulls it. Recover
    // producer identity first, including for a dropped or replaced sample.
    if (restore && !restore(out)) {
      return;
    }
    auto realtime_credits = pipeline_internal::realtime_frame_credits_for_sample(out);
    bool realtime_credits_released = false;
    const auto release_incoming_realtime_credits = [&](const char* mode) {
      if (realtime_credits_released) {
        return;
      }
      pipeline_internal::release_realtime_frame_credits(realtime_credits, mode);
      realtime_credits_released = true;
    };
    if (st->stop_requested.load()) {
      if (pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false) ||
          pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false)) {
        const char* kind = "Unknown";
        if (out.kind == SampleKind::TensorSet)
          kind = "TensorSet";
        else if (sample_is_multi_output(out))
          kind = "Bundle";
        std::fprintf(
            stderr,
            "[PIPELINE] on_output_drop kind=%s frame_id=%lld stream_id=%s reason=stop_requested\n",
            kind, static_cast<long long>(out.frame_id), out.stream_id.c_str());
      }
      release_incoming_realtime_credits("async-output-stop");
      return;
    }

    std::chrono::steady_clock::time_point t0;
    bool have_ts = false;
    {
      std::lock_guard<std::mutex> lock(st->latency_mu);
      if (!st->pipeline.pending_times.empty()) {
        t0 = st->pipeline.pending_times.front();
        st->pipeline.pending_times.pop_front();
        have_ts = true;
      }
    }
    if (have_ts) {
      const auto t1 = std::chrono::steady_clock::now();
      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      std::lock_guard<std::mutex> lock(st->latency_mu);
      st->latency_count += 1;
      if (!st->latency_init) {
        st->latency_mean_ms = ms;
        st->latency_min_ms = ms;
        st->latency_max_ms = ms;
        st->latency_init = true;
      } else {
        const double n = static_cast<double>(st->latency_count);
        st->latency_mean_ms += (ms - st->latency_mean_ms) / n;
        st->latency_min_ms = std::min(st->latency_min_ms, ms);
        st->latency_max_ms = std::max(st->latency_max_ms, ms);
      }
      if (st->measurement_active) {
        st->measurement_latencies_ms.push_back(ms);
      }
    }
    {
      const auto now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(st->latency_mu);
      if (!st->output_timing_init) {
        st->first_output_at = now;
        st->output_timing_init = true;
      }
      st->last_output_at = now;
      if (st->measurement_active) {
        if (st->measurement_output_timing_init) {
          const double gap_ms =
              std::chrono::duration<double, std::milli>(now - st->measurement_last_output_at)
                  .count();
          st->measurement_frame_gaps_ms.push_back(gap_ms);
        }
        st->measurement_last_output_at = now;
        st->measurement_output_timing_init = true;
      }
    }

    {
      std::unique_lock<std::mutex> lock(st->pipeline.out_mu);
      const bool explicit_output = st->pipeline.stream_opt.explicit_public_output_options;
      const int max =
          explicit_output ? st->pipeline.stream_opt.appsink_max_buffers : st->opt.queue_depth;
      const bool has_zero_copy_output = sample_has_zero_copy_tensor(out);
      const auto memory = pipeline_internal::output_queue_memory_decision(
          out, st->pipeline.stream_opt.copy_output,
          st->pipeline.stream_opt.preserve_framework_output,
          st->opt.output_memory == OutputMemory::ZeroCopy);
      const bool strict_zero_copy = memory.strict_zero_copy;
      const bool preserve_framework = memory.preserve_framework;
      if (!st->pipeline.copy_output_latched.load(std::memory_order_relaxed) &&
          st->pipeline.zero_copy_fallback_enabled && memory.permits_pressure_copy() &&
          has_zero_copy_output && max > 0 &&
          static_cast<int>(st->pipeline.out_queue.size()) >= max) {
        st->pipeline.copy_output_latched.store(true, std::memory_order_relaxed);
        if (!st->pipeline.zero_copy_warned.exchange(true, std::memory_order_relaxed)) {
          std::fprintf(stderr, "[WARN] Balanced preset: zero-copy output reliability trip; "
                               "switching to copy-output mode.\n");
        }
      }
      // A retained host sibling protects producer credits/Block semantics, not
      // a foreign sibling from its normal copy policy. Materialize per payload.
      const bool copy_output = memory.copy_when_latched(
          st->pipeline.copy_output_latched.load(std::memory_order_relaxed));
      if (copy_output && has_zero_copy_output) {
        // InputStream may already have materialized Owned into independent
        // DMA-BUF storage. A GstSample holder alone does not imply a pool loan.
        if (!out.owned) {
          pipeline_internal::materialize_owned_output(
              out, st->pipeline.stream_opt.preserve_framework_output);
        }
        if (out.owned && restore) {
          // Copying ends a producer buffer loan, but a graph credit belongs to
          // the logical frame until its last branch is consumed or dropped.
          std::vector<pipeline_internal::RealtimeFrameCredit> copied_loans;
          std::erase_if(realtime_credits, [&](const auto& credit) {
            if (credit.graph_private) {
              pipeline_internal::attach_realtime_frame_credit_to_sample(out, credit);
              return false;
            }
            copied_loans.push_back(credit);
            return true;
          });
          pipeline_internal::release_realtime_frame_credits(copied_loans, "async-output-copy");
        } else if (out.owned) {
          release_incoming_realtime_credits("async-output-copy");
        }
      }
      if (max > 0) {
        OverflowPolicy output_drop =
            explicit_output ? (st->pipeline.stream_opt.appsink_drop ? OverflowPolicy::KeepLatest
                                                                    : OverflowPolicy::Block)
                            : st->opt.overflow_policy;
        if (output_drop == OverflowPolicy::Block &&
            !st->pipeline.stream_opt.explicit_public_output_options && !copy_output &&
            !preserve_framework && !strict_zero_copy &&
            pipeline_internal::env_bool("SIMA_PIPELINE_OUTPUT_DROP_ON_ZERO_COPY", true)) {
          output_drop = OverflowPolicy::KeepLatest;
        }
        if (output_drop == OverflowPolicy::Block) {
          st->pipeline.out_cv.wait(lock, [&]() {
            return st->stop_requested.load() ||
                   static_cast<int>(st->pipeline.out_queue.size()) < max;
          });
        } else if (queue_full(st->pipeline.out_queue, max)) {
          if (output_drop == OverflowPolicy::DropIncoming) {
            st->outputs_dropped.fetch_add(1, std::memory_order_relaxed);
            if (pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false) ||
                pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false)) {
              const char* kind = "Unknown";
              if (out.kind == SampleKind::TensorSet)
                kind = "TensorSet";
              else if (sample_is_multi_output(out))
                kind = "Bundle";
              std::fprintf(stderr,
                           "[PIPELINE] on_output_drop kind=%s frame_id=%lld stream_id=%s "
                           "reason=queue_full\n",
                           kind, static_cast<long long>(out.frame_id), out.stream_id.c_str());
            }
            release_incoming_realtime_credits("async-output-drop-incoming");
            return;
          }
          // Drop oldest to make room for the new output.
          if (!st->pipeline.out_queue.empty()) {
            drop_one_keep_latest_output(st->pipeline.out_queue, out);
            st->outputs_dropped.fetch_add(1, std::memory_order_relaxed);
          }
        }
      }
      if (st->stop_requested.load()) {
        release_incoming_realtime_credits("async-output-stop");
        return;
      }
      st->pipeline.out_queue.push_back(std::move(out));
      st->outputs_ready.fetch_add(1, std::memory_order_relaxed);
      if (pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false) ||
          pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false)) {
        const Sample& latest = st->pipeline.out_queue.back();
        const char* kind = "Unknown";
        if (latest.kind == SampleKind::TensorSet)
          kind = "TensorSet";
        else if (sample_is_multi_output(latest))
          kind = "Bundle";
        std::fprintf(stderr, "[PIPELINE] on_output kind=%s frame_id=%lld stream_id=%s queue=%zu\n",
                     kind, static_cast<long long>(latest.frame_id), latest.stream_id.c_str(),
                     st->pipeline.out_queue.size());
      }
    }
    st->pipeline.out_cv.notify_one();
  };

  if (st->pipeline.supports_pull) {
    st->pipeline.stream.start(on_output, [st]() {
      {
        std::lock_guard<std::mutex> lock(st->pipeline.in_mu);
        if (!st->pipeline.input_closed && !st->stop_requested) {
          const auto diag = st->pipeline.stream.diag_ctx();
          GraphReport report = diag ? diag->snapshot_basic() : GraphReport{};
          report.error_code = error_codes::kUnexpectedEos;
          report.repro_note =
              "The push-backed pipeline reached end of stream before the application closed "
              "its "
              "input.\n\n"
              "Expected: The pipeline remains open until Run::close_input() is called.\n"
              "Received: End of stream while the input was still open.\n\n"
              "How to fix:\n"
              "- Check the source and upstream elements for a premature end-of-stream "
              "condition.\n"
              "- Keep the upstream pipeline open until the application has finished pushing "
              "input, "
              "then call Run::close_input().\n\n"
              "Diagnostic ID: runtime.unexpected_eos";
          PullError detail;
          detail.code = report.error_code;
          detail.message = report.repro_note;
          detail.report = std::move(report);
          st->set_terminal_error(std::move(detail));
        }
        st->stop_requested.store(true);
      }
      st->pipeline.in_cv.notify_all();
      st->pipeline.out_cv.notify_all();
    });
  }

  if (!st->pipeline.supports_push) {
    st->pipeline.input_thread_done.store(true);
    if (after_pipeline_start_for_test) {
      after_pipeline_start_for_test();
    }
    startup_guard.commit();
    return st;
  }

  st->pipeline.input_thread = std::thread([st]() {
    const bool input_thread_timing = run_input_thread_timing_enabled();
    int input_thread_timing_count = 0;
    const auto stop_with_error = [&st](const std::exception& e, const NeatError* typed_error) {
      if (pipeline_internal::env_bool("SIMA_PIPELINE_DEBUG", false) ||
          pipeline_internal::env_bool("SIMA_GRAPH_DEBUG", false)) {
        std::fprintf(stderr, "[PIPELINE] input_thread_error: %s\n", e.what());
      }
      if (typed_error) {
        st->set_terminal_error(*typed_error);
      } else {
        std::lock_guard<std::mutex> lock(st->error_mu);
        if (st->error.empty())
          st->error = e.what();
      }
      st->stop_requested.store(true);
      st->pipeline.out_cv.notify_all();
    };
    const auto discard_pending_input_timing = [&st]() {
      if (!st->pipeline.supports_pull) {
        return;
      }
      std::lock_guard<std::mutex> lock(st->latency_mu);
      if (!st->pipeline.pending_times.empty()) {
        st->pipeline.pending_times.pop_back();
      }
    };
    while (true) {
      InputItem item;
      std::size_t q_after_pop = 0;
      {
        std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
        st->pipeline.in_cv.wait(lock, [&]() {
          return st->stop_requested.load() || st->pipeline.input_closed ||
                 !st->pipeline.in_queue.empty();
        });
        if (st->stop_requested.load())
          break;
        if (st->pipeline.in_queue.empty()) {
          if (st->pipeline.input_closed)
            break;
          continue;
        }
        item = std::move(st->pipeline.in_queue.front());
        st->pipeline.in_queue.pop_front();
        q_after_pop = st->pipeline.in_queue.size();
      }
      st->pipeline.in_cv.notify_one();

      const auto t0 = std::chrono::steady_clock::now();
      if (st->pipeline.supports_pull) {
        std::lock_guard<std::mutex> lock(st->latency_mu);
        st->pipeline.pending_times.push_back(t0);
      }
      try {
        switch (item.kind) {
        case QueuedInputKind::Tensor:
          st->pipeline.stream.push(item.tensor);
          break;
        case QueuedInputKind::Holder:
          st->pipeline.stream.push_holder(item.holder);
          break;
        case QueuedInputKind::Message:
          st->pipeline.stream.push_message(item.msg);
          break;
        case QueuedInputKind::Mat:
        default:
          st->pipeline.stream.push(item.mat);
          break;
        }
        st->inputs_pushed.fetch_add(1, std::memory_order_relaxed);
        if (input_thread_timing) {
          const int idx = input_thread_timing_count++;
          const int limit = run_input_thread_timing_limit();
          if (idx < limit || (limit > 0 && (idx % limit) == 0)) {
            const auto t1 = std::chrono::steady_clock::now();
            const auto push_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            std::fprintf(
                stderr,
                "[RUN_INPUT_THREAD_TIMING] Run::input_thread idx=%d kind=%s q_after_pop=%zu "
                "stream_push_ns=%lld\n",
                idx, queued_input_kind_name(item.kind), q_after_pop,
                static_cast<long long>(push_ns));
          }
        }
      } catch (const NeatError& e) {
        discard_pending_input_timing();
        stop_with_error(e, &e);
        break;
      } catch (const std::exception& e) {
        discard_pending_input_timing();
        stop_with_error(e, nullptr);
        break;
      }
    }

    if (!st->stop_requested.load() && st->pipeline.input_closed) {
      try {
        st->pipeline.stream.signal_eos();
      } catch (const NeatError& e) {
        stop_with_error(e, &e);
      } catch (const std::exception& e) {
        stop_with_error(e, nullptr);
      }
    }
    // Settle the handoff before publishing input_thread_done: whichever side wins this
    // exchange is the sole closer.
    auto expected = runtime::InputStreamCloseState::RunCoreOwnsWhileInputRunning;
    const bool owns_close =
        !st->stream_close_state.compare_exchange_strong(
            expected, runtime::InputStreamCloseState::RunCoreOwnsAfterInputFinished,
            std::memory_order_acq_rel) &&
        expected == runtime::InputStreamCloseState::InputThreadOwns;

    st->pipeline.input_thread_done.store(true);
    st->pipeline.out_cv.notify_all();

    if (owns_close) {
      // close() timed out here and skipped teardown, leaving this the last user. Close the
      // stream directly; RunCore::close() latched `closed` on its way through.
      st->pipeline.stream.close();
      st->stream_close_state.store(runtime::InputStreamCloseState::Closed,
                                   std::memory_order_release);
    }
  });

  if (after_pipeline_start_for_test) {
    after_pipeline_start_for_test();
  }
  startup_guard.commit();
  return st;
}

Run Run::create(InputStream stream, const RunOptions& opt, const InputStreamOptions& stream_opt,
                RunMode mode, const std::optional<InputOptions>& tensor_input_opt_for_cv,
                pipeline_internal::InputRouteProcessorPtr input_route_processor) {
  return Run(runtime::RunCore::start_single_pipeline(std::move(stream), opt, stream_opt, mode,
                                                     tensor_input_opt_for_cv,
                                                     std::move(input_route_processor)));
}

bool runtime::RunCore::valid() const noexcept {
  return graph_execution_ || static_cast<bool>(pipeline.stream);
}

bool runtime::RunCore::can_push() const {
  if (graph_execution_) {
    return graph_execution_->plan.default_input.has_value() && !graph_public_input_closed() &&
           !graph_stop_requested();
  }
  return pipeline.supports_push && !pipeline.input_closed && !stop_requested &&
         !pipeline.stream.reached_eos();
}

bool runtime::RunCore::can_pull() const {
  if (graph_execution_) {
    const auto& output = graph_execution_->plan.default_output;
    if (!output)
      return false;
    const auto sink = graph_execution_->sinks.find(output->node);
    return sink != graph_execution_->sinks.end() && sink->second && !sink->second->drained();
  }
  std::lock_guard<std::mutex> lock(pipeline.out_mu);
  return pipeline.supports_pull &&
         (!pipeline.out_queue.empty() ||
          (!stop_requested && !pipeline.stream.reached_eos() && pipeline.stream.running()));
}

bool runtime::RunCore::running() const {
  if (graph_execution_) {
    return !graph_stop_requested();
  }
  if (pipeline.supports_pull) {
    return pipeline.stream.running();
  }
  return !stop_requested.load();
}

std::vector<std::string> runtime::RunCore::input_names() const {
  std::vector<std::string> names;
  if (!graph_execution_) {
    return names;
  }
  names.reserve(graph_execution_->plan.named_inputs.size());
  for (const auto& kv : graph_execution_->plan.named_inputs) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::vector<std::string> runtime::RunCore::output_names() const {
  std::vector<std::string> names;
  if (!graph_execution_) {
    return names;
  }
  names.reserve(graph_execution_->plan.named_outputs.size());
  for (const auto& kv : graph_execution_->plan.named_outputs) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

std::string runtime::RunCore::last_error() const {
  std::lock_guard<std::mutex> lock(error_mu);
  if (!error.empty())
    return error;
  if (graph_execution_)
    return {};
  return pipeline.stream.last_error();
}

std::optional<PullError> runtime::RunCore::last_error_detail() const {
  {
    std::lock_guard<std::mutex> lock(error_mu);
    if (terminal_error_detail.has_value())
      return terminal_error_detail;
  }
  if (graph_execution_)
    return std::nullopt;
  return pipeline.stream.last_error_detail();
}

std::optional<PullError>
runtime::RunCore::wait_for_report_bearing_error(std::chrono::milliseconds timeout) const {
  const auto deadline =
      std::chrono::steady_clock::now() + std::max(timeout, std::chrono::milliseconds::zero());
  std::optional<PullError> detail = last_error_detail();
  while ((!detail.has_value() || !detail->report.has_value()) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    detail = last_error_detail();
  }
  return detail;
}

std::string runtime::RunCore::diagnostics_summary() const {
  if (graph_execution_)
    return last_error();
  return pipeline.stream.diagnostics_summary();
}

Run::operator bool() const noexcept {
  return core_ && core_->valid();
}

bool Run::can_push() const {
  return core_ && core_->can_push();
}

bool Run::can_pull() const {
  return core_ && core_->can_pull();
}

std::vector<std::string> Run::input_names() const {
  return core_ ? core_->input_names() : std::vector<std::string>{};
}

std::vector<std::string> Run::output_names() const {
  return core_ ? core_->output_names() : std::vector<std::string>{};
}

bool Run::running() const {
  return core_ && core_->running();
}

std::string Run::last_error() const {
  if (!core_)
    return {};
  auto error = core_->last_error();
  if (error.empty() && core_->push_refused_after_close)
    return pipeline_internal::error_util::decorate_error(error_codes::kRuntimePush,
                                                         run_internal::kInputClosedMessage);
  return error;
}

} // namespace simaai::neat
