#include "pipeline/Run.h"
#include "RunInternal.h"

#include "pipeline/DetectionTypes.h"
#include "pipeline/FeatureTypes.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/GstErrorNormalizer.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/SampleUtil.h"

#include <gst/gst.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace simaai::neat {
using pipeline_internal::env_bool;
using pipeline_internal::lower_copy;
using pipeline_internal::trim_copy;
using pipeline_internal::error_util::throw_session_error;

namespace {

bool attach_public_holder_loan_or_error(runtime::RunCore& core, Sample& sample,
                                        std::string* message) {
  auto gate = core.holder_loan_gate;
  const int limit = gate ? gate->credit_limit() : 0;
  if (limit <= 0 || !pipeline_internal::sample_has_device_gstsample_holder(sample)) {
    return true;
  }
  const int required = pipeline_internal::count_distinct_device_gstsample_holders(sample);
  // Several threads may pull outputs of one run: the options stay read-only, and a sample that
  // needs more credits than the automatic limit allows raises the gate's limit before its loan.
  const auto& opt = core.pipeline.stream_opt;
  if (opt.holder_loan_credits_auto &&
      std::int64_t{opt.holder_loan_sample_window} * required > limit) {
    gate->raise_credit_limit(opt.holder_loan_credits_for(required));
  }
  std::string err;
  if (!pipeline_internal::attach_zero_copy_loan_to_sample(sample, gate, &err)) {
    if (message) {
      std::ostringstream oss;
      oss << "zero-copy output loan credits exhausted";
      if (!err.empty()) {
        oss << ": " << err;
      }
      oss << " (sample_requires=" << required << " holder" << (required == 1 ? "" : "s")
          << ", credit_limit=" << gate->credit_limit() << ", in_flight=" << gate->inflight()
          << ", output_window=" << core.pipeline.stream_opt.holder_loan_sample_window << ")";
      *message = oss.str();
    }
    return false;
  }
  return true;
}

// Reports once per stall when exhausted loan credits keep a queued output from being
// delivered. Logging only: the pull keeps waiting or timing out exactly as before.
void warn_if_loan_stalled(runtime::LoanStall& stall, std::chrono::steady_clock::duration warn_after,
                          const std::string& message) {
  const auto now = std::chrono::steady_clock::now();
  if (!stall.since) {
    stall.since = now;
    return;
  }
  const auto stalled_for = now - *stall.since;
  if (stall.warned || stalled_for < warn_after) {
    return;
  }
  stall.warned = true;
  std::cerr << "[WARN] " << message << " (no output delivered for "
            << std::chrono::duration_cast<std::chrono::milliseconds>(stalled_for).count()
            << " ms). Unreleased outputs are queued downstream or held by the app. "
               "Raising RunOptions.queue_depth also "
               "deepens input and edge queues. Use OutputMemory::Owned only when CPU copies "
               "are acceptable and no output needs DSP placement.\n";
}

void warn_if_graph_output_loan_stalled(runtime::RunCore& core, simaai::neat::graph::NodeId node,
                                       const std::string& message) {
  std::lock_guard<std::mutex> lock(core.graph_loan_stall_mu);
  warn_if_loan_stalled(core.graph_loan_stalls[node], core.pipeline.loan_stall_warn_after, message);
}

void clear_graph_output_loan_stall(runtime::RunCore& core, simaai::neat::graph::NodeId node) {
  std::lock_guard<std::mutex> lock(core.graph_loan_stall_mu);
  core.graph_loan_stalls.erase(node);
}

constexpr auto kPullWaitPollQuantum = std::chrono::milliseconds(50);
constexpr auto kPullErrorSettleTimeout = std::chrono::milliseconds(250);

// A pulled default output settles one output owed by a timed-out run(), if any.
bool settle_owed_run_output(runtime::RunCore& core) {
  std::uint64_t owed = core.run_outputs_owed.load(std::memory_order_relaxed);
  while (owed > 0 &&
         !core.run_outputs_owed.compare_exchange_weak(owed, owed - 1, std::memory_order_relaxed)) {
  }
  return owed > 0;
}

[[noreturn]] void throw_uncorrelated_run_recovery() {
  throw std::runtime_error(pipeline_internal::error_util::decorate_error(
      error_codes::kRuntimePull,
      "Run::run: cannot correlate a late output with its input sequence. Drain outstanding "
      "outputs with pull() before retrying, or rebuild the Run if they never arrive."));
}

void drop_run_output(runtime::RunCore& core, const Sample& sample, bool release_credits = true) {
  settle_owed_run_output(core);
  core.outputs_dropped.fetch_add(1, std::memory_order_relaxed);
  if (release_credits) {
    pipeline_internal::release_realtime_frame_credits_for_sample(sample, "run-late-output");
  }
}

// The Run's number of a sample on the default route, or -1. Graph segments renumber input_seq with
// their own transport counter and keep orig_input_seq, so graph Runs read orig_input_seq first.
std::int64_t run_sequence(const runtime::RunCore& core, const Sample& sample) {
  return core.graph_execution_ && sample.orig_input_seq >= 0 ? sample.orig_input_seq
                                                             : sample.input_seq;
}

// Raises value to seq if seq is higher (relaxed; lock-free).
void raise_to(std::atomic<std::int64_t>& value, std::int64_t seq) {
  auto current = value.load(std::memory_order_relaxed);
  while (current < seq && !value.compare_exchange_weak(current, seq, std::memory_order_relaxed)) {
  }
}

// The number the Run gives its next public input. Single-pipeline inputs are numbered when the
// input thread dequeues them, so inputs a KeepLatest queue evicted never take one.
std::uint64_t next_input_number(const runtime::RunCore& core) {
  std::uint64_t next = 0;
  if (core.graph_execution_) {
    next = core.next_public_graph_input_seq.load(std::memory_order_relaxed);
  } else {
    next = core.inputs_enqueued.load(std::memory_order_relaxed) + core.first_input_seq;
    // KeepLatest evicts an accepted item before the InputStream assigns its sequence.
    if (core.opt.overflow_policy == OverflowPolicy::KeepLatest)
      next -= core.inputs_dropped.load(std::memory_order_relaxed);
  }
  return next;
}

// Release already queued outputs before a blocking retry can fill the input queue.
void discard_ready_run_outputs(runtime::RunCore& core) {
  if (core.graph_execution_) {
    const auto& endpoint = core.graph_execution_->plan.default_output;
    if (!endpoint)
      return;
    while (core.run_outputs_owed.load(std::memory_order_relaxed)) {
      auto queued = core.graph_pull_msg_with_restore_reservation(endpoint->node, 0);
      if (!queued)
        break;
      const auto seq = run_sequence(core, queued->sample);
      if (seq < 0 || core.caller_supplied_sequence.load(std::memory_order_relaxed)) {
        if (!core.graph_restore_reserved_sink_front(endpoint->node, std::move(*queued))) {
          (void)core.graph_release_sink_restore_reservation(endpoint->node);
          drop_run_output(core, queued->sample, queued->release_credits_on_pull);
        }
        throw_uncorrelated_run_recovery();
      }
      (void)core.graph_release_sink_restore_reservation(endpoint->node);
      drop_run_output(core, queued->sample, queued->release_credits_on_pull);
    }
    return;
  }
  while (core.run_outputs_owed.load(std::memory_order_relaxed)) {
    Sample discarded;
    {
      std::lock_guard<std::mutex> lock(core.pipeline.out_mu);
      if (core.pipeline.out_queue.empty())
        break;
      auto& sample = core.pipeline.out_queue.front();
      if (run_sequence(core, sample) < 0 ||
          core.caller_supplied_sequence.load(std::memory_order_relaxed)) {
        throw_uncorrelated_run_recovery();
      }
      discarded = std::move(sample);
      core.pipeline.out_queue.pop_front();
      core.pipeline.out_cv.notify_one();
    }
    drop_run_output(core, discarded);
  }
}

bool is_late_output(runtime::RunCore& core, const Sample& sample, std::uint64_t sequence_count) {
  if (!sequence_count || !core.run_outputs_owed.load(std::memory_order_relaxed))
    return false;

  // A filter or KeepLatest queue may have dropped every earlier submission.
  const auto seq = run_sequence(core, sample);
  if (seq < 0 || core.caller_supplied_sequence.load(std::memory_order_relaxed)) {
    throw_uncorrelated_run_recovery();
  }
  const std::uint64_t next = next_input_number(core);
  // A buffering stage can return a retry before the timed-out input. Only
  // discarding or manually pulling the earlier output settles that submission.
  const auto current = static_cast<std::uint64_t>(seq);
  return current >= next || next - current > sequence_count;
}

} // namespace

bool runtime::pause_before_retry(
    const std::optional<std::chrono::steady_clock::time_point>& deadline) {
  if (!deadline.has_value()) {
    std::this_thread::sleep_for(kPullWaitPollQuantum);
    return true;
  }
  const auto now = std::chrono::steady_clock::now();
  if (now >= *deadline) {
    return false;
  }
  std::this_thread::sleep_for(
      std::min<std::chrono::steady_clock::duration>(kPullWaitPollQuantum, *deadline - now));
  return true;
}

namespace {

PullStatus pull_graph_output_with_public_loan(runtime::RunCore& core,
                                              simaai::neat::graph::NodeId node_id, int timeout_ms,
                                              std::string_view where, Sample& out, PullError* err,
                                              bool acquire_output_loan = true,
                                              std::uint64_t run_sequence_count = 0) {
  const std::string label(where.empty() ? "Run::pull" : where);
  std::optional<std::chrono::steady_clock::time_point> deadline;
  if (timeout_ms > 0) {
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  }

  for (;;) {
    // Once the deadline has passed, one more look without waiting: a loan freed during the last
    // pause still delivers the frame.
    const int wait_ms = deadline.has_value()
                            ? runtime::timeout_ms_until(*deadline, std::chrono::steady_clock::now())
                            : timeout_ms;
    auto queued = core.graph_pull_msg_with_restore_reservation(node_id, wait_ms);
    if (!queued.has_value()) {
      if (const std::optional<PullError> typed = core.graph_last_error_detail();
          typed.has_value()) {
        if (err) {
          *err = *typed;
        }
        return PullStatus::Error;
      }
      const std::string graph_err = core.last_error();
      if (!graph_err.empty()) {
        pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull, graph_err);
        return PullStatus::Error;
      }
      // The last sample can be queued or restored after the miss; only a drained sink is closed.
      if (core.graph_sink_drained(node_id)) {
        if (const std::optional<PullError> closed = core.graph_close_detail(node_id);
            closed.has_value()) {
          if (err) {
            *err = *closed;
          }
        } else {
          pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                        label + ": stream closed");
        }
        return PullStatus::Closed;
      }
      // The queue waits for a reserved frame itself; this retries a wait that ended early, such
      // as one for an output that is not built yet.
      if (timeout_ms != 0 && runtime::pause_before_retry(deadline)) {
        continue;
      }
      pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                    label + ": timeout waiting for graph output");
      return PullStatus::Timeout;
    }

    bool late_output = false;
    try {
      late_output = is_late_output(core, queued->sample, run_sequence_count);
    } catch (...) {
      if (!core.graph_restore_reserved_sink_front(node_id, std::move(*queued))) {
        (void)core.graph_release_sink_restore_reservation(node_id);
        drop_run_output(core, queued->sample, queued->release_credits_on_pull);
      }
      throw;
    }
    if (late_output) {
      (void)core.graph_release_sink_restore_reservation(node_id);
      drop_run_output(core, queued->sample, queued->release_credits_on_pull);
      continue;
    }
    runtime::ReservedSinkFrame reserved(core, node_id);
    const auto delivery = core.graph_sink_delivery(node_id);
    std::string loan_error;
    // The queued sample keeps the producer buffer alive during an owned copy.
    if (!acquire_output_loan || delivery == runtime::GraphSinkQueue::Delivery::Owned ||
        attach_public_holder_loan_or_error(core, queued->sample, &loan_error)) {
      // Nothing that can block runs while the slot is reserved: a competing pull waits on it.
      reserved.release();
      clear_graph_output_loan_stall(core, node_id);
      out = std::move(queued->sample);
      try {
        core.graph_finish_sink_pull(out, delivery);
      } catch (const std::exception& e) {
        out = Sample{};
        pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                      label + ": " + e.what());
        return PullStatus::Error;
      }
      return PullStatus::Ok;
    }

    const std::string message =
        label + ": " +
        (loan_error.empty() ? std::string("zero-copy output loan unavailable") : loan_error) +
        "; release older zero-copy outputs and retry";
    if (!reserved.restore(std::move(*queued))) {
      pipeline_internal::error_util::set_pull_error(
          err, error_codes::kRuntimePull, message + " (failed to restore graph output queue)");
      return PullStatus::Error;
    }
    // The frame stays queued; a stop ends the wait for a loan that may never be released.
    if (core.graph_stop_requested()) {
      if (std::optional<PullError> typed = core.graph_last_error_detail(); typed.has_value()) {
        if (err) {
          *err = std::move(*typed);
        }
      } else {
        pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull, message);
      }
      return PullStatus::Error;
    }
    warn_if_graph_output_loan_stalled(core, node_id, message);
    if (timeout_ms == 0 || !runtime::pause_before_retry(deadline)) {
      pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull, message);
      return PullStatus::Timeout;
    }
  }
}

std::string decorate_with_error_code(const std::string& code, const std::string& message) {
  return pipeline_internal::error_util::decorate_error(code, message);
}

std::string with_hint(const std::string& message, const std::string& hint) {
  return pipeline_internal::error_util::append_hint(message, hint);
}

bool input_options_expect_tensor_media_local(const std::optional<runtime::PipelineIngress>& opt) {
  if (!opt.has_value()) {
    return false;
  }
  const std::string media = pipeline_internal::lower_copy(resolve_input_media_type(opt->options));
  return media == "application/vnd.simaai.tensor";
}

[[noreturn]] void throw_push_returned_false(const runtime::RunCore& core) {
  constexpr auto hint = "queue may be full, input is closed, or stream is stopping.";
  const auto summary = [](std::string_view reason) {
    std::string text = "Run::run: push returned false";
    if (!reason.empty())
      text.append(": ").append(reason);
    return text;
  };

  const auto last_error = core.last_error();
  if (auto detail = core.last_error_detail()) {
    // The terminal diagnostic owns the code; remove only its own display prefix.
    const std::string prefix = detail->code.empty() ? "" : "[" + detail->code + "] ";
    const auto without_prefix = [&](std::string_view text) {
      if (text.starts_with(prefix))
        text.remove_prefix(prefix.size());
      return text;
    };
    const auto reason = summary(without_prefix(detail->message));
    const auto code = detail->code.empty() ? error_codes::kRuntimePush : detail->code;
    if (detail->report) {
      auto& report = *detail->report;
      if (report.error_code.empty())
        report.error_code = code;
      const auto note = pipeline_internal::redact_gst_credentials(with_hint(reason, hint));
      if (report.repro_note.empty())
        report.repro_note = note;
      else
        report.repro_note = std::string(without_prefix(report.repro_note));
      const auto message = decorate_with_error_code(report.error_code, note);
      throw NeatError(message, std::move(report));
    }
    throw_session_error(code, reason, {}, hint);
  }

  const auto reason = last_error.empty() && core.push_refused_after_close
                          ? run_internal::kInputClosedMessage
                          : std::string_view(last_error);
  throw_session_error(error_codes::kRuntimePush, summary(reason), {}, hint);
}

[[noreturn]] void throw_pull_failure_with_context(const char* where, PullStatus status,
                                                  PullError&& err, const std::string& last_err) {
  const char* tag = where ? where : "Run";
  const std::string code = err.code.empty() ? std::string(error_codes::kRuntimePull) : err.code;
  const std::string hint =
      "inspect the attached GraphReport diagnostics for the first terminal error.";
  if (status == PullStatus::Timeout) {
    throw std::runtime_error(decorate_with_error_code(
        code, with_hint(std::string(tag) + ": timeout waiting for output (status=Timeout)", hint)));
  }
  if (status == PullStatus::Closed) {
    if (!last_err.empty()) {
      throw std::runtime_error(decorate_with_error_code(
          code,
          with_hint(std::string(tag) + ": stream closed (status=Closed): " + last_err, hint)));
    }
    throw std::runtime_error(decorate_with_error_code(
        code, with_hint(std::string(tag) + ": stream closed before output (status=Closed)", hint)));
  }
  if (err.report.has_value()) {
    if (err.report->error_code.empty()) {
      err.report->error_code = code;
    }
    if (err.report->repro_note.empty()) {
      err.report->repro_note =
          with_hint(std::string(tag) + ": pull failed without report details (status=Error)", hint);
    }
    const std::string msg =
        err.message.empty() ? decorate_with_error_code(code, err.report->repro_note) : err.message;
    throw NeatError(msg, std::move(*err.report));
  }
  if (!err.message.empty()) {
    throw std::runtime_error(decorate_with_error_code(code, err.message));
  }
  if (!last_err.empty()) {
    throw std::runtime_error(decorate_with_error_code(
        code, with_hint(std::string(tag) + ": pull failed (status=Error): " + last_err, hint)));
  }
  throw std::runtime_error(decorate_with_error_code(
      code, with_hint(std::string(tag) + ": pull failed without details (status=Error)", hint)));
}

// Remembers what run() itself submitted, so those inputs never count as pushes.
void mark_run_submissions(runtime::RunCore& core) {
  core.last_run_mark = {core.inputs_enqueued.load(std::memory_order_relaxed),
                        core.push_items_settled.load(std::memory_order_relaxed),
                        core.core_drops.load(std::memory_order_relaxed)};
  core.run_inputs_end.store(static_cast<std::int64_t>(next_input_number(core)),
                            std::memory_order_relaxed);
}

// How pushed inputs settle: by comparing numbers where outputs keep push order, by each item's
// number when a stage may reorder them, and by position when numbers cannot be trusted.
enum class Settlement { HighestNumber, CountByNumber, CountByPosition };

Settlement settlement(const runtime::RunCore& core) {
  if (core.caller_supplied_sequence.load(std::memory_order_relaxed) ||
      core.unnumbered_output_pulled.load(std::memory_order_relaxed)) {
    return Settlement::CountByPosition;
  }
  if (core.graph_execution_ && core.graph_execution_->stage_may_reorder_outputs)
    return Settlement::CountByNumber;
  return Settlement::HighestNumber;
}

// True when the queue run() pulls the default output from holds no output, counting one that a
// pull took but can still put back.
bool default_output_queue_empty(const runtime::RunCore& core) {
  if (core.graph_execution_) {
    const auto& sinks = core.graph_execution_->sinks;
    const auto sink = sinks.find(core.graph_execution_->plan.default_output->node);
    // current_size, not size(): it also counts a slot a pull holds and may still restore.
    return sink != sinks.end() && sink->second && sink->second->stats().current_size == 0;
  }
  std::lock_guard<std::mutex> lock(core.pipeline.out_mu);
  return core.pipeline.out_queue.empty();
}

// run() would return the next output in order, so it refuses while a push() output is unpulled.
void throw_if_push_outputs_unpulled(const runtime::RunCore& core) {
  const auto enqueued = core.inputs_enqueued.load(std::memory_order_relaxed);
  // A failed Run (including a push after close_input) reports its own error from run().
  if (enqueued == core.last_run_mark.enqueued || !core.last_error().empty() ||
      core.push_refused_after_close.load(std::memory_order_relaxed))
    return;
  if (core.graph_execution_) {
    const auto& plan = core.graph_execution_->plan;
    if (!plan.default_input || !plan.default_output)
      return;
  } else if (!core.pipeline.supports_push || !core.pipeline.supports_pull) {
    return;
  }
  const bool counted = settlement(core) != Settlement::HighestNumber;
  if (counted) {
    // One settled item settles one pushed input. Core drops count only while no run() output is
    // owed, because the dropped item may be that run()'s.
    auto settled =
        core.push_items_settled.load(std::memory_order_relaxed) - core.last_run_mark.settled;
    if (!core.run_outputs_owed.load(std::memory_order_relaxed))
      settled += core.core_drops.load(std::memory_order_relaxed) - core.last_run_mark.dropped;
    if (enqueued - core.last_run_mark.enqueued <= settled)
      return;
  } else {
    const std::int64_t newest = core.graph_execution_
                                    ? core.newest_push_seq.load(std::memory_order_relaxed)
                                    : static_cast<std::int64_t>(next_input_number(core)) - 1;
    if (newest <= core.highest_pulled_seq.load(std::memory_order_relaxed))
      return;
    // Outputs arrive in order: once that queue dropped the newest and is empty, nothing is left.
    // Load the drop before locking the queue; the other order can miss an output a pull holds.
    if (newest <= core.highest_dropped_seq.load(std::memory_order_relaxed) &&
        default_output_queue_empty(core))
      return;
  }
  throw std::runtime_error(decorate_with_error_code(
      error_codes::kRuntimePull,
      std::string("Run::run: outputs of earlier push() calls have not been pulled, and run() "
                  "returns the next output in order, so it would return one of them. Pull them "
                  "first, or push() this input and pull() its output.") +
          (counted ? " This Run counts one pulled or dropped output per pushed input, because the "
                     "app set input_seq (on a graph, also orig_input_seq), an output had no "
                     "sequence, or a graph stage can reorder outputs (it runs several instances, "
                     "or it is not one of Core's fan-out and combine stages). If an input "
                     "produced no output, rebuild the Run."
                   : " An input that produced no output stays unpulled until the output of a later "
                     "pushed input is pulled.")));
}

// A timeout or interrupted wait leaves the remaining Async submissions in flight.
PullStatus pull_run_output(runtime::RunCore* core, int timeout_ms, std::size_t outputs_due,
                           Sample& out, PullError* err, std::uint64_t batch_size = 1) {
  if (!core) {
    pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                  "Run::pull: stream is closed");
    return PullStatus::Closed;
  }
  PullStatus status;
  try {
    status = core->pull_impl(timeout_ms, out, err, true, false, batch_size);
  } catch (...) {
    if (core->mode == RunMode::Async)
      core->run_outputs_owed.fetch_add(outputs_due, std::memory_order_relaxed);
    throw;
  }
  if (status == PullStatus::Timeout && core->mode == RunMode::Async) {
    const auto earlier = core->run_outputs_owed.fetch_add(outputs_due, std::memory_order_relaxed);
    if (core->caller_supplied_sequence.load(std::memory_order_relaxed)) {
      throw std::runtime_error(decorate_with_error_code(
          error_codes::kRuntimePull,
          "Run::run: timeout with caller-supplied input sequences (status=Timeout). A later output "
          "cannot be correlated safely. Drain outstanding outputs with pull() before retrying, "
          "or rebuild the Run if they never arrive."));
    }
    if (earlier) {
      throw std::runtime_error(decorate_with_error_code(
          error_codes::kRuntimePull,
          "Run::run: timeout waiting for output (status=Timeout). This call submitted its input. " +
              std::to_string(earlier) +
              " earlier output(s) remain unaccounted for. Please retry with a longer timeout "
              "or close and rebuild the Run or ModelRunner if outputs are dropped."));
    }
  }
  return status;
}

// The push keeps a sequence the caller already set, so its output cannot be told from a late one.
bool carries_caller_sequence(const runtime::RunCore& core, const Sample& inputs) {
  for (const auto& msg : inputs) {
    if (msg.input_seq >= 0 || (core.graph_execution_ && msg.orig_input_seq >= 0))
      return true;
  }
  return false;
}

// A route can fold several input fields into one submission. Count the items actually queued.
template <typename Enqueue>
std::uint64_t enqueue_run_inputs(runtime::RunCore* core, Enqueue&& enqueue,
                                 const Sample* inputs = nullptr) {
  if (core)
    throw_if_push_outputs_unpulled(*core);
  if (core && core->run_outputs_owed.load(std::memory_order_relaxed)) {
    if (core->caller_supplied_sequence.load(std::memory_order_relaxed))
      throw_uncorrelated_run_recovery();
    discard_ready_run_outputs(*core);
    if (inputs && core->run_outputs_owed.load(std::memory_order_relaxed) &&
        carries_caller_sequence(*core, *inputs))
      throw_uncorrelated_run_recovery();
  }
  const std::uint64_t before = core ? core->inputs_enqueued.load(std::memory_order_relaxed) : 0U;
  if (core) {
    // Until the submission is marked, whatever leaves the Run is run()'s own.
    core->run_inputs_end.store(std::numeric_limits<std::int64_t>::max(), std::memory_order_relaxed);
  }
  try {
    enqueue();
    if (core)
      mark_run_submissions(*core);
  } catch (...) {
    if (core)
      mark_run_submissions(*core);
    if (core && core->mode == RunMode::Async) {
      core->run_outputs_owed.fetch_add(core->inputs_enqueued.load(std::memory_order_relaxed) -
                                           before,
                                       std::memory_order_relaxed);
    }
    throw;
  }
  return core ? core->inputs_enqueued.load(std::memory_order_relaxed) - before : 0U;
}

struct SegmentInfo {
  std::string plugin;
  std::string name;
  std::string config;
};

std::string parse_first_token(const std::string& seg) {
  size_t i = 0;
  while (i < seg.size() && std::isspace(static_cast<unsigned char>(seg[i])))
    ++i;
  size_t j = i;
  while (j < seg.size() && !std::isspace(static_cast<unsigned char>(seg[j])))
    ++j;
  if (j <= i)
    return {};
  return seg.substr(i, j - i);
}

std::string parse_key_value(const std::string& seg, const std::string& key) {
  const size_t pos = seg.find(key);
  if (pos == std::string::npos)
    return {};
  size_t i = pos + key.size();
  while (i < seg.size() && std::isspace(static_cast<unsigned char>(seg[i])))
    ++i;
  if (i >= seg.size())
    return {};
  if (seg[i] == '"') {
    size_t j = i + 1;
    while (j < seg.size() && seg[j] != '"')
      ++j;
    if (j <= i + 1)
      return {};
    return seg.substr(i + 1, j - i - 1);
  }
  size_t j = i;
  while (j < seg.size() && !std::isspace(static_cast<unsigned char>(seg[j])) && seg[j] != '!') {
    ++j;
  }
  if (j <= i)
    return {};
  return seg.substr(i, j - i);
}

std::vector<SegmentInfo> parse_pipeline_segments(const std::string& pipeline) {
  std::vector<SegmentInfo> out;
  if (pipeline.empty())
    return out;
  size_t start = 0;
  while (start < pipeline.size()) {
    const size_t bang = pipeline.find('!', start);
    const std::string part =
        (bang == std::string::npos) ? pipeline.substr(start) : pipeline.substr(start, bang - start);
    start = (bang == std::string::npos) ? pipeline.size() : bang + 1;
    const std::string seg = trim_copy(part);
    if (seg.empty())
      continue;
    SegmentInfo info;
    info.plugin = parse_first_token(seg);
    info.name = parse_key_value(seg, "name=");
    info.config = parse_key_value(seg, "config=");
    out.push_back(std::move(info));
  }
  return out;
}

bool read_json_file(const std::string& path, nlohmann::json& out) {
  if (path.empty())
    return false;
  std::ifstream in(path);
  if (!in.is_open())
    return false;
  try {
    in >> out;
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

bool is_detess_segment(const SegmentInfo& seg) {
  const std::string pl = lower_copy(seg.plugin);
  const std::string nl = lower_copy(seg.name);
  const std::string cl = lower_copy(seg.config);
  return (pl.find("detess") != std::string::npos) || (nl.find("detess") != std::string::npos) ||
         (cl.find("detess") != std::string::npos);
}

bool is_preproc_segment(const SegmentInfo& seg) {
  const std::string pl = lower_copy(seg.plugin);
  const std::string nl = lower_copy(seg.name);
  const std::string cl = lower_copy(seg.config);
  return (pl.find("processcvu") != std::string::npos) &&
         ((nl.find("preproc") != std::string::npos) || (cl.find("preproc") != std::string::npos) ||
          (cl.find("quant") != std::string::npos) || (cl.find("tess") != std::string::npos));
}

bool is_mla_segment(const SegmentInfo& seg) {
  const std::string pl = lower_copy(seg.plugin);
  const std::string nl = lower_copy(seg.name);
  const std::string cl = lower_copy(seg.config);
  return (pl.find("processmla") != std::string::npos) ||
         (nl.find("processmla") != std::string::npos) ||
         (cl.find("process_mla") != std::string::npos);
}

void dump_detess_output_pool(GstElement* pipeline, const std::string& elem_name) {
  if (!pipeline || elem_name.empty())
    return;
  GstElement* elem = gst_bin_get_by_name(GST_BIN(pipeline), elem_name.c_str());
  if (!elem) {
    std::fprintf(stderr, "[DIAG] detess_pool: element %s not found\n", elem_name.c_str());
    return;
  }

  GstPad* pad = gst_element_get_static_pad(elem, "src");
  if (!pad) {
    gst_object_unref(elem);
    std::fprintf(stderr, "[DIAG] detess_pool: element %s missing src pad\n", elem_name.c_str());
    return;
  }

  GstCaps* caps = gst_pad_get_current_caps(pad);
  GstQuery* query = gst_query_new_allocation(caps, TRUE);
  gboolean ok = gst_pad_peer_query(pad, query);
  if (!ok) {
    ok = gst_pad_query(pad, query);
  }
  if (ok) {
    const guint pools = gst_query_get_n_allocation_pools(query);
    std::fprintf(stderr, "[DIAG] detess_pool element=%s pools=%u\n", elem_name.c_str(), pools);
    for (guint i = 0; i < pools; ++i) {
      GstBufferPool* pool = nullptr;
      guint size = 0;
      guint min_buffers = 0;
      guint max_buffers = 0;
      gst_query_parse_nth_allocation_pool(query, i, &pool, &size, &min_buffers, &max_buffers);
      std::fprintf(stderr, "[DIAG] detess_pool[%u] size=%u min=%u max=%u\n", i, size, min_buffers,
                   max_buffers);
      if (pool)
        gst_object_unref(pool);
    }
  } else {
    std::fprintf(stderr, "[DIAG] detess_pool: allocation query failed for %s\n", elem_name.c_str());
  }

  if (query)
    gst_query_unref(query);
  if (caps)
    gst_caps_unref(caps);
  gst_object_unref(pad);
  gst_object_unref(elem);
}

std::string available_output_names(const runtime::RunCore& core) {
  if (!core.graph_execution_) {
    return "[]";
  }
  std::vector<std::string> names;
  names.reserve(core.graph_execution_->plan.named_outputs.size());
  for (const auto& kv : core.graph_execution_->plan.named_outputs) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  std::ostringstream oss;
  oss << "[";
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0)
      oss << ", ";
    oss << names[i];
  }
  oss << "]";
  return oss.str();
}

std::optional<runtime::Endpoint> named_output_endpoint(const runtime::RunCore& core,
                                                       std::string_view output_name) {
  if (!core.graph_execution_) {
    return std::nullopt;
  }
  const auto& named = core.graph_execution_->plan.named_outputs;
  auto it = named.find(std::string(output_name));
  if (it == named.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::string default_output_name(const runtime::RunCore& core) {
  if (!core.graph_execution_ || !core.graph_execution_->plan.default_output.has_value()) {
    return "default";
  }
  const auto& def = *core.graph_execution_->plan.default_output;
  for (const auto& [name, ep] : core.graph_execution_->plan.named_outputs) {
    if (ep.node == def.node && ep.port == def.port && ep.kind == def.kind) {
      return name;
    }
  }
  return "default";
}

} // namespace

void runtime::RunCore::settle_departed_item(const Sample* item, bool pulled) {
  if (!owned_by_run.load(std::memory_order_relaxed)) {
    // No push tally on graph segment children and GraphRun cores. A pull still settles an owed
    // run() output, as on every core; a drop goes to the graph Run when this segment takes its
    // default input or ends at its default Output.
    if (pulled) {
      (void)settle_owed_run_output(*this);
    } else if (const auto owner = default_output_owner.lock()) {
      owner->settle_departed_item(item, false);
    }
    return;
  }
  const std::int64_t seq = item ? run_sequence(*this, *item) : -1;
  if (pulled) {
    if (seq >= 0) {
      raise_to(highest_pulled_seq, seq);
    } else {
      unnumbered_output_pulled.store(true, std::memory_order_relaxed);
    }
  }
  if (seq >= 0 && settlement(*this) == Settlement::CountByNumber) {
    if (seq >= run_inputs_end.load(std::memory_order_relaxed)) {
      push_items_settled.fetch_add(1, std::memory_order_relaxed); // a push after the last run()
    } else if (pulled) {
      (void)settle_owed_run_output(*this); // a timed-out run()'s late output
    }
  } else if (pulled) {
    // An output a timed-out run() owes is settled first, as run()'s late-output recovery expects.
    if (!settle_owed_run_output(*this))
      push_items_settled.fetch_add(1, std::memory_order_relaxed);
  } else {
    // May be an owed run() output; the check credits it only while none is owed.
    core_drops.fetch_add(1, std::memory_order_relaxed);
  }
}

void runtime::RunCore::settle_dropped_output(const Sample& output) {
  // A graph child core's queue sits before the Output: it records nothing and only forwards.
  if (owned_by_run.load(std::memory_order_relaxed))
    raise_to(highest_dropped_seq, run_sequence(*this, output));
  settle_departed_item(&output, false);
}

std::optional<SourceEvent> Run::poll_source_event() {
  return core_ && core_->source_events ? core_->source_events->pop() : std::nullopt;
}

PullStatus Run::pull(int timeout_ms, Sample& out, PullError* err) {
  if (!core_) {
    pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                  "Run::pull: stream is closed");
    return PullStatus::Closed;
  }
  return core_->pull(timeout_ms, out, err);
}

PullStatus Run::pull(std::string_view output_name, int timeout_ms, Sample& out, PullError* err) {
  if (output_name.empty()) {
    pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                  "Run::pull(name): output name is empty");
    return PullStatus::Error;
  }
  if (!core_) {
    pipeline_internal::error_util::set_pull_error(err, error_codes::kRuntimePull,
                                                  "Run::pull(name): stream is closed");
    return PullStatus::Closed;
  }
  return core_->pull_named_output(output_name, timeout_ms, out, err);
}

bool runtime::RunCore::attach_public_output_loan(Sample& sample, std::string* err) {
  return attach_public_holder_loan_or_error(*this, sample, err);
}

PullStatus runtime::RunCore::pull(int timeout_ms, Sample& out, PullError* err,
                                  bool acquire_output_loan, bool defer_source_stop) {
  return pull_impl(timeout_ms, out, err, acquire_output_loan, defer_source_stop, 0);
}

PullStatus runtime::RunCore::pull_impl(int timeout_ms, Sample& out, PullError* err,
                                       bool acquire_output_loan, bool defer_source_stop,
                                       std::uint64_t run_sequence_count) {
  const auto pull_started_at = std::chrono::steady_clock::now();
  pipeline_internal::error_util::set_pull_error(err, "", "");
  const auto set_terminal_error = [&](const std::string& code, const std::string& message) {
    pipeline_internal::error_util::set_pull_error(err, code, message);
  };

  auto* st = this;
  if (st->graph_execution_) {
    const auto& endpoint = st->graph_execution_->plan.default_output;
    if (!endpoint.has_value()) {
      set_terminal_error(error_codes::kRuntimePull,
                         "Run::pull: graph has no unambiguous default output; use pull(name, "
                         "...). Available outputs: " +
                             available_output_names(*this));
      return PullStatus::Error;
    }
    Sample value;
    const PullStatus graph_status =
        pull_graph_output_with_public_loan(*st, endpoint->node, timeout_ms, "Run::pull", value, err,
                                           acquire_output_loan, run_sequence_count);
    if (graph_status == PullStatus::Ok) {
      const auto now = std::chrono::steady_clock::now();
      st->record_graph_sample_output(default_output_name(*st), value, now);
      runtime::trace_graph_message_event(runtime::TraceGraphMessageEventType::GraphOutputPull,
                                         st->graph_execution_.get(), runtime::invalid_edge_index(),
                                         value, default_output_name(*st));
      out = std::move(value);
      st->outputs_pulled.fetch_add(1, std::memory_order_relaxed);
      // A matching run() result belongs to this call. Only a manual pull
      // can settle an earlier submission without discarding it.
      if (run_sequence_count == 0)
        st->settle_departed_item(&out, true);
      std::lock_guard<std::mutex> timing_lock(st->latency_mu);
      if (!st->pull_timing_init) {
        st->first_pull_at = now;
        st->pull_timing_init = true;
      }
      st->last_pull_at = now;
      return PullStatus::Ok;
    }
    return graph_status;
  }
  if (!st->pipeline.supports_pull) {
    set_terminal_error(error_codes::kRuntimePull,
                       "Run::pull: pipeline has no Output (pull not supported)");
    return PullStatus::Error;
  }
  auto diag = st->pipeline.stream.diag_ctx();
  const auto handle_stream_error = [&](const std::string& msg) {
    std::optional<PullError> typed = st->last_error_detail();
    if (typed.has_value() && !typed->report.has_value()) {
      auto settle_timeout = kPullErrorSettleTimeout;
      if (timeout_ms >= 0) {
        const auto elapsed = std::chrono::steady_clock::now() - pull_started_at;
        settle_timeout = std::min(settle_timeout,
                                  std::max(std::chrono::milliseconds::zero(),
                                           std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::milliseconds(timeout_ms) - elapsed)));
      }
      typed = st->wait_for_report_bearing_error(settle_timeout);
    }
    if (typed.has_value() && typed->report.has_value()) {
      if (err)
        *err = *typed;
      if (typed->code == error_codes::kUnexpectedEos)
        stop();
      return PullStatus::Error;
    }
    GraphReport rep = diag ? diag->snapshot_basic() : GraphReport{};
    std::string code = rep.error_code;
    if (code.empty() && typed.has_value()) {
      code = typed->code;
    }
    if (code.empty()) {
      code = error_codes::kRuntimeElementFailed;
    }
    std::string note = typed.has_value() && !typed->message.empty() ? typed->message : msg;
    rep.error_code = code;
    rep.repro_note = note;
    pipeline_internal::error_util::set_pull_error(err, std::move(code), std::move(note),
                                                  std::move(rep));
    return PullStatus::Error;
  };

  // Downstream EOS is reported after outputs the worker already published.
  const auto error_before_queued_output = [&]() {
    auto msg = last_error();
    if (!msg.empty()) {
      auto detail = last_error_detail();
      if (detail && detail->code == error_codes::kUnexpectedEos)
        msg.clear();
    }
    return msg;
  };

  const std::string early_err = error_before_queued_output();
  if (!early_err.empty()) {
    return handle_stream_error(early_err);
  }

  auto done = [&]() {
    if (st->pipeline.supports_push) {
      const auto outputs_done = st->outputs_pulled.load() + st->outputs_dropped.load();
      return st->pipeline.input_closed && st->pipeline.input_thread_done.load() &&
             outputs_done >= st->inputs_pushed.load() && st->pipeline.out_queue.empty();
    }
    return (st->stop_requested.load() || !st->pipeline.stream.running()) &&
           st->pipeline.out_queue.empty();
  };
  const auto wait_ready = [&](std::unique_lock<std::mutex>& lock) {
    while (!st->pipeline.out_queue.empty() &&
           is_late_output(*st, st->pipeline.out_queue.front(), run_sequence_count)) {
      {
        Sample discarded = std::move(st->pipeline.out_queue.front());
        st->pipeline.out_queue.pop_front();
        st->pipeline.out_cv.notify_one();
        lock.unlock();
        drop_run_output(*st, discarded);
      }
      lock.lock();
    }
    return st->stop_requested.load() || !st->pipeline.out_queue.empty() || done() ||
           (st->pipeline.supports_push && !st->pipeline.stream.running());
  };

  std::optional<std::chrono::steady_clock::time_point> deadline;
  if (timeout_ms >= 0) {
    deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  }

  std::unique_lock<std::mutex> lock(st->pipeline.out_mu);
  if (timeout_ms < 0) {
    while (!wait_ready(lock)) {
      const std::string loop_err = last_error();
      if (!loop_err.empty()) {
        lock.unlock();
        return handle_stream_error(loop_err);
      }
      st->pipeline.out_cv.wait_for(lock, kPullWaitPollQuantum);
    }
  } else {
    while (!wait_ready(lock)) {
      const std::string loop_err = last_error();
      if (!loop_err.empty()) {
        lock.unlock();
        return handle_stream_error(loop_err);
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= *deadline) {
        lock.unlock();
        if (timeout_ms == 0) {
          // A zero-timeout pull is a non-blocking poll. This is used by pull_samples()
          // to drain already-queued outputs after it has received the first sample, so
          // "no extra sample available right now" must not look like a real stall.
          return PullStatus::Timeout;
        }
        if (env_bool("SIMA_PULL_TIMEOUT_DIAG", true) &&
            !st->pipeline.pull_timeout_logged.exchange(true)) {
          const auto diag = st->pipeline.stream.diag_ctx();
          if (diag) {
            std::ostringstream oss;
            oss << "[DIAG] pull_timeout Run::pull\n";
            const auto launch = diag->redacted_pipeline_string();
            if (!launch.empty()) {
              oss << "Pipeline:\n" << launch << "\n";
            }
            const std::string boundary = pipeline_internal::boundary_summary(diag);
            if (!boundary.empty())
              oss << boundary;
            const std::string flow = pipeline_internal::element_flow_summary(diag);
            if (!flow.empty())
              oss << flow;
            std::fprintf(stderr, "%s", oss.str().c_str());

            if (!launch.empty()) {
              const auto segs = parse_pipeline_segments(launch);
              for (const auto& seg : segs) {
                const bool detess = is_detess_segment(seg);
                const bool preproc = is_preproc_segment(seg);
                const bool mla = is_mla_segment(seg);
                if (!detess && !preproc && !mla)
                  continue;
                if (!seg.config.empty()) {
                  nlohmann::json j;
                  if (read_json_file(seg.config, j)) {
                    const char* label =
                        detess ? "detess_config" : (preproc ? "preproc_config" : "mla_config");
                    std::fprintf(stderr, "[DIAG] %s plugin=%s name=%s config=%s\n%s\n", label,
                                 seg.plugin.c_str(), seg.name.empty() ? "<none>" : seg.name.c_str(),
                                 seg.config.c_str(), j.dump(2).c_str());
                  } else {
                    const char* label =
                        detess ? "detess_config" : (preproc ? "preproc_config" : "mla_config");
                    std::fprintf(stderr, "[DIAG] %s plugin=%s name=%s config=%s read_failed\n",
                                 label, seg.plugin.c_str(),
                                 seg.name.empty() ? "<none>" : seg.name.c_str(),
                                 seg.config.c_str());
                  }
                }
                // This query path can block inside GStreamer pad locks when the
                // pipeline is already stalled. Keep it opt-in for deep debugging.
                if (detess && env_bool("SIMA_PULL_TIMEOUT_POOL_DIAG", false)) {
                  GstElement* pipeline = st->pipeline.stream.pipeline_handle();
                  if (pipeline && !seg.name.empty()) {
                    dump_detess_output_pool(pipeline, seg.name);
                  }
                }
              }
            }
          }
        }
        set_terminal_error(error_codes::kRuntimePull, "Run::pull: timeout waiting for output");
        return PullStatus::Timeout;
      }
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now);
      st->pipeline.out_cv.wait_for(lock, std::min(kPullWaitPollQuantum, remaining));
    }
  }

  while (!st->pipeline.out_queue.empty()) {
    std::string loan_error;
    if (acquire_output_loan &&
        !attach_public_holder_loan_or_error(*st, st->pipeline.out_queue.front(), &loan_error)) {
      const std::string& segment = st->pipeline.loan_stall_label;
      const std::string message =
          "Run::pull" + (segment.empty() ? std::string() : " (" + segment + ")") + ": " +
          (loan_error.empty() ? std::string("zero-copy output loan unavailable") : loan_error) +
          "; release older zero-copy outputs and retry";
      warn_if_loan_stalled(st->pipeline.loan_stall, st->pipeline.loan_stall_warn_after, message);

      const std::string loop_err = error_before_queued_output();
      if (!loop_err.empty()) {
        lock.unlock();
        return handle_stream_error(loop_err);
      }
      // The frame stays queued; stop() ends a wait for a loan that may never be released and
      // reports a recorded error, also a held-back end of stream, before the loan message.
      if (st->stop_started.load()) {
        const std::string stop_err = last_error();
        lock.unlock();
        if (!stop_err.empty()) {
          return handle_stream_error(stop_err);
        }
        set_terminal_error(error_codes::kRuntimePull, message);
        return PullStatus::Error;
      }

      if (timeout_ms == 0) {
        lock.unlock();
        set_terminal_error(error_codes::kRuntimePull, message);
        return PullStatus::Timeout;
      }
      if (timeout_ms > 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= *deadline) {
          lock.unlock();
          set_terminal_error(error_codes::kRuntimePull, message);
          return PullStatus::Timeout;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now);
        st->pipeline.out_cv.wait_for(lock, std::min(kPullWaitPollQuantum, remaining));
      } else {
        st->pipeline.out_cv.wait_for(lock, kPullWaitPollQuantum);
      }
      continue;
    }
    out = std::move(st->pipeline.out_queue.front());
    st->pipeline.out_queue.pop_front();
    st->pipeline.loan_stall = {};
    st->outputs_pulled.fetch_add(1, std::memory_order_relaxed);
    if (run_sequence_count == 0)
      st->settle_departed_item(&out, true);
    {
      const auto now = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> timing_lock(st->latency_mu);
      if (!st->pull_timing_init) {
        st->first_pull_at = now;
        st->pull_timing_init = true;
      }
      st->last_pull_at = now;
    }
    lock.unlock();
    st->pipeline.out_cv.notify_one();
    if (st->push_sample_policy != runtime::PushSamplePolicy::PreserveSample) {
      pipeline_internal::release_realtime_frame_credits_for_sample(out, "async-output-pull");
    }
    return PullStatus::Ok;
  }

  const bool is_done = done();
  const bool source_eos =
      is_done && !st->pipeline.supports_push && st->pipeline.stream.reached_eos();
  auto& close_detail = st->pipeline.source_close_detail;
  if (source_eos && !close_detail)
    close_detail = st->pipeline.stream.source_close_detail();
  const bool source_disconnected = close_detail.has_value();
  if (source_disconnected && err)
    *err = *close_detail;
  lock.unlock();

  const std::string late_err = last_error();
  if (!late_err.empty()) {
    return handle_stream_error(late_err);
  }

  if (is_done) {
    if (source_disconnected) {
      // A graph transport publishes this closure before stopping its child.
      if (defer_source_stop)
        return PullStatus::Closed;
    } else if (source_eos) {
      set_terminal_error(error_codes::kSourceEnded,
                         "Run::pull: input source reached end of stream");
    } else {
      set_terminal_error(error_codes::kRuntimePull, "Run::pull: stream closed");
    }
    stop();
    return PullStatus::Closed;
  }

  set_terminal_error(error_codes::kRuntimePull, "Run::pull: stream closed before output");
  return PullStatus::Closed;
}

PullStatus runtime::RunCore::pull_named_output(std::string_view output_name, int timeout_ms,
                                               Sample& out, PullError* err) {
  pipeline_internal::error_util::set_pull_error(err, "", "");
  const auto set_terminal_error = [&](const std::string& code, const std::string& message) {
    pipeline_internal::error_util::set_pull_error(err, code, message);
  };

  if (!graph_execution_) {
    set_terminal_error(error_codes::kRuntimePull,
                       "Run::pull(name): named outputs require a graph-backed Run");
    return PullStatus::Error;
  }
  if (output_name.empty()) {
    set_terminal_error(error_codes::kRuntimePull, "Run::pull(name): output name is empty");
    return PullStatus::Error;
  }
  const auto endpoint = named_output_endpoint(*this, output_name);
  if (!endpoint.has_value()) {
    set_terminal_error(error_codes::kRuntimePull, "Run::pull(\"" + std::string(output_name) +
                                                      "\"): unknown output. Available outputs: " +
                                                      available_output_names(*this));
    return PullStatus::Error;
  }

  Sample value;
  const PullStatus graph_status = pull_graph_output_with_public_loan(
      *this, endpoint->node, timeout_ms, "Run::pull(\"" + std::string(output_name) + "\")", value,
      err);
  if (graph_status == PullStatus::Ok) {
    const auto now = std::chrono::steady_clock::now();
    record_graph_sample_output(output_name, value, now);
    runtime::trace_graph_message_event(runtime::TraceGraphMessageEventType::GraphOutputPull,
                                       graph_execution_.get(), runtime::invalid_edge_index(), value,
                                       output_name);
    out = std::move(value);
    outputs_pulled.fetch_add(1, std::memory_order_relaxed);
    const auto& default_output = graph_execution_->plan.default_output;
    if (default_output.has_value() && default_output->node == endpoint->node) {
      settle_departed_item(&out, true);
    }
    std::lock_guard<std::mutex> timing_lock(latency_mu);
    if (!pull_timing_init) {
      first_pull_at = now;
      pull_timing_init = true;
    }
    last_pull_at = now;
    return PullStatus::Ok;
  }
  return graph_status;
}

std::optional<Sample> runtime::RunCore::pull_optional(int timeout_ms) {
  Sample out;
  PullError err;
  const PullStatus status = pull(timeout_ms, out, &err);
  if (status == PullStatus::Ok) {
    return out;
  }
  if (status == PullStatus::Error) {
    if (err.report.has_value()) {
      GraphReport rep = std::move(*err.report);
      if (rep.error_code.empty()) {
        rep.error_code = err.code.empty() ? error_codes::kRuntimePull : err.code;
      }
      if (rep.repro_note.empty()) {
        rep.repro_note = pipeline_internal::error_util::append_hint(
            "Run::pull: pull returned Error without report details",
            "inspect the attached GraphReport diagnostics for root cause.");
      }
      const std::string msg = err.message.empty()
                                  ? decorate_with_error_code(rep.error_code, rep.repro_note)
                                  : err.message;
      throw NeatError(msg, std::move(rep));
    }
    if (!err.message.empty()) {
      throw std::runtime_error(decorate_with_error_code(
          err.code.empty() ? std::string(error_codes::kRuntimePull) : err.code, err.message));
    }
    const std::string last_err = last_error();
    const std::string msg =
        last_err.empty() ? pipeline_internal::error_util::append_hint(
                               "Run::pull: pull returned Error without detail",
                               "inspect the attached GraphReport diagnostics for root cause.")
                         : pipeline_internal::error_util::append_hint(
                               "Run::pull: " + last_err,
                               "inspect the attached GraphReport diagnostics for root cause.");
    throw std::runtime_error(decorate_with_error_code(error_codes::kRuntimePull, msg));
  }
  return std::nullopt;
}

void Run::require_async_pull_mode(const char* where) const {
  if (core_ && core_->mode == RunMode::Sync) {
    throw std::runtime_error(decorate_with_error_code(
        error_codes::kRuntimePull, std::string(where ? where : "Run") +
                                       ": pull is not allowed in sync mode; use run(...) instead"));
  }
}

std::optional<Sample> Run::pull(int timeout_ms) {
  require_async_pull_mode("Run::pull");
  return core_ ? core_->pull_optional(timeout_ms) : std::nullopt;
}

std::optional<Sample> Run::pull(std::string_view output_name, int timeout_ms) {
  require_async_pull_mode("Run::pull(name)");
  Sample out;
  PullError err;
  const PullStatus status = pull(output_name, timeout_ms, out, &err);
  if (status == PullStatus::Ok) {
    return out;
  }
  if (status == PullStatus::Error) {
    throw_pull_failure_with_context("Run::pull(name)", status, std::move(err), last_error());
  }
  return std::nullopt;
}

TensorList Run::pull_tensors(int timeout_ms) {
  require_async_pull_mode("Run::pull_tensors");
  Sample out;
  PullError err;
  const PullStatus status = pull(timeout_ms, out, &err);
  if (status == PullStatus::Ok) {
    return tensors_from_sample(out, true);
  }
  if (status == PullStatus::Timeout || status == PullStatus::Closed) {
    return {};
  }
  throw_pull_failure_with_context("Run::pull_tensors", status, std::move(err), last_error());
}

TensorList Run::pull_tensors(std::string_view output_name, int timeout_ms) {
  require_async_pull_mode("Run::pull_tensors(name)");
  Sample out;
  PullError err;
  const PullStatus status = pull(output_name, timeout_ms, out, &err);
  if (status == PullStatus::Ok) {
    return tensors_from_sample(out, true);
  }
  if (status == PullStatus::Timeout || status == PullStatus::Closed) {
    return {};
  }
  throw_pull_failure_with_context("Run::pull_tensors(name)", status, std::move(err), last_error());
}

Sample Run::pull_samples(int timeout_ms) {
  require_async_pull_mode("Run::pull_samples");
  Sample out;
  auto start = std::chrono::steady_clock::now();
  while (true) {
    PullError err;
    Sample sample;
    int remaining = timeout_ms;
    if (timeout_ms >= 0) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count();
      remaining = static_cast<int>(timeout_ms - elapsed);
      if (remaining < 0) {
        remaining = 0;
      }
    }
    const PullStatus status = pull(out.empty() ? remaining : 0, sample, &err);
    if (status == PullStatus::Ok) {
      out.push_back(std::move(sample));
      continue;
    }
    if ((status == PullStatus::Timeout || status == PullStatus::Closed) && !out.empty()) {
      return out;
    }
    if (status == PullStatus::Timeout || status == PullStatus::Closed) {
      return out;
    }
    throw_pull_failure_with_context("Run::pull_samples", status, std::move(err), last_error());
  }
}

Sample Run::pull_samples(std::string_view output_name, int timeout_ms) {
  require_async_pull_mode("Run::pull_samples(name)");
  Sample out;
  auto start = std::chrono::steady_clock::now();
  while (true) {
    PullError err;
    Sample sample;
    int remaining = timeout_ms;
    if (timeout_ms >= 0) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count();
      remaining = static_cast<int>(timeout_ms - elapsed);
      if (remaining < 0) {
        remaining = 0;
      }
    }
    const PullStatus status = pull(output_name, out.empty() ? remaining : 0, sample, &err);
    if (status == PullStatus::Ok) {
      out.push_back(std::move(sample));
      continue;
    }
    if ((status == PullStatus::Timeout || status == PullStatus::Closed) && !out.empty()) {
      return out;
    }
    if (status == PullStatus::Timeout || status == PullStatus::Closed) {
      return out;
    }
    throw_pull_failure_with_context("Run::pull_samples(name)", status, std::move(err),
                                    last_error());
  }
}

TensorList Run::pull_tensors_strict(int timeout_ms) {
  Sample out;
  PullError err;
  const PullStatus status = pull_run_output(core_.get(), timeout_ms, 1U, out, &err);
  if (status == PullStatus::Ok) {
    // Normalise detection-stage output tags before unwrapping to TensorList so the
    // type-honest DetectionSpec slot is the source of truth even when the producing
    // stage only signalled via Sample-level payload_tag / format.
    tag_detection_format_in_sample(out);
    tag_feature_format_in_sample(out);
    return tensors_from_sample(out, true);
  }
  throw_pull_failure_with_context("Run::run", status, std::move(err), last_error());
}

Sample Run::pull_samples_strict(int timeout_ms) {
  Sample sample;
  PullError err;
  const PullStatus status = pull_run_output(core_.get(), timeout_ms, 1U, sample, &err);
  if (status == PullStatus::Ok) {
    tag_detection_format_in_sample(sample);
    tag_feature_format_in_sample(sample);
    return Sample{std::move(sample)};
  }
  throw_pull_failure_with_context("Run::run", status, std::move(err), last_error());
}

void Run::enqueue_run_images(const std::vector<cv::Mat>& inputs) {
  auto st = core_;
  run_internal::validate_image_inputs(inputs, "Run::run");
  if (!st) {
    throw_session_error(error_codes::kRuntimePush, "Run::run: stream is closed");
  }
  if (st->graph_execution_) {
    if (!push(inputs)) {
      throw_push_returned_false(*st);
    }
    return;
  }
  if (!st->pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::run: pipeline has no Input (push not supported)");
  }
  if (!input_options_expect_tensor_media_local(st->pipeline.tensor_input_opt_for_cv)) {
    if (inputs.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::run: raw-image ingress supports exactly one cv::Mat per inference item");
    }
    if (!push_impl(inputs.front(), true)) {
      throw_push_returned_false(*st);
    }
    return;
  }
  if (st->pipeline.input_route_processor) {
    st->pipeline.input_route_processor->validate_images(inputs, "Run::run");
  } else {
    for (const auto& input : inputs)
      validate_public_input(input, st->pipeline.tensor_input_opt_for_cv->options,
                            st->pipeline.stream_opt, "Run::run");
  }
  TensorList tensors;
  tensors.reserve(inputs.size());
  for (const auto& input : inputs) {
    tensors.emplace_back(tensor_from_cv_mat(input, st->pipeline.tensor_input_opt_for_cv->options,
                                            "Run::run(inputs)",
                                            st->pipeline.tensor_input_opt_for_cv->allocation));
  }
  if (!push_message_impl(pipeline_internal::sample_from_tensors_for_input(
                             tensors, st->pipeline.tensor_input_opt_for_cv->options),
                         true)) {
    throw_push_returned_false(*st);
  }
}

void Run::enqueue_run_tensors(const TensorList& inputs) {
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::run: empty tensor list");
  }
  if (core_ && core_->graph_execution_) {
    if (!push(inputs)) {
      throw_push_returned_false(*core_);
    }
    return;
  }
  if (core_ && core_->pipeline.input_route_processor) {
    if (!push_message_impl(
            core_->pipeline.input_route_processor->process_tensors(inputs, "Run::run"), true)) {
      throw_push_returned_false(*core_);
    }
    return;
  }
  const Sample sample = (core_ && core_->pipeline.tensor_input_opt_for_cv.has_value())
                            ? pipeline_internal::sample_from_tensors_for_input(
                                  inputs, core_->pipeline.tensor_input_opt_for_cv->options)
                            : sample_from_tensors(inputs);
  if (!push_message_impl(sample, true)) {
    throw_push_returned_false(*core_);
  }
}

void Run::enqueue_run_samples(const Sample& inputs) {
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::run: empty sample list");
  }
  if (core_ && core_->graph_execution_) {
    if (!push(inputs)) {
      throw_push_returned_false(*core_);
    }
    return;
  }
  if (core_ && core_->pipeline.input_route_processor) {
    if (!push_message_impl(
            core_->pipeline.input_route_processor->process_samples(inputs, "Run::run"), true)) {
      throw_push_returned_false(*core_);
    }
    return;
  }
  for (const auto& msg : inputs) {
    if (!push_sample_impl(msg, true)) {
      throw_push_returned_false(*core_);
    }
  }
}

TensorList Run::run(const std::vector<cv::Mat>& inputs, int timeout_ms) {
  const auto core = core_;
  enqueue_run_inputs(core.get(), [&] { enqueue_run_images(inputs); });
  return pull_tensors_strict(timeout_ms);
}

TensorList Run::run(const TensorList& inputs, int timeout_ms) {
  const auto core = core_;
  enqueue_run_inputs(core.get(), [&] { enqueue_run_tensors(inputs); });
  return pull_tensors_strict(timeout_ms);
}

Sample Run::run(const Sample& inputs, int timeout_ms) {
  const auto core = core_;
  const auto queued = enqueue_run_inputs(core.get(), [&] { enqueue_run_samples(inputs); }, &inputs);
  if (queued <= 1U) {
    return pull_samples_strict(timeout_ms);
  }
  Sample out;
  out.reserve(queued);
  for (std::uint64_t i = 0; i < queued; ++i) {
    Sample batch;
    PullError err;
    const PullStatus status =
        pull_run_output(core.get(), timeout_ms, queued - i, batch, &err, queued);
    if (status != PullStatus::Ok) {
      throw_pull_failure_with_context("Run::run", status, std::move(err), last_error());
    }
    tag_detection_format_in_sample(batch);
    tag_feature_format_in_sample(batch);
    if (batch.kind == SampleKind::Bundle) {
      for (auto& field : batch.fields) {
        out.push_back(std::move(field));
      }
    } else if (!batch.empty()) {
      out.push_back(std::move(batch));
    }
  }
  return out;
}

} // namespace simaai::neat
