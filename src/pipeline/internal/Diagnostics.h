#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/GraphReport.h"
#include "pipeline/internal/GstErrorNormalizer.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <glib.h>

namespace simaai::neat::pipeline_internal {

struct SegmentBuildPlan;

struct BoundaryFlowCounters {
  std::string boundary_name;
  int after_node_index = -1;
  int before_node_index = -1;

  std::atomic<uint64_t> in_buffers{0}, out_buffers{0};
  std::atomic<int64_t> last_in_pts_ns{-1}, last_out_pts_ns{-1};
  std::atomic<int64_t> last_in_wall_us{0}, last_out_wall_us{0};

  BoundaryFlowStats snapshot() const {
    BoundaryFlowStats s;
    s.boundary_name = boundary_name;
    s.after_node_index = after_node_index;
    s.before_node_index = before_node_index;

    s.in_buffers = in_buffers.load(std::memory_order_relaxed);
    s.out_buffers = out_buffers.load(std::memory_order_relaxed);
    s.last_in_pts_ns = last_in_pts_ns.load(std::memory_order_relaxed);
    s.last_out_pts_ns = last_out_pts_ns.load(std::memory_order_relaxed);
    s.last_in_wall_us = last_in_wall_us.load(std::memory_order_relaxed);
    s.last_out_wall_us = last_out_wall_us.load(std::memory_order_relaxed);
    return s;
  }
};

struct StageTimingStats {
  std::string stage_name;
  uint64_t samples = 0;
  uint64_t total_us = 0;
  uint64_t max_us = 0;
};

struct StageTimingCounters {
  std::string stage_name;
  std::atomic<uint64_t> samples{0};
  std::atomic<uint64_t> total_us{0};
  std::atomic<uint64_t> max_us{0};

  StageTimingStats snapshot() const {
    StageTimingStats s;
    s.stage_name = stage_name;
    s.samples = samples.load(std::memory_order_relaxed);
    s.total_us = total_us.load(std::memory_order_relaxed);
    s.max_us = max_us.load(std::memory_order_relaxed);
    return s;
  }
};

struct ElementTimingStats {
  std::string element_name;
  uint64_t samples = 0;
  uint64_t total_us = 0;
  uint64_t max_us = 0;
  uint64_t min_us = 0;
  uint64_t missed_in = 0;
  uint64_t missed_out = 0;
};

struct ElementFlowStats {
  std::string element_name;
  uint64_t in_buffers = 0;
  uint64_t out_buffers = 0;
  uint64_t in_bytes = 0;
  uint64_t out_bytes = 0;
  uint64_t caps_changes = 0;
};

struct ElementTimingKey {
  int64_t frame_id = -1;
  uint32_t stream_hash = 0;
};

struct ElementTimingKeyHash {
  size_t operator()(const ElementTimingKey& k) const {
    const size_t h1 = std::hash<int64_t>{}(k.frame_id);
    const size_t h2 = std::hash<uint32_t>{}(k.stream_hash);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

struct ElementTimingKeyEq {
  bool operator()(const ElementTimingKey& a, const ElementTimingKey& b) const {
    return a.frame_id == b.frame_id && a.stream_hash == b.stream_hash;
  }
};

struct ElementTimingCounters {
  std::string element_name;
  std::atomic<uint64_t> samples{0};
  std::atomic<uint64_t> total_us{0};
  std::atomic<uint64_t> max_us{0};
  std::atomic<uint64_t> min_us{0};
  std::atomic<uint64_t> missed_in{0};
  std::atomic<uint64_t> missed_out{0};
  std::mutex pending_mu;
  std::unordered_map<ElementTimingKey, int64_t, ElementTimingKeyHash, ElementTimingKeyEq> pending;
  // Fallback for simple 1:1 transform elements that replace GstBuffer objects or drop
  // GstSimaMeta between sink and src.  Enabled only for elements observed with exactly one
  // sink pad and one src pad at probe attachment time, so FIFO order is a safe approximation.
  std::deque<int64_t> pending_fifo;
  bool fifo_match_enabled = false;
  size_t max_pending = 1024;

  ElementTimingStats snapshot() const {
    ElementTimingStats s;
    s.element_name = element_name;
    s.samples = samples.load(std::memory_order_relaxed);
    s.total_us = total_us.load(std::memory_order_relaxed);
    s.max_us = max_us.load(std::memory_order_relaxed);
    s.min_us = min_us.load(std::memory_order_relaxed);
    s.missed_in = missed_in.load(std::memory_order_relaxed);
    s.missed_out = missed_out.load(std::memory_order_relaxed);
    return s;
  }
};

struct ElementFlowCounters {
  std::string element_name;
  std::atomic<uint64_t> in_buffers{0};
  std::atomic<uint64_t> out_buffers{0};
  std::atomic<uint64_t> in_bytes{0};
  std::atomic<uint64_t> out_bytes{0};
  std::atomic<uint64_t> caps_changes{0};

  ElementFlowStats snapshot() const {
    ElementFlowStats s;
    s.element_name = element_name;
    s.in_buffers = in_buffers.load(std::memory_order_relaxed);
    s.out_buffers = out_buffers.load(std::memory_order_relaxed);
    s.in_bytes = in_bytes.load(std::memory_order_relaxed);
    s.out_bytes = out_bytes.load(std::memory_order_relaxed);
    s.caps_changes = caps_changes.load(std::memory_order_relaxed);
    return s;
  }
};

// Phase A: per-pad timing.  Captures the metrics the per-element aggregate
// loses: inter-arrival cadence per pad (so multi-input elements like EVO
// multibuff preprocess can report sink_0 vs sink_1 separately) and queue-wait
// per sink pad (time the buffer spent on the upstream queue between the
// previous src departure and arrival here).  Together these localize where
// the 50-60% non-kernel overhead goes.
struct ElementPadTimingStats {
  std::string element_name;
  std::string pad_name;
  bool is_sink = false;
  std::string transport_from_element_name;
  std::string transport_to_element_name;
  uint64_t samples = 0;
  uint64_t inter_arrival_total_us = 0;
  uint64_t inter_arrival_max_us = 0;
  uint64_t queue_wait_samples = 0;
  uint64_t queue_wait_total_us = 0;
  uint64_t queue_wait_max_us = 0;
  uint64_t bytes = 0;
};

struct ElementPadTimingCounters {
  std::string element_name;
  std::string pad_name;
  bool is_sink = false;
  std::string transport_from_element_name;
  std::string transport_to_element_name;
  std::atomic<uint64_t> samples{0};
  std::atomic<uint64_t> inter_arrival_total_us{0};
  std::atomic<uint64_t> inter_arrival_max_us{0};
  std::atomic<int64_t> last_arrival_us{-1};
  std::atomic<uint64_t> queue_wait_samples{0};
  std::atomic<uint64_t> queue_wait_total_us{0};
  std::atomic<uint64_t> queue_wait_max_us{0};
  std::atomic<uint64_t> bytes{0};

  ElementPadTimingStats snapshot() const {
    ElementPadTimingStats s;
    s.element_name = element_name;
    s.pad_name = pad_name;
    s.is_sink = is_sink;
    s.transport_from_element_name = transport_from_element_name;
    s.transport_to_element_name = transport_to_element_name;
    s.samples = samples.load(std::memory_order_relaxed);
    s.inter_arrival_total_us = inter_arrival_total_us.load(std::memory_order_relaxed);
    s.inter_arrival_max_us = inter_arrival_max_us.load(std::memory_order_relaxed);
    s.queue_wait_samples = queue_wait_samples.load(std::memory_order_relaxed);
    s.queue_wait_total_us = queue_wait_total_us.load(std::memory_order_relaxed);
    s.queue_wait_max_us = queue_wait_max_us.load(std::memory_order_relaxed);
    s.bytes = bytes.load(std::memory_order_relaxed);
    return s;
  }
};

struct NextCpuDecision {
  int node_index = -1;
  std::string node_kind;
  std::string node_label;
  std::string next_cpu;
  bool applied = false;
};

struct DiagCtx {
  std::string pipeline_string;
  std::vector<NodeReport> node_reports;

  bool queue2_enabled = false;
  int queue2_depth = 0;
  std::vector<NextCpuDecision> next_cpu_decisions;

  mutable std::mutex bus_mu;
  // Bounded: the first kBusHead and last kBusTail non-ERROR entries; ERROR entries are always kept.
  std::vector<BusMessage> bus;             // until kBusHead non-ERROR entries; guarded by bus_mu
  std::deque<BusMessage> bus_tail;         // every later entry; guarded by bus_mu
  std::size_t bus_head_kept = 0;           // non-ERROR entries in bus; guarded by bus_mu
  std::size_t bus_tail_kept = 0;           // non-ERROR entries in bus_tail; guarded by bus_mu
  std::uint64_t bus_dropped = 0;           // guarded by bus_mu
  int64_t bus_dropped_us = 0;              // time of the last drop; guarded by bus_mu
  std::set<std::string> reported_warnings; // guarded by bus_mu

  std::vector<std::unique_ptr<BoundaryFlowCounters>> boundaries;
  std::vector<std::unique_ptr<StageTimingCounters>> stage_timings;
  std::vector<std::unique_ptr<ElementTimingCounters>> element_timings;
  std::vector<std::unique_ptr<ElementFlowCounters>> element_flows;
  // Phase A: per-pad timing — extends element_timings with a per-pad
  // breakdown so we can attribute the 50–60% non-kernel overhead to specific
  // pads (multibuff sink_0 vs sink_1, queue waits between elements, etc.).
  std::vector<std::unique_ptr<ElementPadTimingCounters>> element_pad_timings;
  std::mutex element_pad_timings_mu; // guards lazy-creation of new pad rows

  bool has_build_adaptation = false;
  BuildAdaptationSummary build_adaptation;

  // Written once before parse; read by Model::execution_plan().
  std::shared_ptr<const SegmentBuildPlan> build_plan;

  static int64_t now_us() {
    return (int64_t)g_get_monotonic_time();
  }

  static constexpr std::size_t kBusHead = 64;
  static constexpr std::size_t kBusTail = 192;
  static bool is_error_type(const std::string& type) {
    return g_ascii_strcasecmp(type.c_str(), "error") == 0;
  }
  void push_bus(const std::string& type, const std::string& src, const std::string& detail) {
    BusMessage m{redact_gst_credentials(type), redact_gst_credentials(src),
                 redact_gst_credentials(detail), now_us()};
    const bool error = is_error_type(type);
    std::lock_guard<std::mutex> lk(bus_mu);
    if (bus_tail.empty() && (error || bus_head_kept < kBusHead)) {
      bus_head_kept += error ? 0U : 1U;
      bus.push_back(std::move(m));
      return;
    }
    bus_tail_kept += error ? 0U : 1U;
    bus_tail.push_back(std::move(m));
    if (bus_tail_kept <= kBusTail)
      return;
    const auto oldest = std::find_if(bus_tail.begin(), bus_tail.end(),
                                     [](const BusMessage& b) { return !is_error_type(b.type); });
    bus_dropped_us = oldest->wall_time_us;
    bus_tail.erase(oldest);
    --bus_tail_kept;
    ++bus_dropped;
  }

  // True the first time this DiagCtx sees a warning line, for up to kMaxReportedWarnings lines;
  // report_accelerator_warning (GstDiagnosticsUtil.cpp:620) prints only those.
  static constexpr std::size_t kMaxReportedWarnings = 64;
  bool first_warning(const std::string& line) {
    std::lock_guard<std::mutex> lk(bus_mu);
    return reported_warnings.size() < kMaxReportedWarnings && reported_warnings.insert(line).second;
  }

  std::string redacted_pipeline_string() const {
    return redact_gst_credentials(pipeline_string);
  }

  GraphReport snapshot_basic() const {
    GraphReport rep;
    const std::string report_pipeline = redacted_pipeline_string();
    rep.pipeline_string = report_pipeline;
    rep.nodes = node_reports;
    for (NodeReport& node : rep.nodes) {
      node.kind = redact_gst_credentials(std::move(node.kind));
      node.user_label = redact_gst_credentials(std::move(node.user_label));
      node.backend_fragment = redact_gst_credentials(std::move(node.backend_fragment));
      for (std::string& element : node.elements) {
        element = redact_gst_credentials(std::move(element));
      }
    }

    {
      std::lock_guard<std::mutex> lk(bus_mu);
      rep.bus = bus;
      rep.bus.reserve(bus.size() + 1 + bus_tail.size());
      if (bus_dropped > 0)
        rep.bus.push_back(BusMessage{"DROPPED", "neat",
                                     std::to_string(bus_dropped) + " bus messages dropped",
                                     bus_dropped_us});
      rep.bus.insert(rep.bus.end(), bus_tail.begin(), bus_tail.end());
    }

    rep.boundaries.reserve(boundaries.size());
    for (const auto& b : boundaries) {
      if (!b)
        continue;
      BoundaryFlowStats boundary = b->snapshot();
      boundary.boundary_name = redact_gst_credentials(std::move(boundary.boundary_name));
      rep.boundaries.push_back(std::move(boundary));
    }

    rep.repro_gst_launch = "gst-launch-1.0 -v '" + report_pipeline + "'";
    rep.has_build_adaptation = has_build_adaptation;
    if (has_build_adaptation) {
      rep.build_adaptation = build_adaptation;
      BuildAdaptationSummary& adaptation = rep.build_adaptation;
      adaptation.shape_policy = redact_gst_credentials(std::move(adaptation.shape_policy));
      adaptation.dynamic_capability =
          redact_gst_credentials(std::move(adaptation.dynamic_capability));
      adaptation.seed_width_origin =
          redact_gst_credentials(std::move(adaptation.seed_width_origin));
      adaptation.seed_height_origin =
          redact_gst_credentials(std::move(adaptation.seed_height_origin));
      adaptation.seed_depth_origin =
          redact_gst_credentials(std::move(adaptation.seed_depth_origin));
      adaptation.max_width_origin = redact_gst_credentials(std::move(adaptation.max_width_origin));
      adaptation.max_height_origin =
          redact_gst_credentials(std::move(adaptation.max_height_origin));
      adaptation.max_depth_origin = redact_gst_credentials(std::move(adaptation.max_depth_origin));
      adaptation.byte_guard_origin =
          redact_gst_credentials(std::move(adaptation.byte_guard_origin));
      for (BuildAdaptationAction& action : adaptation.actions) {
        action.target = redact_gst_credentials(std::move(action.target));
        action.detail = redact_gst_credentials(std::move(action.detail));
        action.reason = redact_gst_credentials(std::move(action.reason));
      }
    }
    // rep.repro_env filled by caller if desired
    return rep;
  }
};

inline std::shared_ptr<DiagCtx> diag_as_ctx(const std::shared_ptr<void>& p) {
  if (!p)
    return {};
  // aliasing to the *same* DiagCtx type everywhere
  return std::shared_ptr<DiagCtx>(p, reinterpret_cast<DiagCtx*>(p.get()));
}

} // namespace simaai::neat::pipeline_internal
