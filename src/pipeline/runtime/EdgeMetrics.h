#pragma once

#include "pipeline/Run.h"
#include "pipeline/internal/RunDiagnostics.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat::runtime {
class RunCore;
}

namespace simaai::neat::graph::runtime {
struct QueueTimingEpoch;
struct QueueResidenceWindow;
} // namespace simaai::neat::graph::runtime

namespace simaai::neat::pipeline_internal {

struct EdgeLatencyAvailability {
  bool average = false;
  bool extrema = false;
  bool percentiles = false;
  const char* max_semantics = "unavailable";
};

EdgeLatencyAvailability edge_latency_availability(const MeasureEdgeLatency& edge);

std::vector<MeasureEdgeLatency> build_edge_latency_from_diag_delta(const RunDiagSnapshot& before,
                                                                   const RunDiagSnapshot& after);

void prepare_graph_queue_timing(
    const runtime::RunCore& core,
    const std::shared_ptr<const graph::runtime::QueueTimingEpoch>& epoch, bool collect_residence);
void discard_graph_queue_timing(const runtime::RunCore& core,
                                const graph::runtime::QueueTimingEpoch& epoch);
std::vector<MeasureEdgeLatency>
finish_graph_queue_timing(const runtime::RunCore& core,
                          const graph::runtime::QueueTimingEpoch& epoch,
                          std::vector<std::string>& warnings);
void summarize_queue_residence(graph::runtime::QueueResidenceWindow& window,
                               MeasureEdgeLatency& row, std::vector<std::string>& warnings);

void attribute_edge_latency_to_nodes(const std::vector<GraphNodeMetrics>& nodes,
                                     std::vector<MeasureEdgeLatency>* edge_metrics,
                                     std::vector<MeasureEdgeLatency>* unattributed = nullptr);

} // namespace simaai::neat::pipeline_internal
