#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include <gst/gst.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace simaai::neat {
struct GraphOptions;
struct BuildResult;
struct OutputSpec;
struct GraphLinkOptions;
class Node;
class Run;
struct Tensor;
struct Sample;
struct InputOptions;
namespace pipeline_internal {
struct InputMemoryResolution;
} // namespace pipeline_internal
namespace runtime {
struct FusedRealtimeIngress;
struct ExecutionGraphPlan;
} // namespace runtime
} // namespace simaai::neat

namespace simaai::neat::session_test {

BuildResult compile_fused_realtime_contracts_for_test(
    const std::vector<std::shared_ptr<Node>>& consumer_nodes,
    const std::vector<std::vector<std::shared_ptr<Node>>>& branch_nodes,
    const GraphOptions& options, const OutputSpec& ingress_spec);

std::string export_graph_topology_for_test(const runtime::ExecutionGraphPlan& plan);

enum class CompositionFailurePoint {
  None,
  PipelineVertexAppended,
  EndpointEdgesReplaced,
  BeforeConnectionEdgeAppend,
  PipelineBeforeManifest,
  PipelinePrepared,
};

// Deterministic exception injection for strong-guarantee composition tests. The hook is internal,
// process-global, and one-shot; production code has no public control surface for it.
void arm_composition_failure_for_test(CompositionFailurePoint point,
                                      std::size_t successful_hits_before_failure = 0U);
void clear_composition_failure_for_test() noexcept;
void maybe_throw_composition_failure_for_test(CompositionFailurePoint point);

std::vector<std::string> sync_cache_rebuild_events_for_test(bool fail_build);
Sample run_sync_prefill_for_test(Run& runner, const Tensor& input, int timeout_ms, int count,
                                 bool warmed = false);

pipeline_internal::InputMemoryResolution
resolve_input_memory_for_test(const InputOptions& options,
                              const std::vector<std::shared_ptr<Node>>& nodes);
int parse_sdp_fps_for_rtp_payload_for_test(const char* sdp_text, int payload_type,
                                           const char* encoding_name);
std::string render_fused_realtime_consumer_pipeline_for_test(
    const std::vector<std::shared_ptr<Node>>& consumer_nodes, const GraphOptions& options);
std::string render_fused_realtime_consumer_pipeline_for_test(
    const std::vector<std::shared_ptr<Node>>& consumer_nodes, const GraphOptions& options,
    const std::vector<GraphLinkOptions>& link_options);
std::string render_fused_realtime_consumer_pipeline_for_test(
    const std::vector<std::shared_ptr<Node>>& consumer_nodes, const GraphOptions& options,
    const std::vector<GraphLinkOptions>& link_options, bool enable_terminal_loans);
std::string
render_fused_realtime_pipeline_for_test(const runtime::FusedRealtimeIngress& ingress,
                                        const std::vector<std::shared_ptr<Node>>& consumer_nodes,
                                        const GraphOptions& options);
GstBuffer* make_fused_terminal_probe_buffer_writable_for_test(GstPadProbeInfo* info);
bool source_sima_meta_probe_required_for_test(const Node& node);
// Takes ownership of `buffer`; returns the buffer the probe leaves in its data slot.
GstBuffer* run_source_sima_meta_probe_for_test(GstBuffer* buffer, const std::string& buffer_name);

Sample make_fused_encoded_output_sample_for_test(GstBuffer* buffer, GstCaps* caps,
                                                 const std::string& stream_id,
                                                 bool copy_output = false);
std::string fused_encoded_output_tap_name_for_test(const GraphOptions& options,
                                                   std::size_t branch_index);
std::size_t attach_fused_encoded_output_probe_for_test(
    GstElement* pipeline, const runtime::FusedRealtimeIngress& ingress, const GraphOptions& options,
    const std::function<void(const Sample&)>& observe, bool copy_output = false);
std::optional<std::size_t>
find_fused_decoder_timing_match_for_test(const std::vector<std::uint64_t>& pending_pts,
                                         std::optional<std::uint64_t> output_pts);
std::size_t
attach_fused_decoder_timing_probes_for_test(GstElement* pipeline,
                                            const runtime::FusedRealtimeIngress& ingress);
std::optional<std::string>
fused_raw_input_credit_boundary_for_test(const std::vector<std::shared_ptr<Node>>& consumer_nodes,
                                         const GraphOptions& options);
std::size_t attach_fused_raw_input_credit_probe_for_test(
    GstElement* pipeline, const std::vector<std::shared_ptr<Node>>& consumer_nodes,
    const GraphOptions& options, std::uint64_t mux_namespace);

} // namespace simaai::neat::session_test
