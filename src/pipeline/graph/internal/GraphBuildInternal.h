#pragma once

#include "../GraphDetail.h"
#include "GraphBuildDecoderQueue.h"

#include "internal/InputStream.h"
#include "builder/InputContractConfigurable.h"
#include "nodes/common/Output.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/TerminalOutputContractQuery.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat {

namespace graph_build_internal {

// Output renders its queue contract into the pipeline string.  The parsed
// appsink is configured once more when InputStream takes ownership, so carry
// the same contract into InputStreamOptions instead of letting RunOptions
// silently replace it.  Keep this helper private/header-local: it is build
// plumbing, not a customer-facing API or ABI surface.
static inline const Output*
explicit_public_terminal_output(const InputStreamOptions& stream_opt,
                                const std::vector<std::shared_ptr<Node>>& nodes) noexcept {
  if (!stream_opt.public_output_contract || nodes.empty()) {
    return nullptr;
  }
  return dynamic_cast<const Output*>(nodes.back().get());
}

static inline bool
apply_explicit_public_output_options(InputStreamOptions& stream_opt,
                                     const std::vector<std::shared_ptr<Node>>& nodes) noexcept {
  const Output* output = explicit_public_terminal_output(stream_opt, nodes);
  if (!output) {
    return false;
  }

  const OutputOptions& options = output->options();
  stream_opt.appsink_max_buffers = options.max_buffers < 0 ? 0 : options.max_buffers;
  stream_opt.appsink_drop = options.drop;
  stream_opt.appsink_sync = options.sync;
  stream_opt.explicit_public_output_options = true;
  return true;
}

static inline OutputPlacement
terminal_output_placement(const std::vector<std::shared_ptr<Node>>& nodes,
                          std::span<const std::string> compatible_output_names = {}) noexcept {
  if (!compatible_output_names.empty())
    return OutputPlacement::DSP;
  const auto* output = nodes.empty() ? nullptr : dynamic_cast<const Output*>(nodes.back().get());
  return output ? output->options().placement : OutputPlacement::Auto;
}

} // namespace graph_build_internal

namespace pipeline_internal {
struct SegmentBuildPlan;
} // namespace pipeline_internal

namespace pipeline_internal::terminal_output_contract {
struct PublicOutputEndpointSelector;
} // namespace pipeline_internal::terminal_output_contract

std::string session_build_decorate_with_error_code(const std::string& code,
                                                   const std::string& message);

[[noreturn]] void session_build_throw_session_error_simple(const std::string& code,
                                                           const std::string& message,
                                                           const std::string& hint = {},
                                                           const std::string& pipeline = {});

void session_build_drain_bus_into_diag(GstElement* pipeline, const std::shared_ptr<DiagCtx>& diag);
void session_build_throw_if_bus_error_local(GstElement* pipeline,
                                            const std::shared_ptr<DiagCtx>& diag,
                                            const char* where);
void session_build_dump_flow_snapshot(const std::shared_ptr<DiagCtx>& diag, const char* label);
void session_build_dump_pipeline_string_force(const std::shared_ptr<DiagCtx>& diag,
                                              const char* label);

RunOptions session_build_apply_run_defaults(const RunOptions& opt, const GraphOptions& sess_opt);
RunOptions session_build_resolve_build_opt(RunMode mode, const RunOptions& opt);
bool session_build_should_insert_async_queue2(RunMode mode, const RunOptions& opt);
int session_build_async_queue2_depth(int requested_depth = 0);
std::string session_build_async_queue2_fragment(int requested_depth = 0,
                                                std::string_view element_name = {});
std::string session_build_apply_fast_path_options_to_fragment(std::string fragment,
                                                              const GraphOptions* sess_opt);
// Propagate an authored producer lane window to its immediate terminal
// consumer. Both endpoints declare `num-buffers`; memory visibility is not
// selected here and no consumer factory/plugin name is encoded.
std::string session_build_propagate_terminal_consumer_lane_window(std::string pipeline);
InputStreamOptions
session_build_make_stream_options(const RunOptions& opt, RunMode mode,
                                  OutputPlacement placement = OutputPlacement::Auto,
                                  const std::string& output_name = {});
// Whether a seeded build pushes its seed once and pulls the output before it returns
// (RunOptions::startup_preflight, or SIMA_INPUTSTREAM_PREFLIGHT_RUN), and within how long that
// output must come (the Run's resolved input timeout).
bool session_build_startup_preflight(const RunOptions& opt, RunMode mode, int* timeout_ms);
// The plan GStreamer's build records for the pipeline segment `build` builds (SegmentBuildPlan,
// what Model::execution_plan reads), made by that build's cold steps alone: the nodes' launch
// fragments, the compiled contracts and the prepared stage manifest. The build stops there, before
// a pipeline is parsed, started or a device opened; an error before that point is rethrown. For a
// Run on another backend: while it runs, session_build_recording_segment_plan() is true on this
// thread, and the backend dispatch leaves `build` to GStreamer's path.
std::shared_ptr<const pipeline_internal::SegmentBuildPlan>
session_build_segment_plan(const std::function<void()>& build);
bool session_build_recording_segment_plan() noexcept;
// While one lives on this thread, a build's cold steps (the nodes' launch fragments, the contracts,
// the stage manifest) make no GStreamer call: session_build_init_gstreamer does not initialise
// GStreamer, element_exists answers yes without asking GStreamer's registry, and the stages'
// publications (their caps) are not made. For what a process on the Dataflow backend asks of
// GStreamer's build path, which it never starts: the plan session_build_segment_plan records takes
// one. Nests.
class SessionBuildWithoutGstreamer {
public:
  SessionBuildWithoutGstreamer() noexcept;
  ~SessionBuildWithoutGstreamer();
  SessionBuildWithoutGstreamer(const SessionBuildWithoutGstreamer&) = delete;
  SessionBuildWithoutGstreamer& operator=(const SessionBuildWithoutGstreamer&) = delete;

private:
  bool outer_;
};
bool session_build_without_gstreamer() noexcept;
// GStreamer's initialisation for a build on GStreamer's path (gst_init_once); without GStreamer
// (SessionBuildWithoutGstreamer), of what the initialisation does, Core's stdio filter alone.
void session_build_init_gstreamer();
void session_build_finalize_public_zero_copy_holder_loan_credits(InputStreamOptions& stream_opt);
void session_build_tune_internal_zero_copy_holder_window(InputStreamOptions& stream_opt,
                                                         std::size_t edge_queue,
                                                         bool graph_internal_output);
void session_build_reserve_kernel_runner_outputs(BuildResult& build,
                                                 const InputStreamOptions& stream_opt);
void session_build_maybe_enable_rtsp_appsink_drop(InputStreamOptions& stream_opt,
                                                  const std::vector<std::shared_ptr<Node>>& nodes);
// The decoder -> dropping-Queue plan (GraphBuildDecoderQueue.h) for a camera graph (an RTSP
// source); empty for every other graph.
std::vector<DecoderQueueLowering>
session_build_camera_decoder_queue_plan(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const InputStreamOptions& stream_opt, int run_queue_depth,
                                        const GraphOptions* sess_opt);
void session_build_maybe_enable_rtsp_appsink_drop(
    InputStreamOptions& stream_opt, const std::vector<std::shared_ptr<Node>>& consumer_nodes,
    const std::vector<std::vector<std::shared_ptr<Node>>>& branch_nodes);
pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector
session_build_public_output_endpoint_selector(const std::vector<std::shared_ptr<Node>>& nodes);
void session_build_configure_output_storage(BuildResult& build,
                                            const std::vector<std::shared_ptr<Node>>& nodes,
                                            const InputStreamOptions& stream_opt,
                                            std::span<const std::string> compatible_output_names);
std::optional<OutputTensorOverride> build_public_terminal_output_override_with_fallback(
    const pipeline_internal::sima::SimaPluginStaticManifest& manifest,
    const pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector& endpoint,
    std::string* error);
void session_build_maybe_dump_pipeline_string(const std::string& pipeline, const char* label);
std::string session_build_clamp_sync_pipeline(std::string pipeline, int num_buffers_override);
std::string session_build_clamp_detess_num_buffers(std::string pipeline, int num_buffers_override);
// Serial single-appsink retention is storage at the typed Allocate owner, not
// execution depth at a downstream ReuseInput stage. Untyped routes keep legacy clamps.
std::size_t session_build_kernel_runner_capacity(int requested_depth);
void session_build_initialize_kernel_runner_budget(BuildResult* build, const GraphOptions* options);
std::string session_build_clamp_sync_build_result(BuildResult& build, int num_buffers_override);
void session_build_clamp_sync_kernel_runner_capacity(BuildResult& build);
std::uint64_t session_build_estimate_frame_bytes_limit(const InputOptions& opt,
                                                       const SampleSpec& spec);
std::vector<std::shared_ptr<Node>>
session_build_materialize_model_bound_nodes(const std::vector<std::shared_ptr<Node>>& nodes,
                                            bool sync_mode,
                                            const InputOptions* seeded_input = nullptr);

bool session_build_has_output_appsink(const std::vector<std::shared_ptr<Node>>& nodes);

void session_build_prepare_stage_contracts(BuildResult& build, const char* where);
GstElement* session_build_parse_pipeline_or_throw(const BuildResult& build, const char* where);
void session_build_validate_explicit_launch_names_or_throw(
    std::string_view pipeline, const char* where, std::span<const LaunchNameOrigin> origins = {});
bool next_diagnostic_element(GstIterator* it, GValue* item);
void session_build_dump_pipeline_element_properties(GstElement* pipeline);
void session_build_attach_debug_detess_input_probes(GstElement* pipeline);
void session_build_attach_debug_appsink_probes(GstElement* pipeline);
void session_build_attach_debug_all_buffer_probes(GstElement* pipeline);
void session_build_attach_debug_element_buffer_probes(GstElement* pipeline);
void session_build_attach_boxdecode_debug_probes(GstElement* pipeline);
void session_build_attach_rtsp_diagnostics(GstElement* pipeline,
                                           const std::vector<std::shared_ptr<Node>>& nodes,
                                           const NameTransform& name_transform,
                                           const std::vector<int>* node_indices = nullptr);
void session_build_attach_h264_caps_fixups(GstElement* pipeline,
                                           const std::vector<std::shared_ptr<Node>>& nodes,
                                           const NameTransform& name_transform,
                                           const std::vector<int>* node_indices = nullptr);
void session_build_attach_encoded_caps_fixups(GstElement* pipeline,
                                              const std::vector<std::shared_ptr<Node>>& nodes,
                                              const NameTransform& name_transform,
                                              const std::vector<int>* node_indices = nullptr);

void session_build_enforce_mla_num_buffers(const std::string& pipeline, const char* context,
                                           bool allow_one = false);

void session_build_configure_appsink_allocation_preference(
    GstElement* appsink, const std::vector<std::shared_ptr<Node>>& nodes);
void session_build_configure_appsink_for_input_stream(GstElement* appsink,
                                                      const InputStreamOptions& opt);

InputOptions session_build_resolve_appsrc_options(const InputOptions& opt,
                                                  const NameTransform& name_transform);
SampleSpec session_build_make_placeholder_spec();

struct BuildInputContext {
  RunMode mode = RunMode::Async;
  RunOptions merged_opt{};
  const Input* src_node = nullptr;
  InputStreamOptions stream_opt{};
  bool insert_queue2 = false;
  int sync_num_buffers_override = -1;
  NameTransform name_transform{};
};

BuildInputContext session_build_prepare_build_input_context(
    const std::vector<std::shared_ptr<Node>>& nodes, const GraphOptions& sess_opt, RunMode mode,
    const RunOptions& opt, bool public_output_contract = true);

struct SourceStreamBuildContext {
  InputStream stream;
  RunOptions merged_opt{};
  InputStreamOptions stream_opt{};
};

SourceStreamBuildContext session_build_source_stream_internal(
    const std::vector<std::shared_ptr<Node>>& nodes, const std::shared_ptr<void>& guard,
    std::string& last_pipeline, const GraphOptions& sess_opt, const RunOptions& opt, RunMode mode,
    bool require_sink, bool public_output_contract, std::size_t internal_edge_queue,
    const char* where, const pipeline_internal::SourceMonitor& monitor = {},
    std::span<const std::string> compatible_output_names = {});

SourceStreamBuildContext session_build_fused_realtime_source_stream_internal(
    const runtime::FusedRealtimeIngress& ingress,
    const std::vector<std::shared_ptr<Node>>& consumer_nodes, const std::shared_ptr<void>& guard,
    std::string& last_pipeline, const GraphOptions& sess_opt, const RunOptions& opt, RunMode mode,
    bool require_sink, bool public_output_contract, std::size_t internal_edge_queue,
    const char* where, const runtime::FusedEncodedOutputDispatch& encoded_output_dispatch = {},
    const runtime::FusedEncodedOutputCloseDispatch& encoded_output_close = {},
    const pipeline_internal::SourceMonitor& monitor = {},
    std::span<const std::string> compatible_output_names = {});

void session_build_compile_contracts(BuildResult* build_result,
                                     const std::vector<std::shared_ptr<Node>>& source_nodes,
                                     const ContractCompileInput& compile_input, const char* where,
                                     std::vector<std::shared_ptr<Node>>* apply_nodes = nullptr);

void session_build_apply_derived_input_contracts(std::vector<std::shared_ptr<Node>>* nodes);
// Tells every Node behind the Input what it will read, as the build of `sample` does.
void session_build_apply_input_contract(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const Sample& sample);

// The errors with which the seeded build refuses `seed` before it compiles anything: a tensor that
// is not what the Input declares, an image of another format than a BoxDecode's Model is set to
// (session_build_validate_model_image, what session_build_materialize_model_bound_nodes finds),
// anything but the MLA's own bytes in front of a bare MLA stage, and a declared size above its own
// maximum.
void session_build_validate_model_image(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const InputOptions& seeded_input);
void session_build_validate_seed(const std::vector<std::shared_ptr<Node>>& nodes,
                                 const InputOptions& input, const Sample& seed);

InputStream
session_build_run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const std::shared_ptr<void>& guard, const void* owner,
                                        std::string& last_pipeline, const cv::Mat& sample,
                                        const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                        const NameTransform& name_transform, bool insert_queue2,
                                        int sync_num_buffers_override, bool sync_mode);

InputStream session_build_run_input_stream_internal(
    const std::vector<std::shared_ptr<Node>>& nodes, const std::shared_ptr<void>& guard,
    const void* owner, std::string& last_pipeline, const simaai::neat::Tensor& sample,
    const GraphOptions& sess_opt, const InputStreamOptions& opt,
    const NameTransform& name_transform, bool insert_queue2, int sync_num_buffers_override,
    bool sync_mode);

InputStream
session_build_run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const std::shared_ptr<void>& guard, const void* owner,
                                        std::string& last_pipeline, const Sample& sample,
                                        const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                        const NameTransform& name_transform, bool insert_queue2,
                                        int sync_num_buffers_override, bool sync_mode);

} // namespace simaai::neat
