#include "pipeline/gst/TraceIdentity.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/runtime/ExecutionGraphRuntime.h"
#include "pipeline/runtime/RunCore.h"
#include "support/trace_probe.h"
#include "test_main.h"

#include <gst/gst.h>

#include <algorithm>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace trace_fixture;

void require_transaction(const ProbeState& state) {
  require(
      state.writes.size() == 8 && state.writes.front() == "trace-enabled" &&
          state.writes.back() == "trace-enabled",
      "each cold session must disable, write all identity fields, and enable last exactly once");
}

// A measurement may start or stop while another thread closes the same Run: the pipeline must
// outlive both configuration passes even when the stream releases it after the first one.
void stream_stop_during_configuration_keeps_pipeline_alive() {
  using namespace simaai::neat;
  auto* pipeline = gst_pipeline_new("trace-stop-test");
  auto* owned =
      reinterpret_cast<TraceProbe*>(g_object_new(trace_probe_get_type(), "name", "owned", nullptr));
  auto* fallback = reinterpret_cast<TraceProbe*>(
      g_object_new(trace_probe_get_type(), "name", "fallback", nullptr));
  gst_bin_add_many(GST_BIN(pipeline), GST_ELEMENT(owned), GST_ELEMENT(fallback), nullptr);
  gst_object_ref(fallback);

  SampleSpec spec;
  spec.kind = SampleMediaKind::Encoded;
  spec.caps_string = "application/octet-stream";
  spec.caps_key = capkey_from_spec(spec);
  InputStreamOptions stream_options;
  stream_options.teardown_policy = pipeline_internal::InputStreamTeardownPolicy::MustReachNull;
  auto core = std::make_shared<runtime::RunCore>();
  core->pipeline.stream = InputStream::create(pipeline, nullptr, nullptr, spec, InputOptions{},
                                              stream_options, {}, nullptr);
  owned->state->on_enable = std::packaged_task<void()>([&] { core->pipeline.stream.stop(); });

  GraphNodeMetrics node;
  node.element_names = {"owned"};
  pipeline_internal::apply_lttng_trace_identity(core, {node}, 17, 23, true);
  const bool fallback_configured = fallback->state->enabled;
  gst_object_unref(fallback);
  require(core->pipeline.stream.pipeline_handle() == nullptr,
          "the stream must have released its pipeline during configuration");
  require(fallback_configured, "configuration used a pipeline that stop() had already freed");
}
} // namespace

RUN_TEST("unit_lttng_trace_identity_test", ([] {
           using namespace simaai::neat;
           using pipeline_internal::configure_lttng_trace_pipeline;
           gst_init(nullptr, nullptr);
           auto* pipeline = gst_pipeline_new("trace-test");
           auto* owned = reinterpret_cast<TraceProbe*>(
               g_object_new(trace_probe_get_type(), "name", "owned", nullptr));
           auto* fallback = reinterpret_cast<TraceProbe*>(
               g_object_new(trace_probe_get_type(), "name", "fallback", nullptr));
           gst_bin_add_many(GST_BIN(pipeline), GST_ELEMENT(owned), GST_ELEMENT(fallback), nullptr);
           GraphNodeMetrics node;
           node.element_names = {"owned"};
           node.pipeline_segment_id = 2;
           node.runtime_node_id = 5;
           node.public_node_ids = {"p3"};
           const std::vector<const GraphNodeMetrics*> nodes{&node};
           std::vector<std::string> configured;
           configure_lttng_trace_pipeline(pipeline, nodes, 2, 17, 23, true, 1, &configured);
           require(configured.size() == 2, "collect exact attributed and fallback identities");
           require_transaction(*owned->state);
           require_transaction(*fallback->state);
           const auto first = owned->state->committed.back();
           require(first.run == 17 && first.graph == 23 && first.segment == 2 &&
                       first.runtime_node == 5 && first.public_node == 3 &&
                       first.instance.ends_with(".m1"),
                   "enable must commit the complete attributed identity, not zero/stale fields");
           require(fallback->state->committed.back().runtime_node == -1 &&
                       fallback->state->committed.back().instance.ends_with("fallback.m1"),
                   "fallback attribution remains explicitly unknown");
           require(std::find(configured.begin(), configured.end(), first.instance) !=
                       configured.end(),
                   "returned allowlist must match the actual enabled instance");

           // Deliberately leave old enabled state installed: fallback must be refreshed, not
           // skipped.
           owned->state->writes.clear();
           fallback->state->writes.clear();
           configured.clear();
           configure_lttng_trace_pipeline(pipeline, nodes, 2, 17, 23, true, 2, &configured);
           require_transaction(*owned->state);
           require_transaction(*fallback->state);
           require(owned->state->committed.size() == 2 && fallback->state->committed.size() == 2 &&
                       owned->state->committed.back().instance.ends_with(".m2") &&
                       fallback->state->committed.back().instance.ends_with(".m2"),
                   "a repeated measurement must replace both attributed and fallback epochs");
           require(first.instance != owned->state->committed.back().instance &&
                       first.run == owned->state->committed.back().run &&
                       first.graph == owned->state->committed.back().graph,
                   "measurement epoch must not change logical graph/run identity");
           configured.clear();
           configure_lttng_trace_pipeline(pipeline, nodes, 2, 17, 23, false, 2, &configured);
           require(!owned->state->enabled && !fallback->state->enabled && configured.empty(),
                   "stop disarms every trace-capable element without inventing enabled identities");
           require(owned->state->committed.size() == 2 && fallback->state->committed.size() == 2,
                   "disable must not commit another session or mutate an earlier snapshot");
           gst_object_unref(pipeline);

           runtime::ExecutionGraphRuntime execution;
           execution.message_trace_epoch.store(2);
           Sample sample;
           sample.stream_id.assign(256, 's');
           require(!runtime::trace_graph_message_push(&execution, 0, sample) &&
                       !runtime::make_trace_graph_endpoint_args(&execution, sample),
                   "a collector without an edge provider must not snapshot the long stream ID");

           stream_stop_during_configuration_keeps_pipeline_alive();
         }));
