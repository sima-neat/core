#include "pipeline/internal/RtspReconnect.h"
/**
 * @file SessionBuildPipeline.cpp
 * @brief Shared pipeline state-change helpers for Graph build paths.
 */

#include "GraphDetail.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "internal/GraphBuildInternal.h"

#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/io/HttpSource.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/rtp/H264CapsFixup.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/rtp/RTPJpegDepacketize.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "gst/internal/GstLaunchBindings.h"
#include "pipeline/internal/BuildTiming.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/GstErrorNormalizer.h"
#include "pipeline/internal/SegmentBuildPlan.h"
#include "pipeline/internal/UxLogging.h"
#include "pipeline/internal/contract/KernelPreparationError.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/internal/sima/SchedulerStageIntegration.h"
#include "pipeline/internal/sima/SimaPluginStaticManifest.h"

#include <gst/SimaPluginStaticManifestAbi.h>
#include "gst/internal/GstParseLaunch.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gst/rtp/gstrtppayloads.h>
#include <gst/sdp/sdp.h>

namespace simaai::neat {

namespace {

using pipeline_internal::sima::SimaPluginStaticManifest;
using pipeline_internal::sima::StageStaticSpec;

void apply_name_transform_to_stage_spec(StageStaticSpec* stage,
                                        const NameTransform& name_transform) {
  if (!stage || !name_transform_enabled(name_transform)) {
    return;
  }
  stage->element_name = apply_name_transform(name_transform, stage->element_name);
  stage->logical_stage_id = apply_name_transform(name_transform, stage->logical_stage_id);
  for (auto& binding : stage->input_bindings) {
    binding.src_stage_id = apply_name_transform(name_transform, binding.src_stage_id);
  }
}

SimaPluginStaticManifest transform_manifest_stage_names(const SimaPluginStaticManifest& manifest,
                                                        const NameTransform& name_transform) {
  if (!name_transform_enabled(name_transform)) {
    return manifest;
  }
  SimaPluginStaticManifest transformed = manifest;
  for (auto& stage : transformed.stages) {
    apply_name_transform_to_stage_spec(&stage, name_transform);
  }
  return transformed;
}

bool pipeline_element_is_boxdecode_plugin(
    const pipeline_internal::sima::PipelineElementSpec& spec) {
  return spec.plugin == "neatobjectdecode";
}

const StageStaticSpec* find_boxdecode_manifest_stage(const SimaPluginStaticManifest& manifest,
                                                     const std::string& logical_stage_id,
                                                     const std::string& element_name) {
  if (!logical_stage_id.empty()) {
    for (const auto& stage : manifest.stages) {
      if (stage.payload_kind == pipeline_internal::sima::StagePayloadKind::BoxDecode &&
          stage.logical_stage_id == logical_stage_id) {
        return &stage;
      }
    }
  }

  if (!element_name.empty()) {
    for (const auto& stage : manifest.stages) {
      if (stage.payload_kind == pipeline_internal::sima::StagePayloadKind::BoxDecode &&
          stage.element_name == element_name) {
        return &stage;
      }
    }
  }

  return nullptr;
}

void collect_renderable_boxdecode_stages(const CompiledNodeContract& stage,
                                         std::vector<const CompiledNodeContract*>* out) {
  if (!out) {
    return;
  }

  if (stage.renderable && stage.boxdecode.has_value()) {
    out->push_back(&stage);
  }
  for (const auto& child : stage.child_stages) {
    collect_renderable_boxdecode_stages(child, out);
  }
}

void validate_boxdecode_manifest_completeness(
    const BuildResult& build, const SimaPluginStaticManifest& manifest,
    pipeline_internal::sima::ManifestBuildDiagnostics* diagnostics) {
  if (!diagnostics) {
    return;
  }

  if (build.compiled_contracts) {
    std::vector<const CompiledNodeContract*> compiled_boxdecode_stages;
    for (const auto& stage : build.compiled_contracts->stages) {
      collect_renderable_boxdecode_stages(stage, &compiled_boxdecode_stages);
    }

    for (const auto* stage : compiled_boxdecode_stages) {
      if (!stage) {
        continue;
      }
      const std::string expected_logical_stage_id =
          apply_name_transform(build.name_transform, stage->logical_stage_id);
      const std::string expected_element_name =
          apply_name_transform(build.name_transform, stage->element_name);
      if (!find_boxdecode_manifest_stage(manifest, expected_logical_stage_id,
                                         expected_element_name)) {
        diagnostics->errors.push_back(
            "static manifest resolution failed: missing rendered boxdecode stage for compiled "
            "contract element='" +
            expected_element_name + "' logical_stage_id='" + expected_logical_stage_id + "'");
      }
    }
  }

  for (const auto& element :
       pipeline_internal::sima::parse_pipeline_elements(build.pipeline_string)) {
    if (!pipeline_element_is_boxdecode_plugin(element)) {
      continue;
    }
    if (!find_boxdecode_manifest_stage(manifest, element.stage_id, element.element_name)) {
      diagnostics->errors.push_back(
          "static manifest resolution failed: missing boxdecode manifest entry for pipeline "
          "element plugin='" +
          element.plugin + "' name='" + element.element_name + "' stage_id='" + element.stage_id +
          "'");
    }
  }
}

struct StateChangeTask {
  GstElement* pipeline = nullptr;
  GstState target = GST_STATE_NULL;
  GstStateChangeReturn result = GST_STATE_CHANGE_FAILURE;
  bool done = false;
  std::mutex mu;
  std::condition_variable cv;
};

GstStateChangeReturn set_state_with_timeout(GstElement* pipeline, GstState target, int timeout_ms,
                                            bool* timed_out) {
  if (timed_out)
    *timed_out = false;
  if (timeout_ms <= 0) {
    return gst_element_set_state(pipeline, target);
  }

  auto task = std::make_shared<StateChangeTask>();
  task->pipeline = pipeline;
  task->target = target;

  gst_object_ref(pipeline);
  std::thread([task]() {
    task->result = gst_element_set_state(task->pipeline, task->target);
    {
      std::lock_guard<std::mutex> lk(task->mu);
      task->done = true;
    }
    task->cv.notify_one();
    gst_object_unref(task->pipeline);
  }).detach();

  std::unique_lock<std::mutex> lk(task->mu);
  if (!task->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return task->done; })) {
    if (timed_out)
      *timed_out = true;
    return GST_STATE_CHANGE_FAILURE;
  }
  return task->result;
}

int resolve_state_change_timeout_ms(const char* where) {
  const bool is_build_input = (where && std::strstr(where, "Graph::build(input)") != nullptr);
  // Keep this aligned with the dispatcher MLASHM request/control default
  // (60s).  Pipeline state changes can synchronously cover MLASHM transport
  // connect, model load, EV74 handshake, and preroll; using the same outer
  // window prevents the graph build timeout from firing before the underlying
  // MLASHM operation has reached its own bounded outcome.
  const int default_timeout_ms = 60000;

  int timeout_ms = env_int("SIMA_STATE_CHANGE_TIMEOUT_MS", default_timeout_ms);
  if (is_build_input) {
    timeout_ms = env_int("SIMA_STATE_CHANGE_INPUT_TIMEOUT_MS", timeout_ms);
  }
  return timeout_ms;
}

int resolve_state_snapshot_timeout_ms(const char* where) {
  const bool is_build_input = (where && std::strstr(where, "Graph::build(input)") != nullptr);
  const int default_timeout_ms = is_build_input ? 0 : 2000;
  int timeout_ms = env_int("SIMA_STATE_DIAG_WAIT_MS", default_timeout_ms);
  if (is_build_input) {
    timeout_ms = env_int("SIMA_STATE_DIAG_INPUT_WAIT_MS", timeout_ms);
  }
  return std::max(0, timeout_ms);
}

std::string gobject_property_debug_string(GObject* object, const char* property) {
  if (!object || !property) {
    return "<invalid>";
  }
  GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(object), property);
  if (!spec) {
    return "<missing>";
  }
  GValue value = G_VALUE_INIT;
  g_value_init(&value, G_PARAM_SPEC_VALUE_TYPE(spec));
  g_object_get_property(object, property, &value);
  gchar* raw = g_strdup_value_contents(&value);
  std::string out = raw ? raw : "<null>";
  if (raw) {
    g_free(raw);
  }
  g_value_unset(&value);
  return out;
}

bool gst_element_is_neatdecoder(GstElement* element) {
  if (!element) {
    return false;
  }
  GstElementFactory* factory = gst_element_get_factory(element);
  if (!factory) {
    return false;
  }
  const gchar* factory_name = gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory));
  return factory_name && std::strcmp(factory_name, "neatdecoder") == 0;
}

void debug_dump_neatdecoder_elements(GstElement* pipeline, GstState target, const char* where) {
  if (!env_bool("SIMA_DECODER_ELEMENT_DEBUG", false)) {
    return;
  }
  if (!pipeline || !GST_IS_BIN(pipeline)) {
    std::fprintf(stderr, "[DECELM] where=%s target=%s pipeline=<not-a-bin>\n",
                 where ? where : "<unknown>", gst_element_state_get_name(target));
    return;
  }

  static const char* kProps[] = {
      "decoder-admission-required",
      "admission-group-id",
      "admission-stream-index",
      "admission-lease-token-hi",
      "admission-lease-token-lo",
      "decoder-tuning",
      "memory-opt",
      "num-buffers",
      "dec-ip-cnt",
      "dec-width",
      "dec-height",
      "dec-fps",
      "next-element",
  };

  std::size_t count = 0;
  GstIterator* it = gst_bin_iterate_recurse(GST_BIN(pipeline));
  if (!it) {
    std::fprintf(stderr, "[DECELM] where=%s target=%s iterator=<null>\n",
                 where ? where : "<unknown>", gst_element_state_get_name(target));
    return;
  }

  while (true) {
    GValue item = G_VALUE_INIT;
    const GstIteratorResult r = gst_iterator_next(it, &item);
    if (r == GST_ITERATOR_OK) {
      GstElement* element = GST_ELEMENT(g_value_get_object(&item));
      if (gst_element_is_neatdecoder(element)) {
        ++count;
        const gchar* elem_name = GST_OBJECT_NAME(element);
        std::ostringstream line;
        line << "[DECELM] where=" << (where ? where : "<unknown>")
             << " target=" << gst_element_state_get_name(target)
             << " name=" << (elem_name ? elem_name : "<unnamed>");
        for (const char* prop : kProps) {
          line << ' ' << prop << '=' << gobject_property_debug_string(G_OBJECT(element), prop);
        }
        line << '\n';
        std::fprintf(stderr, "%s", line.str().c_str());
      }
      g_value_unset(&item);
      continue;
    }
    if (r == GST_ITERATOR_RESYNC) {
      gst_iterator_resync(it);
      continue;
    }
    if (r == GST_ITERATOR_ERROR) {
      std::fprintf(stderr, "[DECELM] where=%s target=%s iterator=error count=%zu\n",
                   where ? where : "<unknown>", gst_element_state_get_name(target), count);
    }
    break;
  }
  gst_iterator_free(it);

  if (count == 0) {
    std::fprintf(stderr, "[DECELM] where=%s target=%s decoders=0\n", where ? where : "<unknown>",
                 gst_element_state_get_name(target));
  }
}

// One-shot probe on each neatdecoder's output: its first frame clears that decoder's pool stall
// (#1562).
void watch_decoder_output(GstElement* pipeline) {
  GstIterator* it = gst_bin_iterate_recurse(GST_BIN(pipeline));
  if (!it)
    return;
  static const GQuark watched = g_quark_from_static_string("simaai-neat-decoder-output-watched");
  GValue item = G_VALUE_INIT;
  while (gst_iterator_next(it, &item) == GST_ITERATOR_OK) {
    GstElement* element = GST_ELEMENT(g_value_get_object(&item));
    GstPad* src =
        gst_element_is_neatdecoder(element) ? gst_element_get_static_pad(element, "src") : nullptr;
    if (src && g_object_get_qdata(G_OBJECT(src), watched)) {
      gst_object_unref(src);
      src = nullptr;
    }
    if (src) {
      g_object_set_qdata(G_OBJECT(src), watched, GINT_TO_POINTER(1));
      gst_pad_add_probe(
          src, GST_PAD_PROBE_TYPE_BUFFER,
          +[](GstPad*, GstPadProbeInfo*, gpointer decoder) {
            pipeline_internal::note_decoder_output(GST_ELEMENT(decoder));
            return GST_PAD_PROBE_REMOVE;
          },
          element, nullptr);
      gst_object_unref(src);
    }
    g_value_reset(&item);
  }
  g_value_unset(&item);
  gst_iterator_free(it);
}

} // namespace

void set_state_or_throw(GstElement* pipeline, GstState target, const char* where,
                        const std::shared_ptr<DiagCtx>& diag, int snapshot_wait_override_ms) {
  const auto timing_start = pipeline_internal::build_timing_now();
  if (!pipeline) {
    session_build_throw_session_error_simple(error_codes::kPipelineShape,
                                             std::string(where) + ": pipeline is null");
  }
  if (target == GST_STATE_PLAYING)
    pipeline_internal::start_rtsp_reconnect(pipeline);
  debug_dump_neatdecoder_elements(pipeline, target, where);
  // PAUSED already lets a file source preroll a decoded frame, so watch from the first such state.
  if (target >= GST_STATE_PAUSED && GST_IS_BIN(pipeline))
    watch_decoder_output(pipeline);

  while (true) {
    const int timeout_ms = resolve_state_change_timeout_ms(where);
    bool timed_out = false;
    const auto set_state_start = pipeline_internal::build_timing_now();
    GstStateChangeReturn r = set_state_with_timeout(pipeline, target, timeout_ms, &timed_out);
    const auto set_state_us = pipeline_internal::build_timing_us(set_state_start);
    if (timed_out) {
      maybe_dump_dot(pipeline, std::string(where) + "_set_state_timeout");
      if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
        std::fprintf(stderr, "[TRACE] %s: set_state TIMEOUT after %d ms\n", where, timeout_ms);
      }
      session_build_dump_pipeline_string_force(
          diag, std::string(where).append("_set_state_timeout").c_str());
      session_build_dump_flow_snapshot(diag,
                                       std::string(where).append("_set_state_timeout").c_str());
      GraphReport rep = diag ? diag->snapshot_basic() : GraphReport{};
      rep.error_code = error_codes::kCaps;
      rep.repro_note = std::string(where) + ": set_state timed out after " +
                       std::to_string(timeout_ms) + " ms.\n" + boundary_summary_local(diag);
      const std::string message =
          session_build_decorate_with_error_code(rep.error_code, rep.repro_note);
      throw NeatError(message, std::move(rep));
    }
    if (r == GST_STATE_CHANGE_FAILURE) {
      try {
        session_build_throw_if_bus_error_local(pipeline, diag, where);
      } catch (const NeatError& e) {
        if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
          std::fprintf(stderr, "[TRACE] %s: NeatError: %s\n", where, e.what());
        }
        session_build_dump_pipeline_string_force(
            diag, std::string(where).append("_set_state_failure").c_str());
        session_build_dump_flow_snapshot(diag,
                                         std::string(where).append("_set_state_failure").c_str());
        throw;
      } catch (const std::exception& e) {
        if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
          std::fprintf(stderr, "[TRACE] %s: exception: %s\n", where, e.what());
        }
      }
      maybe_dump_dot(pipeline, std::string(where) + "_set_state_failure");
      if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
        std::fprintf(stderr, "[TRACE] %s: set_state FAILURE\n", where);
      }
      session_build_dump_pipeline_string_force(
          diag, std::string(where).append("_set_state_failure").c_str());
      session_build_dump_flow_snapshot(diag,
                                       std::string(where).append("_set_state_failure").c_str());
      GraphReport rep = diag ? diag->snapshot_basic() : GraphReport{};
      rep.error_code = error_codes::kCaps;
      rep.repro_note =
          std::string(where) + ": failed to set state.\n" + boundary_summary_local(diag);
      const std::string message =
          session_build_decorate_with_error_code(rep.error_code, rep.repro_note);
      throw NeatError(message, std::move(rep));
    }

    GstState cur = GST_STATE_VOID_PENDING;
    GstState pend = GST_STATE_VOID_PENDING;
    const int snapshot_timeout_ms = snapshot_wait_override_ms >= 0
                                        ? snapshot_wait_override_ms
                                        : resolve_state_snapshot_timeout_ms(where);
    const GstClockTime snapshot_timeout =
        snapshot_timeout_ms <= 0 ? static_cast<GstClockTime>(0)
                                 : static_cast<GstClockTime>(snapshot_timeout_ms) * GST_MSECOND;
    const auto get_state_start = pipeline_internal::build_timing_now();
    gst_element_get_state(pipeline, &cur, &pend, snapshot_timeout);
    const auto get_state_us = pipeline_internal::build_timing_us(get_state_start);

    std::int64_t bus_error_us = 0;
    try {
      const auto bus_error_start = pipeline_internal::build_timing_now();
      session_build_throw_if_bus_error_local(pipeline, diag, where);
      bus_error_us = pipeline_internal::build_timing_us(bus_error_start);
    } catch (const NeatError& e) {
      if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
        std::fprintf(stderr, "[TRACE] %s: NeatError: %s\n", where, e.what());
      }
      session_build_dump_pipeline_string_force(
          diag, std::string(where).append("_set_state_error").c_str());
      session_build_dump_flow_snapshot(diag, std::string(where).append("_set_state_error").c_str());
      throw;
    } catch (const std::exception& e) {
      if (env_bool("SIMA_DISPATCHER_TRACE", false)) {
        std::fprintf(stderr, "[TRACE] %s: exception: %s\n", where, e.what());
      }
      session_build_dump_pipeline_string_force(
          diag, std::string(where).append("_set_state_exception").c_str());
      session_build_dump_flow_snapshot(diag,
                                       std::string(where).append("_set_state_exception").c_str());
      throw;
    }
    const auto bus_drain_start = pipeline_internal::build_timing_now();
    session_build_drain_bus_into_diag(pipeline, diag);
    const auto bus_drain_us = pipeline_internal::build_timing_us(bus_drain_start);

    if (env_bool("SIMA_INPUTSTREAM_DEBUG", false)) {
      std::fprintf(stderr, "[DBG] %s state cur=%s pending=%s\n", where,
                   gst_element_state_get_name(cur), gst_element_state_get_name(pend));
    }
    pipeline_internal::emit_build_timing(
        "set_state_or_throw",
        {{"set_state_call", set_state_us},
         {"get_state_snapshot", get_state_us},
         {"bus_error_check", bus_error_us},
         {"bus_drain", bus_drain_us},
         {"total", pipeline_internal::build_timing_us(timing_start)}},
        std::string("where=") + (where ? where : "Graph::build") + " target=" +
            gst_element_state_get_name(target) + " current=" + gst_element_state_get_name(cur) +
            " pending=" + gst_element_state_get_name(pend) +
            " snapshot_wait_ms=" + std::to_string(snapshot_timeout_ms));
    return;
  }
}

namespace {
static const char*
payload_kind_name(simaai::neat::pipeline_internal::sima::StagePayloadKind payload_kind) {
  using simaai::neat::pipeline_internal::sima::StagePayloadKind;
  switch (payload_kind) {
  case StagePayloadKind::None:
    return "none";
  case StagePayloadKind::ProcessCvu:
    return "processcvu";
  case StagePayloadKind::ProcessMla:
    return "processmla";
  case StagePayloadKind::BoxDecode:
    return "boxdecode";
  case StagePayloadKind::DetessDequant:
    return "detessdequant";
  case StagePayloadKind::Quant:
    return "quant";
  case StagePayloadKind::Tess:
    return "tess";
  case StagePayloadKind::Dequant:
    return "dequant";
  case StagePayloadKind::QuantTess:
    return "quanttess";
  }
  return "unknown";
}

static std::string tensor_shape_string(const std::vector<int64_t>& shape) {
  std::ostringstream os;
  os << "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) {
      os << "x";
    }
    os << shape[i];
  }
  os << "]";
  return os.str();
}

static void dump_mla_contract_debug(
    const simaai::neat::pipeline_internal::sima::SimaPluginStaticManifest& manifest,
    const char* where) {
  if (!env_bool("SIMA_MLA_CONTRACT_DEBUG", false)) {
    return;
  }
  const char* where_name = (where && *where) ? where : "Graph::build";
  std::fprintf(stderr, "[MLA-CONTRACT][Graph] where=%s model_id=%s stage_count=%zu\n", where_name,
               manifest.model_id.empty() ? "<empty>" : manifest.model_id.c_str(),
               manifest.stages.size());
  for (const auto& stage : manifest.stages) {
    const bool relevant =
        stage.payload_kind == simaai::neat::pipeline_internal::sima::StagePayloadKind::ProcessMla ||
        stage.payload_kind == simaai::neat::pipeline_internal::sima::StagePayloadKind::ProcessCvu;
    if (!relevant) {
      continue;
    }
    std::fprintf(
        stderr,
        "[MLA-CONTRACT][Graph] stage=%s id=%s plugin=%s kernel=%s payload=%s managed=%d "
        "model_path=%s batch_size=%d batch_sz_model=%d logical_inputs=%zu physical_inputs=%zu "
        "logical_outputs=%zu physical_outputs=%zu input_bindings=%zu output_order=%zu\n",
        stage.element_name.empty() ? "<empty>" : stage.element_name.c_str(),
        stage.logical_stage_id.empty() ? "<empty>" : stage.logical_stage_id.c_str(),
        stage.plugin_kind.empty() ? "<empty>" : stage.plugin_kind.c_str(),
        stage.kernel_kind.empty() ? "<empty>" : stage.kernel_kind.c_str(),
        payload_kind_name(stage.payload_kind), stage.model_managed_stage ? 1 : 0,
        stage.processmla.model_path.empty() ? "<empty>" : stage.processmla.model_path.c_str(),
        stage.processmla.batch_size, stage.processmla.batch_sz_model, stage.logical_inputs.size(),
        stage.physical_inputs.size(), stage.logical_outputs.size(), stage.physical_outputs.size(),
        stage.input_bindings.size(), stage.output_order.size());

    if (stage.payload_kind == simaai::neat::pipeline_internal::sima::StagePayloadKind::ProcessCvu) {
      std::fprintf(
          stderr,
          "[MLA-CONTRACT][Graph]   processcvu graph_family=%s graph_name=%s input_dtype=%s "
          "output_dtype=%s out_dtype=%s default_input=%s default_outputs=%zu\n",
          stage.processcvu.graph_family.empty() ? "<empty>" : stage.processcvu.graph_family.c_str(),
          stage.processcvu.graph_name.empty() ? "<empty>" : stage.processcvu.graph_name.c_str(),
          stage.processcvu.input_dtype.empty() ? "<empty>" : stage.processcvu.input_dtype.c_str(),
          stage.processcvu.output_dtype.empty() ? "<empty>" : stage.processcvu.output_dtype.c_str(),
          stage.processcvu.out_dtype.empty() ? "<empty>" : stage.processcvu.out_dtype.c_str(),
          stage.processcvu.default_input_name.empty() ? "<empty>"
                                                      : stage.processcvu.default_input_name.c_str(),
          stage.processcvu.default_output_names.size());
    }

    for (std::size_t i = 0; i < stage.logical_inputs.size(); ++i) {
      const auto& tensor = stage.logical_inputs[i];
      const std::string shape = tensor_shape_string(tensor.shape);
      std::fprintf(stderr,
                   "[MLA-CONTRACT][Graph]   logical_input[%zu] logical_index=%d backend_index=%d "
                   "physical_index=%d dtype=%s layout=%s shape=%s logical_name=%s backend_name=%s "
                   "segment=%s byte_offset=%lld size_bytes=%llu\n",
                   i, tensor.logical_index, tensor.backend_input_index, tensor.physical_index,
                   tensor.dtype.empty() ? "<empty>" : tensor.dtype.c_str(),
                   tensor.layout.empty() ? "<empty>" : tensor.layout.c_str(), shape.c_str(),
                   tensor.logical_name.empty() ? "<empty>" : tensor.logical_name.c_str(),
                   tensor.backend_name.empty() ? "<empty>" : tensor.backend_name.c_str(),
                   tensor.segment_name.empty() ? "<empty>" : tensor.segment_name.c_str(),
                   static_cast<long long>(tensor.byte_offset),
                   static_cast<unsigned long long>(tensor.size_bytes));
    }

    for (std::size_t i = 0; i < stage.physical_inputs.size(); ++i) {
      const auto& physical = stage.physical_inputs[i];
      std::fprintf(stderr,
                   "[MLA-CONTRACT][Graph]   physical_input[%zu] physical_index=%d allocator=%d "
                   "segment=%s size_bytes=%llu source_physical_index=%d source_byte_offset=%lld\n",
                   i, physical.physical_index, physical.allocator_index,
                   physical.segment_name.empty() ? "<empty>" : physical.segment_name.c_str(),
                   static_cast<unsigned long long>(physical.size_bytes),
                   physical.source_physical_index,
                   static_cast<long long>(physical.source_byte_offset));
    }

    for (std::size_t i = 0; i < stage.logical_outputs.size(); ++i) {
      const auto& tensor = stage.logical_outputs[i];
      const std::string shape = tensor_shape_string(tensor.shape);
      std::fprintf(stderr,
                   "[MLA-CONTRACT][Graph]   logical_output[%zu] logical_index=%d backend_index=%d "
                   "physical_index=%d output_slot=%d dtype=%s layout=%s shape=%s logical_name=%s "
                   "backend_name=%s segment=%s byte_offset=%lld size_bytes=%llu\n",
                   i, tensor.logical_index, tensor.backend_output_index, tensor.physical_index,
                   tensor.output_slot, tensor.dtype.empty() ? "<empty>" : tensor.dtype.c_str(),
                   tensor.layout.empty() ? "<empty>" : tensor.layout.c_str(), shape.c_str(),
                   tensor.logical_name.empty() ? "<empty>" : tensor.logical_name.c_str(),
                   tensor.backend_name.empty() ? "<empty>" : tensor.backend_name.c_str(),
                   tensor.segment_name.empty() ? "<empty>" : tensor.segment_name.c_str(),
                   static_cast<long long>(tensor.byte_offset),
                   static_cast<unsigned long long>(tensor.size_bytes));
    }

    for (std::size_t i = 0; i < stage.input_bindings.size(); ++i) {
      const auto& binding = stage.input_bindings[i];
      std::fprintf(stderr,
                   "[MLA-CONTRACT][Graph]   input_binding[%zu] sink_pad=%d local_logical_input=%d "
                   "src_stage=%s src_logical=%d src_slot=%d src_physical=%d cm_input=%s "
                   "source_segment=%s required=%d\n",
                   i, binding.sink_pad_index, binding.local_logical_input_index,
                   binding.src_stage_id.empty() ? "<empty>" : binding.src_stage_id.c_str(),
                   binding.src_logical_output_index, binding.src_output_slot,
                   binding.src_physical_output_index,
                   binding.cm_input_name.empty() ? "<empty>" : binding.cm_input_name.c_str(),
                   binding.source_segment_name.empty() ? "<empty>"
                                                       : binding.source_segment_name.c_str(),
                   binding.required ? 1 : 0);
    }

    for (std::size_t i = 0; i < stage.output_order.size(); ++i) {
      const auto& route = stage.output_order[i];
      std::fprintf(stderr,
                   "[MLA-CONTRACT][Graph]   output_order[%zu] slot=%d logical=%d tensor_index=%d "
                   "cm_output=%s segment=%s\n",
                   i, route.output_slot, route.logical_output_index, route.tensor_index,
                   route.cm_output_name.empty() ? "<empty>" : route.cm_output_name.c_str(),
                   route.segment_name.empty() ? "<empty>" : route.segment_name.c_str());
    }
  }
}

using ExplicitBindingIndex = std::unordered_map<std::string, const gst::launch::Assignment*>;

const char* launch_name_origin_kind(LaunchNameOrigin::Kind kind) {
  switch (kind) {
  case LaunchNameOrigin::Kind::NodeFragment:
    return "Node fragment";
  case LaunchNameOrigin::Kind::Boundary:
    return "boundary";
  case LaunchNameOrigin::Kind::Queue:
    return "queue";
  case LaunchNameOrigin::Kind::Tap:
    return "tap";
  case LaunchNameOrigin::Kind::AppSrc:
    return "appsrc";
  case LaunchNameOrigin::Kind::AppSink:
    return "appsink";
  case LaunchNameOrigin::Kind::Mux:
    return "mux/tee";
  case LaunchNameOrigin::Kind::RtspHelper:
    return "RTSP helper";
  case LaunchNameOrigin::Kind::Unknown:
    return "unknown/generated";
  }
  return "unknown/generated";
}

std::vector<LaunchNameOrigin> launch_name_origin_ledger(const BuildResult* build) {
  if (!build) {
    return {};
  }
  std::vector<LaunchNameOrigin> origins = build->framework_name_origins;
  if (build->diag) {
    for (const auto& report : build->diag->node_reports) {
      for (const auto& name : report.elements) {
        origins.push_back(LaunchNameOrigin{
            .kind = report.index < 0 && report.kind == "RealtimeLatestMux"
                        ? LaunchNameOrigin::Kind::Mux
                        : LaunchNameOrigin::Kind::NodeFragment,
            .name = name,
            .node_index = report.index,
            .node_kind = report.kind,
            .role = report.index < 0 ? "framework node report" : "rendered Node fragment",
        });
      }
    }
    for (const auto& boundary : build->diag->boundaries) {
      if (boundary) {
        origins.push_back(LaunchNameOrigin{
            .kind = LaunchNameOrigin::Kind::Boundary,
            .name = boundary->boundary_name,
            .node_index = boundary->after_node_index,
            .role = "diagnostic boundary",
        });
      }
    }
  }
  if (!build->appsink_name.empty() &&
      std::none_of(origins.begin(), origins.end(),
                   [&](const auto& origin) { return origin.name == build->appsink_name; })) {
    origins.push_back(LaunchNameOrigin{
        .kind = LaunchNameOrigin::Kind::AppSink,
        .name = build->appsink_name,
        .role = "terminal sink",
    });
  }
  return origins;
}

std::string describe_launch_name_origins(std::string_view name,
                                         const std::vector<LaunchNameOrigin>& ledger) {
  std::ostringstream out;
  bool found = false;
  for (const auto& origin : ledger) {
    if (origin.name != name) {
      continue;
    }
    out << (found ? "; " : "");
    found = true;
    out << launch_name_origin_kind(origin.kind);
    if (origin.node_index >= 0) {
      out << " node[" << origin.node_index << ']';
    }
    if (!origin.node_kind.empty()) {
      out << " kind='" << origin.node_kind << "'";
    }
    if (!origin.role.empty()) {
      out << " role='" << origin.role << "'";
    }
  }
  return found ? out.str() : "unknown/generated (no matching rendered metadata)";
}

ExplicitBindingIndex validate_explicit_bindings_or_throw(
    const gst::launch::Analysis& binding_analysis, const std::string& pipeline, const char* where,
    const BuildResult* build = nullptr, std::span<const LaunchNameOrigin> extra_origins = {}) {
  const auto explicit_bindings = gst::launch::explicit_name_bindings(binding_analysis);
  auto origins = launch_name_origin_ledger(build);
  origins.insert(origins.end(), extra_origins.begin(), extra_origins.end());
  ExplicitBindingIndex explicit_by_name;
  explicit_by_name.reserve(explicit_bindings.size());
  for (const auto* binding : explicit_bindings) {
    if (!binding || binding->canonical_value.empty()) {
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape,
          std::string(where ? where : "Graph::build") +
              ": explicit GStreamer element name must not be empty at byte " +
              std::to_string(binding ? binding->value_span.begin : 0U) + "\nPipeline:\n" + pipeline,
          "Give every explicitly named element a non-empty, segment-unique name.", pipeline);
    }
    const auto [existing, inserted] = explicit_by_name.emplace(binding->canonical_value, binding);
    if (!inserted) {
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape,
          std::string(where ? where : "Graph::build") +
              ": duplicate explicit GStreamer element name '" + binding->canonical_value +
              "' in one materialized pipeline segment (declarations at bytes " +
              std::to_string(existing->second->value_span.begin) + " and " +
              std::to_string(binding->value_span.begin) +
              "). Origins: " + describe_launch_name_origins(binding->canonical_value, origins) +
              ".\nPipeline:\n" + pipeline,
          "Use a unique short name in this segment. Automatic renaming is disabled because "
          "names can participate in pad and routing references.",
          pipeline);
    }
  }
  return explicit_by_name;
}

pipeline_internal::NormalizedDiagnostic
kernel_preparation_diagnostic(const simaai::scheduler::client::Error& failure, const char* where) {
  // Cold failures use the same canonical presentation as plugin bus errors.
  // Do not collapse malformed requests and absent capabilities into graph shape.
  pipeline_internal::RawGstError raw;
  raw.factory_name = "neatkernelrunner";
  raw.source_name = where ? where : "Graph::build";
  raw.message = failure.field + ": " + failure.message;
  raw.details = {{"neat-diagnostic-id", "neatkernelrunner.failure"},
                 {"runtime-category", simaai::scheduler::client::error_code_name(failure.code)},
                 {"runtime-phase", simaai::scheduler::client::error_phase_name(failure.phase)},
                 {"runtime-field", failure.field}};
  if (failure.kernel_code)
    raw.details.emplace("kernel-code", std::to_string(static_cast<int>(*failure.kernel_code)));
  if (!failure.rule_id.empty())
    raw.details.emplace("kernel-rule", failure.rule_id);
  if (failure.operation_index)
    raw.details.emplace("operation-index", std::to_string(*failure.operation_index));
  return pipeline_internal::classify_gst_error(std::move(raw));
}

[[noreturn]] void
throw_kernel_preparation_diagnostic(const pipeline_internal::NormalizedDiagnostic& diagnostic,
                                    const std::string& pipeline_string) {
  session_build_throw_session_error_simple(
      diagnostic.error_code,
      pipeline_internal::render_diagnostic_body(
          diagnostic, pipeline_internal::ux::should_emit_gstreamer_for_current_context()),
      "", pipeline_string);
}

void throw_kernel_preparation_error(const simaai::scheduler::client::Error& failure,
                                    const char* where, const std::string& pipeline_string) {
  // Application factories used to execute directly at this cold boundary.
  // Preserve their original exception type and message across Scheduler's
  // result API; declared validation/provider errors still use NeatError below.
  if (failure.application_exception)
    std::rethrow_exception(failure.application_exception);
  throw_kernel_preparation_diagnostic(kernel_preparation_diagnostic(failure, where),
                                      pipeline_string);
}

void prepare_stage_contracts(BuildResult& build, const char* where) {
  if (!build.manifest_diagnostics.errors.empty()) {
    if (const auto& failure = build.manifest_diagnostics.preparation_error)
      internal::throw_if_device_preparation_error(*failure, where, build.pipeline_string);
    std::ostringstream message;
    message << (where ? where : "Graph::build") << ": contract compilation failed";
    for (const auto& error : build.manifest_diagnostics.errors) {
      message << "\n  - " << error;
    }
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape, message.str(),
        "Supply the required input context and correct the reported stage contract.",
        build.pipeline_string);
  }
  const auto& pipeline_string = build.pipeline_string;
  using namespace simaai::neat::pipeline_internal::sima;
  ManifestBuildDiagnostics manifest_diag;
  // Helper: append captured compile/render diagnostics (collected by
  // session_build_compile_contracts and stashed on build.manifest_diagnostics)
  // to a wrapper failure message. The pipeline-shape throws below would
  // otherwise discard the specific stage-level error string that explains
  // *why* the rendered manifest came back empty or partial — historically
  // surfacing as a generic "compiled manifest is missing" with no signal
  // about which stage's compile or render call actually failed.
  const auto append_compile_render_diagnostics = [&](std::string& msg) {
    const auto& diag_errors = build.manifest_diagnostics.errors;
    const auto& diag_warnings = build.manifest_diagnostics.warnings;
    if (diag_errors.empty() && diag_warnings.empty()) {
      return;
    }
    std::ostringstream oss;
    oss << msg;
    if (!diag_errors.empty()) {
      oss << "\nCompile/render diagnostics (errors):";
      for (const auto& e : diag_errors) {
        oss << "\n  - " << e;
      }
    }
    if (!diag_warnings.empty()) {
      oss << "\nCompile/render diagnostics (warnings):";
      for (const auto& w : diag_warnings) {
        oss << "\n  - " << w;
      }
    }
    msg = oss.str();
  };
  const bool has_compiled_stage_contracts =
      build.compiled_contracts && !build.compiled_contracts->stages.empty();
  if (has_compiled_stage_contracts && !build.rendered_manifest.has_value()) {
    std::string msg = std::string(where ? where : "Graph::build") +
                      ": compiled manifest is missing; semantic contracts were not rendered";
    append_compile_render_diagnostics(msg);
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape, msg,
        "Compile and render stage contracts before pipeline parse/attach.", pipeline_string);
  }
  if (build.compiled_contracts && !build.compiled_contracts->fully_renderable) {
    std::string msg = std::string(where ? where : "Graph::build") +
                      ": compiled contracts are partial; resolver fallback is no longer supported";
    append_compile_render_diagnostics(msg);
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape, msg,
        "Migrate every semantic stage to compiled-contract render before building the pipeline.",
        pipeline_string);
  }
  std::optional<SimaPluginStaticManifest> transformed_manifest;
  if (build.rendered_manifest.has_value()) {
    transformed_manifest =
        transform_manifest_stage_names(*build.rendered_manifest, build.name_transform);
    validate_boxdecode_manifest_completeness(build, *transformed_manifest, &manifest_diag);
  }

  for (const auto& warning : manifest_diag.warnings) {
    if (env_bool("SIMA_MANIFEST_DEBUG", false)) {
      std::fprintf(stderr, "[DBG] %s: manifest warning: %s\n", where ? where : "Graph::build",
                   warning.c_str());
    }
  }
  if (!manifest_diag.errors.empty()) {
    std::ostringstream oss;
    oss << (where ? where : "Graph::build") << ": static manifest resolution failed:\n";
    for (const auto& error : manifest_diag.errors) {
      oss << "  - " << error << '\n';
    }
    std::string msg = oss.str();
    append_compile_render_diagnostics(msg);
    session_build_throw_session_error_simple(error_codes::kPipelineShape, msg,
                                             "Fix manifest field ownership/precedence issues.",
                                             pipeline_string);
  }

  if (transformed_manifest.has_value() && !transformed_manifest->stages.empty()) {
    const auto pipeline_elements =
        pipeline_internal::sima::parse_pipeline_elements(pipeline_string);
    // Core owns semantic lowering and metadata policy. Scheduler receives only
    // checked canonical operations and carrier routes, never legacy CVU config.
    if (auto failure = pipeline_internal::sima::prepare_kernel_stage_recipes(
            &*transformed_manifest, build.rendered_manifest, pipeline_elements,
            build.model_source_paths, build.name_transform)) {
      throw_kernel_preparation_error(*failure, where, pipeline_string);
    }
    const bool terminal_observer = env_bool("SIMA_GST_FLOW_DEBUG", false) ||
                                   env_bool("SIMA_GST_BOUNDARY_PROBES", false) ||
                                   env_bool("SIMA_GST_DETESS_INPUT_DEBUG", false) ||
                                   env_bool("SIMA_GST_DETESS_OUTPUT_DEBUG", false) ||
                                   env_bool("SIMA_GST_APPSINK_BUFFER_DEBUG", false) ||
                                   env_bool("SIMA_GST_ALL_BUFFER_DEBUG", false) ||
                                   env_bool("SIMA_GST_BOXDECODE_BUFFER_DEBUG", false) ||
                                   !env_str("SIMA_GST_ELEMENT_BUFFER_DEBUG", "").empty();
    // This candidate comes from the typed public endpoint. Scheduler proves
    // the actual stopped stage-to-appsink edge during cohort admission.
    auto endpoint = build.public_output_endpoint;
    if (terminal_observer && build.output_placement == OutputPlacement::Auto)
      endpoint.reset();
    else if (endpoint && !endpoint->terminal_stage_key.empty())
      endpoint->terminal_stage_key =
          apply_name_transform(build.name_transform, endpoint->terminal_stage_key);
    try {
      pipeline_internal::sima::finalize_pipeline_storage(
          *transformed_manifest, endpoint ? &*endpoint : nullptr, build.output_placement,
          build.compatible_output_names);
    } catch (const std::invalid_argument& error) {
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape, "Output '" + build.public_output_name + "': " + error.what(),
          "", pipeline_string);
    }
    if (build.compiled_contracts)
      build.compiled_contracts->model_storage_scopes.reset();
    if (build.rendered_manifest)
      build.rendered_manifest->model_storage_scopes.reset();
    if (auto failure = pipeline_internal::sima::finalize_stage_publications(&*transformed_manifest))
      throw_kernel_preparation_error(*failure, where, pipeline_string);
    const SimaPluginStaticManifest& manifest = *transformed_manifest;
    dump_mla_contract_debug(manifest, where);
    if (env_bool("SIMA_MANIFEST_DEBUG", false)) {
      const std::string manifest_json = serialize_manifest_json(manifest);
      std::fprintf(stderr, "[DBG] %s: manifest=%s\n", where ? where : "Graph::build",
                   manifest_json.c_str());
    }
  }

  if (build.output_placement == OutputPlacement::DSP &&
      (!transformed_manifest || transformed_manifest->stages.empty()))
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape,
        "Output '" + build.public_output_name +
            "': DSP placement requires a Core-allocated tensor output.",
        "Use tensor.dsp() to copy externally allocated output.", pipeline_string);
  build.prepared_manifest = std::move(transformed_manifest);
}

static GstElement* parse_pipeline_or_throw(const BuildResult& build, const char* where) {
  const auto timing_start = pipeline_internal::build_timing_now();
  if (build.rendered_manifest && !build.prepared_manifest) {
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape,
        std::string(where ? where : "Graph::build") + ": stage contracts were not prepared",
        "Prepare checked recipes and final storage before pipeline admission.",
        build.pipeline_string);
  }
  const auto& pipeline_string = build.pipeline_string;
  if (build.diag) {
    build.diag->pipeline_string = pipeline_string;
  }
  const auto binding_analysis = gst::launch::analyze(pipeline_string);
  ExplicitBindingIndex explicit_by_name;
  if (binding_analysis.complete) {
    explicit_by_name =
        validate_explicit_bindings_or_throw(binding_analysis, pipeline_string, where, &build);
  }

  const auto gst_parse_start = pipeline_internal::build_timing_now();
  auto parsed = simaai::neat::gst::parse_launch(pipeline_string);
  const auto gst_parse_us = pipeline_internal::build_timing_us(gst_parse_start);
  GstElement* pipeline = parsed.get();
  const bool had_pipeline = (pipeline != nullptr);
  const bool parse_error = parsed.had_error() || !had_pipeline || !GST_IS_BIN(pipeline);

  if (parse_error) {
    pipeline_internal::NormalizedDiagnostic diagnostic =
        pipeline_internal::classify_gst_parse_error(parsed.error(), pipeline_string);
    if (!parsed.had_error() && had_pipeline) {
      diagnostic.title = "GStreamer returned an invalid pipeline root.";
      diagnostic.actions = {
          "Check the custom pipeline fragment and ensure it creates a complete pipeline.",
      };
    }
    session_build_throw_session_error_simple(
        diagnostic.error_code,
        pipeline_internal::render_diagnostic_body(
            diagnostic, pipeline_internal::ux::should_emit_gstreamer_for_current_context()),
        "", pipeline_string);
  }

  if (!binding_analysis.complete) {
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape,
        std::string(where ? where : "Graph::build") +
            ": GStreamer accepted a launch string whose explicit name bindings could not be "
            "analyzed safely.\nPipeline:\n" +
            pipeline_string,
        "Fix malformed quoting/escaping or use supported gst-launch assignment syntax.",
        pipeline_string);
  }

  const auto object_inventory = simaai::neat::gst::inventory_elements(pipeline);
  const auto name_origins = launch_name_origin_ledger(&build);
  std::unordered_map<std::string, std::vector<const simaai::neat::gst::ElementObjectInfo*>>
      actual_by_name;
  actual_by_name.reserve(object_inventory.size());
  for (const auto& object : object_inventory) {
    if (object.factory_name == "udpsink" &&
        std::any_of(name_origins.begin(), name_origins.end(), [&](const auto& origin) {
          return origin.node_kind == "UdpOutput" && origin.name == object.short_name;
        })) {
      pipeline_internal::GstSinkPtr sink(
          gst_bin_get_by_name(GST_BIN(pipeline), object.short_name.c_str()));
      g_autofree gchar* clients = nullptr;
      g_autofree gchar* host = nullptr;
      g_object_get(sink.get(), "clients", &clients, "host", &host, nullptr);
      if (!clients || !*clients) {
        session_build_throw_session_error_simple(
            error_codes::kIoOpen, std::string("Cannot resolve UdpOutput.host '") + host + "'.",
            "Check name resolution on the target and retry.", pipeline_string);
      }
    }
    if (!object.short_name.empty()) {
      actual_by_name[object.short_name].push_back(&object);
    }
  }
  for (const auto& [name, objects] : actual_by_name) {
    if (objects.size() <= 1U) {
      continue;
    }
    std::ostringstream paths;
    for (std::size_t i = 0; i < objects.size(); ++i) {
      if (i != 0U) {
        paths << ", ";
      }
      paths << (objects[i]->object_path.empty() ? "<unknown>" : objects[i]->object_path);
    }
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape,
        std::string(where ? where : "Graph::build") + ": ambiguous GStreamer short name '" + name +
            "' occurs more than once in one materialized pipeline segment: " + paths.str() +
            ". Origins: " + describe_launch_name_origins(name, name_origins) + "\nPipeline:\n" +
            pipeline_string,
        "Use globally unique short element names within this parsed segment.", pipeline_string);
  }
  for (const auto& [name, binding] : explicit_by_name) {
    const auto actual = actual_by_name.find(name);
    if (actual == actual_by_name.end() || actual->second.size() != 1U) {
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape,
          std::string(where ? where : "Graph::build") + ": explicit GStreamer element name '" +
              name + "' declared at byte " + std::to_string(binding->value_span.begin) +
              " did not survive construction exactly once. GStreamer may have dropped an "
              "element while assembling the bin. Origin: " +
              describe_launch_name_origins(name, name_origins) + ".\nPipeline:\n" + pipeline_string,
          "Make every element name unique in the final segment and keep declarations and named "
          "pad references synchronized.",
          pipeline_string);
    }
  }

  // ParsedLaunch retains ownership through every cold construction step.
  session_test::maybe_throw_composition_failure_for_test(
      session_test::CompositionFailurePoint::PipelineBeforeManifest);

  const auto& transformed_manifest = build.prepared_manifest;

  if (build.diag) {
    auto plan = std::make_shared<pipeline_internal::SegmentBuildPlan>();
    plan->node_reports = build.diag->node_reports;
    // Final stage names already match their pipeline elements.
    plan->rendered_manifest = transformed_manifest;
    build.diag->build_plan = std::move(plan);
  }

  std::vector<pipeline_internal::sima::SchedulerStageRequest> requests;
  if (transformed_manifest) {
    for (const auto& stage : transformed_manifest->stages) {
      if (!stage.frame_layout)
        continue;
      auto resolved_budget = pipeline_internal::sima::kernel_runner_stage_budget(
          stage.native_execution_capacity, build.kernel_runner_capacity,
          build.kernel_runner_output_pool_capacity);
      if (const auto* failure = std::get_if<::simaai::scheduler::client::Error>(&resolved_budget)) {
        throw_kernel_preparation_error(*failure, where, pipeline_string);
      }
      const auto budget = std::get<pipeline_internal::sima::KernelRunnerBudget>(resolved_budget);
      requests.push_back(
          {stage.element_name, budget.execution_capacity, budget.output_pool_capacity,
           build.kernel_runner_compact ? std::string_view(build.appsink_name) : std::string_view{},
           &stage,
           std::any_of(stage.frame_layout->allocations.begin(),
                       stage.frame_layout->allocations.end(),
                       [](const auto& allocation) {
                         return allocation.policy ==
                                ::simaai::scheduler::client::AllocationPolicy::RequireHostCpu;
                       })
               ? std::string_view(build.appsink_name)
               : std::string_view{}});
    }
  }
  // Even an empty cohort is checked: a custom rendered runner without a
  // corresponding typed stage must fail during construction, not at READY.
  if (auto failure = pipeline_internal::sima::prepare_and_attach_stages(
          pipeline, requests, build.kernel_runner_a65_workers)) {
    throw_kernel_preparation_error(*failure, where, pipeline_string);
  }

  session_test::maybe_throw_composition_failure_for_test(
      session_test::CompositionFailurePoint::PipelinePrepared);
  pipeline_internal::emit_build_timing(
      "parse_pipeline_or_throw",
      {{"gst_parse_launch", gst_parse_us},
       {"stage_preparation", pipeline_internal::build_timing_us(timing_start) - gst_parse_us},
       {"total", pipeline_internal::build_timing_us(timing_start)}},
      std::string("where=") + (where ? where : "Graph::build") +
          " pipeline_chars=" + std::to_string(pipeline_string.size()));
  return parsed.release();
}

static int parse_sdp_fps_value(const char* value) {
  if (!value || !*value)
    return 0;
  char* end = nullptr;
  const double num = std::strtod(value, &end);
  if (end == value)
    return 0;
  double fps = num;
  if (*end == '/') {
    char* end_den = nullptr;
    const double den = std::strtod(end + 1, &end_den);
    if (end_den != end + 1 && den > 0.0) {
      fps = num / den;
    }
  }
  if (fps <= 0.0)
    return 0;
  const double rounded = std::round(fps);
  if (std::fabs(fps - rounded) > 0.1)
    return 0;
  return static_cast<int>(rounded);
}

static int parse_sdp_fps(const GstSDPMessage* sdp) {
  if (!sdp)
    return 0;
  const char* session_fps = gst_sdp_message_get_attribute_val(sdp, "framerate");
  int fps = parse_sdp_fps_value(session_fps);
  if (fps > 0)
    return fps;

  const guint media_count = gst_sdp_message_medias_len(sdp);
  for (guint i = 0; i < media_count; ++i) {
    const GstSDPMedia* media = gst_sdp_message_get_media(sdp, i);
    if (!media)
      continue;
    const char* media_type = gst_sdp_media_get_media(media);
    if (media_type && std::strcmp(media_type, "video") != 0)
      continue;
    const char* media_fps = gst_sdp_media_get_attribute_val(media, "framerate");
    fps = parse_sdp_fps_value(media_fps);
    if (fps > 0)
      return fps;
  }

  return 0;
}

static bool ascii_iequals_prefix(const char* lhs, const char* rhs, size_t len) {
  if (!lhs || !rhs)
    return false;
  for (size_t i = 0; i < len; ++i) {
    if (lhs[i] == '\0' || rhs[i] == '\0')
      return false;
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

static bool sdp_media_has_payload(const GstSDPMedia* media, int payload_type) {
  if (!media || payload_type <= 0)
    return false;
  const guint format_count = gst_sdp_media_formats_len(media);
  for (guint i = 0; i < format_count; ++i) {
    const char* format = gst_sdp_media_get_format(media, i);
    if (!format)
      continue;
    char* end = nullptr;
    const long payload = std::strtol(format, &end, 10);
    if (end != format && payload == payload_type)
      return true;
  }
  return false;
}

static bool sdp_rtpmap_matches_encoding(const char* value, int payload_type,
                                        const char* encoding_name) {
  if (!value || !encoding_name || !*encoding_name)
    return false;
  char* end = nullptr;
  const long payload = std::strtol(value, &end, 10);
  if (end == value || (payload_type > 0 && payload != payload_type))
    return false;
  while (*end && std::isspace(static_cast<unsigned char>(*end))) {
    ++end;
  }
  const size_t encoding_len = std::strlen(encoding_name);
  if (!ascii_iequals_prefix(end, encoding_name, encoding_len))
    return false;
  const char next = end[encoding_len];
  return next == '\0' || next == '/' || std::isspace(static_cast<unsigned char>(next));
}

static bool sdp_media_matches_payload_encoding(const GstSDPMedia* media, int payload_type,
                                               const char* encoding_name) {
  if (payload_type > 0 && !sdp_media_has_payload(media, payload_type))
    return false;

  bool saw_rtpmap_for_payload = false;
  bool saw_static_jpeg_payload_rtpmap = false;
  const int attr_count = gst_sdp_media_attributes_len(media);
  for (int i = 0; i < attr_count; ++i) {
    const GstSDPAttribute* attr = gst_sdp_media_get_attribute(media, i);
    if (!attr || !attr->key || !attr->value || std::strcmp(attr->key, "rtpmap") != 0)
      continue;

    char* end = nullptr;
    const long payload = std::strtol(attr->value, &end, 10);
    if (end == attr->value || (payload_type > 0 && payload != payload_type))
      continue;

    saw_rtpmap_for_payload = true;
    if (payload == 26)
      saw_static_jpeg_payload_rtpmap = true;
    if (sdp_rtpmap_matches_encoding(attr->value, payload_type, encoding_name))
      return true;
  }

  if (payload_type <= 0 && std::strcmp(encoding_name, "JPEG") == 0 &&
      sdp_media_has_payload(media, 26) && !saw_static_jpeg_payload_rtpmap) {
    return true;
  }

  return payload_type > 0 && !saw_rtpmap_for_payload;
}

static int parse_sdp_fps_for_rtp_payload(const GstSDPMessage* sdp, int payload_type,
                                         const char* encoding_name) {
  if (!sdp)
    return 0;

  const guint media_count = gst_sdp_message_medias_len(sdp);
  for (guint i = 0; i < media_count; ++i) {
    const GstSDPMedia* media = gst_sdp_message_get_media(sdp, i);
    if (!media)
      continue;
    const char* media_type = gst_sdp_media_get_media(media);
    if (media_type && std::strcmp(media_type, "video") != 0)
      continue;
    if (!sdp_media_matches_payload_encoding(media, payload_type, encoding_name))
      continue;
    const int fps = parse_sdp_fps_value(gst_sdp_media_get_attribute_val(media, "framerate"));
    if (fps > 0)
      return fps;
  }

  return parse_sdp_fps_value(gst_sdp_message_get_attribute_val(sdp, "framerate"));
}

struct H264CapsFixupCtx {
  std::string element_name;
  std::string rtsp_element_name;
  int rtp_payload_type = -1; // H264Depacketize's payload; -1 matches any H.264 media
  int fallback_fps = -1;
  int fallback_width = -1;
  int fallback_height = -1;
  std::atomic<int> sdp_fps{0};
  std::atomic<int> derived_fps{0};
  std::atomic<int> derived_width{0};
  std::atomic<int> derived_height{0};
  GstClockTime last_pts = GST_CLOCK_TIME_NONE;
  int fps_samples = 0;
  GstClockTime fps_total_delta = 0;
  bool logged = false;
  bool error_reported = false;
  bool derived_logged = false;
  bool derived_dims_logged = false;
  bool sprop_logged = false;
  // Set by the CAPS repair when this fixup filled a field from its own fallback, so that a value
  // derived later from the stream still replaces that guess.
  std::atomic<bool> width_is_fallback{false};
  std::atomic<bool> height_is_fallback{false};
  std::atomic<bool> fps_is_fallback{false};
};

struct H264FallbackFields {
  bool width = false;
  bool height = false;
  bool fps = false;
};
// The fixup's sink-pad and src-pad probes and an RTSP on-sdp handler share one context.
using H264CapsFixupCtxRef = std::shared_ptr<H264CapsFixupCtx>;

struct EncodedCapsFixupCtx {
  std::string element_name;
  std::string media_type;
  std::string rtsp_element_name;
  int fallback_fps = -1;
  int rtp_payload_type = -1;
  std::string rtp_encoding_name;
  bool use_rtsp_sdp_fps = false;
  std::atomic<int> sdp_fps{0};
  GstClockTime frame_interval = 0;
  GstClockTime last_pts = GST_CLOCK_TIME_NONE;
  // Touched only by the CAPS-event path, which the pad serializes.
  bool logged = false;
  bool missing_logged = false;
};
// The fixup's sink-pad and src-pad probes and an RTSP on-sdp handler share one context.
using EncodedCapsFixupCtxRef = std::shared_ptr<EncodedCapsFixupCtx>;

static bool h264_sdp_dump_enabled() {
  static int cached = -1;
  if (cached >= 0) {
    return cached == 1;
  }
  const char* env = std::getenv("SIMA_H264_SDP_DUMP");
  if (env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
      std::strcmp(env, "no") != 0) {
    cached = 1;
  } else {
    cached = 0;
  }
  return cached == 1;
}

static bool h264_sps_fixup_stream_enabled() {
  static int cached = -1;
  if (cached >= 0) {
    return cached == 1;
  }
  const char* env = std::getenv("SIMA_H264_SPS_FIXUP_STREAM");
  if (env && *env && std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
      std::strcmp(env, "no") != 0) {
    cached = 1;
  } else {
    cached = 0;
  }
  return cached == 1;
}

struct H264BitReader {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t bitpos = 0;

  bool read_bits(unsigned n, uint32_t* out) {
    if (!out)
      return false;
    if (n == 0) {
      *out = 0;
      return true;
    }
    if (bitpos + n > size * 8)
      return false;
    uint32_t val = 0;
    for (unsigned i = 0; i < n; ++i) {
      const size_t idx = bitpos + i;
      const size_t byte = idx / 8;
      const unsigned shift = 7 - static_cast<unsigned>(idx % 8);
      val = (val << 1) | ((data[byte] >> shift) & 0x01);
    }
    bitpos += n;
    *out = val;
    return true;
  }

  bool read_ue(uint32_t* out) {
    if (!out)
      return false;
    unsigned zeros = 0;
    while (true) {
      uint32_t bit = 0;
      if (!read_bits(1, &bit))
        return false;
      if (bit == 1)
        break;
      ++zeros;
      if (zeros > 31)
        return false;
    }
    if (zeros == 0) {
      *out = 0;
      return true;
    }
    uint32_t rest = 0;
    if (!read_bits(zeros, &rest))
      return false;
    *out = ((1u << zeros) - 1u) + rest;
    return true;
  }

  bool read_se(int32_t* out) {
    if (!out)
      return false;
    uint32_t ue = 0;
    if (!read_ue(&ue))
      return false;
    int32_t val = (ue & 1) ? static_cast<int32_t>((ue + 1) / 2) : -static_cast<int32_t>(ue / 2);
    *out = val;
    return true;
  }
};

static bool h264_skip_scaling_list(H264BitReader& br, int size) {
  int last_scale = 8;
  int next_scale = 8;
  for (int i = 0; i < size; ++i) {
    if (next_scale != 0) {
      int32_t delta = 0;
      if (!br.read_se(&delta))
        return false;
      next_scale = (last_scale + delta + 256) % 256;
    }
    last_scale = (next_scale == 0) ? last_scale : next_scale;
  }
  return true;
}

static std::vector<uint8_t> h264_ebsp_to_rbsp(const uint8_t* data, size_t size) {
  std::vector<uint8_t> out;
  if (!data || size == 0)
    return out;
  out.reserve(size);
  int zero_count = 0;
  for (size_t i = 0; i < size; ++i) {
    const uint8_t b = data[i];
    if (zero_count >= 2 && b == 0x03) {
      zero_count = 0;
      continue;
    }
    out.push_back(b);
    if (b == 0x00) {
      ++zero_count;
    } else {
      zero_count = 0;
    }
  }
  return out;
}

static bool h264_parse_sps_dimensions(const uint8_t* data, size_t size, int* out_w, int* out_h) {
  if (!data || size == 0 || !out_w || !out_h)
    return false;

  H264BitReader br;
  br.data = data;
  br.size = size;

  uint32_t profile_idc = 0;
  uint32_t tmp = 0;
  if (!br.read_bits(8, &profile_idc))
    return false;
  if (!br.read_bits(8, &tmp))
    return false; // constraint flags + reserved
  if (!br.read_bits(8, &tmp))
    return false; // level_idc
  if (!br.read_ue(&tmp))
    return false; // seq_parameter_set_id

  int chroma_format_idc = 1;
  bool separate_colour_plane_flag = false;
  if (profile_idc == 100 || profile_idc == 110 || profile_idc == 122 || profile_idc == 244 ||
      profile_idc == 44 || profile_idc == 83 || profile_idc == 86 || profile_idc == 118 ||
      profile_idc == 128 || profile_idc == 138 || profile_idc == 144) {
    if (!br.read_ue(&tmp))
      return false;
    chroma_format_idc = static_cast<int>(tmp);
    if (chroma_format_idc == 3) {
      uint32_t sep = 0;
      if (!br.read_bits(1, &sep))
        return false;
      separate_colour_plane_flag = (sep != 0);
    }
    if (!br.read_ue(&tmp))
      return false; // bit_depth_luma_minus8
    if (!br.read_ue(&tmp))
      return false; // bit_depth_chroma_minus8
    if (!br.read_bits(1, &tmp))
      return false; // qpprime_y_zero_transform_bypass_flag
    uint32_t scaling = 0;
    if (!br.read_bits(1, &scaling))
      return false;
    if (scaling) {
      const int count = (chroma_format_idc != 3) ? 8 : 12;
      for (int i = 0; i < count; ++i) {
        uint32_t present = 0;
        if (!br.read_bits(1, &present))
          return false;
        if (present) {
          const int size = (i < 6) ? 16 : 64;
          if (!h264_skip_scaling_list(br, size))
            return false;
        }
      }
    }
  }

  if (!br.read_ue(&tmp))
    return false; // log2_max_frame_num_minus4
  uint32_t pic_order_cnt_type = 0;
  if (!br.read_ue(&pic_order_cnt_type))
    return false;
  if (pic_order_cnt_type == 0) {
    if (!br.read_ue(&tmp))
      return false; // log2_max_pic_order_cnt_lsb_minus4
  } else if (pic_order_cnt_type == 1) {
    if (!br.read_bits(1, &tmp))
      return false; // delta_pic_order_always_zero_flag
    int32_t se = 0;
    if (!br.read_se(&se))
      return false; // offset_for_non_ref_pic
    if (!br.read_se(&se))
      return false; // offset_for_top_to_bottom_field
    uint32_t num_ref = 0;
    if (!br.read_ue(&num_ref))
      return false;
    for (uint32_t i = 0; i < num_ref; ++i) {
      if (!br.read_se(&se))
        return false;
    }
  }

  if (!br.read_ue(&tmp))
    return false; // max_num_ref_frames
  if (!br.read_bits(1, &tmp))
    return false; // gaps_in_frame_num_value_allowed_flag

  uint32_t pic_width_in_mbs_minus1 = 0;
  uint32_t pic_height_in_map_units_minus1 = 0;
  if (!br.read_ue(&pic_width_in_mbs_minus1))
    return false;
  if (!br.read_ue(&pic_height_in_map_units_minus1))
    return false;

  uint32_t frame_mbs_only_flag = 0;
  if (!br.read_bits(1, &frame_mbs_only_flag))
    return false;
  if (!frame_mbs_only_flag) {
    if (!br.read_bits(1, &tmp))
      return false; // mb_adaptive_frame_field_flag
  }
  if (!br.read_bits(1, &tmp))
    return false; // direct_8x8_inference_flag

  uint32_t frame_cropping_flag = 0;
  if (!br.read_bits(1, &frame_cropping_flag))
    return false;
  uint32_t crop_left = 0, crop_right = 0, crop_top = 0, crop_bottom = 0;
  if (frame_cropping_flag) {
    if (!br.read_ue(&crop_left))
      return false;
    if (!br.read_ue(&crop_right))
      return false;
    if (!br.read_ue(&crop_top))
      return false;
    if (!br.read_ue(&crop_bottom))
      return false;
  }

  int width = static_cast<int>(pic_width_in_mbs_minus1 + 1) * 16;
  int height = static_cast<int>(pic_height_in_map_units_minus1 + 1) * 16;
  if (!frame_mbs_only_flag)
    height *= 2;

  int crop_unit_x = 1;
  int crop_unit_y = 2 - static_cast<int>(frame_mbs_only_flag);
  if (chroma_format_idc == 1) {
    crop_unit_x = 2;
    crop_unit_y = 2 * (2 - static_cast<int>(frame_mbs_only_flag));
  } else if (chroma_format_idc == 2) {
    crop_unit_x = 2;
    crop_unit_y = 2 - static_cast<int>(frame_mbs_only_flag);
  } else if (chroma_format_idc == 3 && !separate_colour_plane_flag) {
    crop_unit_x = 1;
    crop_unit_y = 2 - static_cast<int>(frame_mbs_only_flag);
  }

  if (frame_cropping_flag) {
    width -= static_cast<int>((crop_left + crop_right) * crop_unit_x);
    height -= static_cast<int>((crop_top + crop_bottom) * crop_unit_y);
  }

  if (width <= 0 || height <= 0)
    return false;
  *out_w = width;
  *out_h = height;
  return true;
}

static bool h264_extract_sprop_sps(const char* fmtp, std::string* out_sps_b64) {
  if (!fmtp || !out_sps_b64)
    return false;
  const char* key = "sprop-parameter-sets=";
  const char* pos = std::strstr(fmtp, key);
  if (!pos)
    return false;
  pos += std::strlen(key);
  while (*pos == ' ')
    ++pos;
  const char* end = pos;
  while (*end && *end != ';' && *end != '\r' && *end != '\n')
    ++end;
  if (end == pos)
    return false;
  std::string value(pos, static_cast<size_t>(end - pos));
  const size_t comma = value.find(',');
  if (comma != std::string::npos) {
    value = value.substr(0, comma);
  }
  while (!value.empty() && value.back() == ' ')
    value.pop_back();
  if (value.empty())
    return false;
  *out_sps_b64 = value;
  return true;
}

static bool h264_parse_sps_from_sprop(const char* fmtp, int* out_w, int* out_h) {
  if (!fmtp || !out_w || !out_h)
    return false;
  std::string sps_b64;
  if (!h264_extract_sprop_sps(fmtp, &sps_b64))
    return false;

  gsize raw_len = 0;
  guchar* raw = g_base64_decode(sps_b64.c_str(), &raw_len);
  if (!raw || raw_len <= 1) {
    if (raw)
      g_free(raw);
    return false;
  }

  std::vector<uint8_t> rbsp = h264_ebsp_to_rbsp(raw + 1, raw_len - 1);
  g_free(raw);
  if (rbsp.empty())
    return false;

  return h264_parse_sps_dimensions(rbsp.data(), rbsp.size(), out_w, out_h);
}

static bool h264_parse_sps_from_sdp_text(const char* text, int* out_w, int* out_h) {
  if (!text || !out_w || !out_h)
    return false;
  const char* key = "sprop-parameter-sets=";
  const char* pos = std::strstr(text, key);
  if (!pos)
    return false;
  return h264_parse_sps_from_sprop(pos, out_w, out_h);
}

static const uint8_t* h264_find_start_code(const uint8_t* p, const uint8_t* end, int* out_len) {
  if (!p || !end || p >= end)
    return nullptr;
  for (const uint8_t* cur = p; cur + 3 < end; ++cur) {
    if (cur[0] == 0x00 && cur[1] == 0x00) {
      if (cur[2] == 0x01) {
        if (out_len)
          *out_len = 3;
        return cur;
      }
      if (cur + 3 < end && cur[2] == 0x00 && cur[3] == 0x01) {
        if (out_len)
          *out_len = 4;
        return cur;
      }
    }
  }
  return nullptr;
}

static void h264_caps_fixup_try_derive_dims(GstPad* pad, GstPadProbeInfo* info,
                                            H264CapsFixupCtx* ctx) {
  if (!pad || !info || !ctx)
    return;
  if (!h264_sps_fixup_stream_enabled())
    return;
  if (ctx->derived_width.load() > 0 && ctx->derived_height.load() > 0)
    return;

  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf)
    return;

  GstMapInfo map{};
  if (!gst_buffer_map(buf, &map, GST_MAP_READ))
    return;
  const uint8_t* data = map.data;
  const uint8_t* end = map.data + map.size;

  int sc_len = 0;
  const uint8_t* start = h264_find_start_code(data, end, &sc_len);
  while (start) {
    const uint8_t* nal_start = start + sc_len;
    if (nal_start >= end)
      break;
    int next_len = 0;
    const uint8_t* next = h264_find_start_code(nal_start, end, &next_len);
    const uint8_t* nal_end = next ? next : end;
    const size_t nal_size = static_cast<size_t>(nal_end - nal_start);
    if (nal_size > 1) {
      const uint8_t nal_type = nal_start[0] & 0x1F;
      if (nal_type == 7) {
        std::vector<uint8_t> rbsp = h264_ebsp_to_rbsp(nal_start + 1, nal_size - 1);
        int w = 0;
        int h = 0;
        if (!rbsp.empty() && h264_parse_sps_dimensions(rbsp.data(), rbsp.size(), &w, &h)) {
          int expected = 0;
          if (ctx->derived_width.compare_exchange_strong(expected, w)) {
            ctx->derived_height.store(h);
          } else if (ctx->derived_height.load() <= 0) {
            ctx->derived_height.store(h);
          }
          gst_buffer_unmap(buf, &map);

          GstCaps* caps = gst_pad_get_current_caps(pad);
          if (caps && !gst_caps_is_any(caps) && !gst_caps_is_empty(caps)) {
            GstCaps* new_caps = gst_caps_copy(caps);
            gst_caps_unref(caps);
            bool changed = false;
            const guint n = gst_caps_get_size(new_caps);
            for (guint i = 0; i < n; ++i) {
              GstStructure* s = gst_caps_get_structure(new_caps, i);
              if (!s)
                continue;
              const char* media = gst_structure_get_name(s);
              if (!media || std::strcmp(media, "video/x-h264") != 0)
                continue;
              int cw = 0;
              int ch = 0;
              if (!gst_structure_get_int(s, "width", &cw) || cw <= 0 ||
                  ctx->width_is_fallback.load()) {
                gst_structure_set(s, "width", G_TYPE_INT, w, nullptr);
                changed = true;
              }
              if (!gst_structure_get_int(s, "height", &ch) || ch <= 0 ||
                  ctx->height_is_fallback.load()) {
                gst_structure_set(s, "height", G_TYPE_INT, h, nullptr);
                changed = true;
              }
            }
            if (changed) {
              ctx->width_is_fallback.store(false);
              ctx->height_is_fallback.store(false);
              GstEvent* ev = gst_event_new_caps(new_caps);
              gst_caps_unref(new_caps);
              gst_pad_push_event(pad, ev);
            } else {
              gst_caps_unref(new_caps);
            }
          } else if (caps) {
            gst_caps_unref(caps);
          }

          if (!ctx->derived_dims_logged) {
            std::fprintf(stderr, "[rtsp] %s: derived dimensions=%dx%d (sps)\n",
                         ctx->element_name.c_str(), w, h);
            ctx->derived_dims_logged = true;
          }
          return;
        }
      }
    }
    start = next;
  }

  gst_buffer_unmap(buf, &map);
}

static void h264_caps_fixup_on_sdp(GstElement* /*src*/, GstSDPMessage* sdp, gpointer user_data) {
  auto* ctx = user_data ? static_cast<H264CapsFixupCtxRef*>(user_data)->get() : nullptr;
  if (!ctx || !sdp)
    return;

  if (h264_sdp_dump_enabled()) {
    gchar* text = gst_sdp_message_as_text(sdp);
    if (text) {
      std::fprintf(stderr, "[rtsp] %s: SDP:\n%s\n", ctx->element_name.c_str(), text);
      g_free(text);
    }
  }

  if (ctx->derived_width.load() <= 0 || ctx->derived_height.load() <= 0) {
    bool sprop_found = false;
    bool sprop_parsed = false;
    const int media_count = gst_sdp_message_medias_len(sdp);
    for (int i = 0; i < media_count; ++i) {
      const GstSDPMedia* media = gst_sdp_message_get_media(sdp, i);
      if (!media)
        continue;
      const char* media_type = gst_sdp_media_get_media(media);
      if (media_type && std::strcmp(media_type, "video") != 0)
        continue;
      const int attr_count = gst_sdp_media_attributes_len(media);
      for (int a = 0; a < attr_count; ++a) {
        const GstSDPAttribute* attr = gst_sdp_media_get_attribute(media, a);
        if (!attr || !attr->key || !attr->value)
          continue;
        if (std::strcmp(attr->key, "fmtp") != 0)
          continue;
        if (std::strstr(attr->value, "sprop-parameter-sets=") != nullptr) {
          sprop_found = true;
        }
        int w = 0;
        int h = 0;
        if (h264_parse_sps_from_sprop(attr->value, &w, &h)) {
          ctx->derived_width.store(w);
          ctx->derived_height.store(h);
          sprop_parsed = true;
          if (!ctx->derived_dims_logged) {
            std::fprintf(stderr, "[rtsp] %s: derived dimensions=%dx%d (sdp-sps)\n",
                         ctx->element_name.c_str(), w, h);
            ctx->derived_dims_logged = true;
          }
          a = attr_count; // break outer loop
          break;
        }
      }
      if (ctx->derived_width.load() > 0 && ctx->derived_height.load() > 0) {
        break;
      }
    }

    if (ctx->derived_width.load() <= 0 || ctx->derived_height.load() <= 0) {
      gchar* text = gst_sdp_message_as_text(sdp);
      if (text) {
        int w = 0;
        int h = 0;
        if (h264_parse_sps_from_sdp_text(text, &w, &h)) {
          ctx->derived_width.store(w);
          ctx->derived_height.store(h);
          sprop_found = true;
          sprop_parsed = true;
          if (!ctx->derived_dims_logged) {
            std::fprintf(stderr, "[rtsp] %s: derived dimensions=%dx%d (sdp-sps)\n",
                         ctx->element_name.c_str(), w, h);
            ctx->derived_dims_logged = true;
          }
        }
        g_free(text);
      }
    }

    if (!ctx->sprop_logged) {
      const char* state =
          sprop_found ? (sprop_parsed ? "present" : "present (parse failed)") : "missing";
      std::fprintf(stderr, "[rtsp] %s: sprop-parameter-sets %s\n", ctx->element_name.c_str(),
                   state);
      ctx->sprop_logged = true;
    }
  }

  // Only the selected H.264 media's rate: another stream of the session may run at another rate.
  const int fps = parse_sdp_fps_for_rtp_payload(sdp, ctx->rtp_payload_type, "H264");
  if (fps <= 0)
    return;
  int expected = 0;
  ctx->sdp_fps.compare_exchange_strong(expected, fps);
}

static bool h264_caps_fixup_apply(GstPad* pad, GstStructure* s, H264CapsFixupCtx* ctx,
                                  bool* out_changed, int* out_log_fps, const char** out_log_source,
                                  H264FallbackFields* fallbacks = nullptr) {
  if (!s || !ctx)
    return false;

  bool changed = false;
  const char* fps_source = nullptr;
  int applied_fps = 0;

  int width = 0;
  if (!gst_structure_get_int(s, "width", &width) || width <= 0) {
    int derived = ctx->derived_width.load();
    if (derived > 0) {
      gst_structure_set(s, "width", G_TYPE_INT, derived, nullptr);
      changed = true;
    } else if (ctx->fallback_width > 0) {
      gst_structure_set(s, "width", G_TYPE_INT, ctx->fallback_width, nullptr);
      changed = true;
      if (fallbacks)
        fallbacks->width = true;
    }
  }

  int height = 0;
  if (!gst_structure_get_int(s, "height", &height) || height <= 0) {
    int derived = ctx->derived_height.load();
    if (derived > 0) {
      gst_structure_set(s, "height", G_TYPE_INT, derived, nullptr);
      changed = true;
    } else if (ctx->fallback_height > 0) {
      gst_structure_set(s, "height", G_TYPE_INT, ctx->fallback_height, nullptr);
      changed = true;
      if (fallbacks)
        fallbacks->height = true;
    }
  }

  int num = 0;
  int den = 0;
  const bool has_fps =
      gst_structure_get_fraction(s, "framerate", &num, &den) && den == 1 && num > 0;
  if (!has_fps) {
    applied_fps = ctx->sdp_fps.load();
    if (applied_fps > 0) {
      fps_source = "sdp";
    } else if (ctx->derived_fps.load() > 0) {
      applied_fps = ctx->derived_fps.load();
      fps_source = "derived";
    } else if (ctx->fallback_fps > 0) {
      applied_fps = ctx->fallback_fps;
      fps_source = "fallback";
      if (fallbacks)
        fallbacks->fps = true;
    }
    if (applied_fps <= 0) {
      if (out_changed)
        *out_changed = changed;
      if (out_log_fps)
        *out_log_fps = 0;
      if (out_log_source)
        *out_log_source = "missing";
      return true;
    }
    gst_structure_set(s, "framerate", GST_TYPE_FRACTION, applied_fps, 1, nullptr);
    changed = true;
  }

  if (out_changed)
    *out_changed = changed;
  if (out_log_fps)
    *out_log_fps = has_fps ? num : applied_fps;
  if (out_log_source) {
    *out_log_source = fps_source ? fps_source : (has_fps ? "caps" : "missing");
  }
  return true;
}

static void h264_caps_fixup_try_derive_fps(GstPad* pad, GstPadProbeInfo* info,
                                           H264CapsFixupCtx* ctx) {
  if (!pad || !info || !ctx)
    return;
  if (ctx->derived_fps.load() > 0)
    return;

  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf)
    return;

  h264_caps_fixup_try_derive_dims(pad, info, ctx);

  GstClockTime pts = GST_BUFFER_PTS(buf);
  if (!GST_CLOCK_TIME_IS_VALID(pts)) {
    pts = GST_BUFFER_DTS(buf);
  }
  if (!GST_CLOCK_TIME_IS_VALID(pts))
    return;

  if (ctx->last_pts != GST_CLOCK_TIME_NONE && pts > ctx->last_pts) {
    const GstClockTime delta = pts - ctx->last_pts;
    ctx->fps_total_delta += delta;
    ctx->fps_samples += 1;
  }
  ctx->last_pts = pts;

  if (ctx->fps_samples < 5)
    return;

  const double avg_delta =
      static_cast<double>(ctx->fps_total_delta) / static_cast<double>(ctx->fps_samples);
  if (avg_delta <= 0.0)
    return;

  const int fps = static_cast<int>(std::lround(GST_SECOND / avg_delta));
  if (fps <= 0 || fps > 240)
    return;

  int expected = 0;
  if (!ctx->derived_fps.compare_exchange_strong(expected, fps))
    return;

  GstCaps* caps = gst_pad_get_current_caps(pad);
  if (!caps || gst_caps_is_any(caps) || gst_caps_is_empty(caps)) {
    if (caps)
      gst_caps_unref(caps);
    return;
  }

  GstCaps* new_caps = gst_caps_copy(caps);
  gst_caps_unref(caps);

  bool changed = false;
  const guint n = gst_caps_get_size(new_caps);
  for (guint i = 0; i < n; ++i) {
    GstStructure* s = gst_caps_get_structure(new_caps, i);
    if (!s)
      continue;
    const char* media = gst_structure_get_name(s);
    if (!media || std::strcmp(media, "video/x-h264") != 0)
      continue;
    int num = 0;
    int den = 0;
    const bool has_fps = gst_structure_get_fraction(s, "framerate", &num, &den) && den == 1 &&
                         num > 0 && !ctx->fps_is_fallback.load();
    if (!has_fps) {
      gst_structure_set(s, "framerate", GST_TYPE_FRACTION, fps, 1, nullptr);
      changed = true;
    }
  }

  if (!changed) {
    gst_caps_unref(new_caps);
    return;
  }
  ctx->fps_is_fallback.store(false);

  GstEvent* new_ev = gst_event_new_caps(new_caps);
  gst_caps_unref(new_caps);
  gst_pad_push_event(pad, new_ev);

  if (!ctx->derived_logged) {
    std::fprintf(stderr, "[rtsp] %s: derived framerate=%d (stream)\n", ctx->element_name.c_str(),
                 fps);
    ctx->derived_logged = true;
  }
}

static GstPadProbeReturn h264_caps_fixup_cb(GstPad* pad, GstPadProbeInfo* info,
                                            gpointer user_data) {
  auto* ctx = user_data ? static_cast<H264CapsFixupCtxRef*>(user_data)->get() : nullptr;
  if (!ctx)
    return GST_PAD_PROBE_OK;

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
    h264_caps_fixup_try_derive_fps(pad, info, ctx);
    return GST_PAD_PROBE_OK;
  }

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM) != 0) {
    GstQuery* query = GST_PAD_PROBE_INFO_QUERY(info);
    if (!query || GST_QUERY_TYPE(query) != GST_QUERY_ACCEPT_CAPS) {
      return GST_PAD_PROBE_OK;
    }

    GstCaps* caps = nullptr;
    gst_query_parse_accept_caps(query, &caps);
    if (!caps || gst_caps_get_size(caps) < 1)
      return GST_PAD_PROBE_OK;

    GstCaps* new_caps = gst_caps_copy(caps);
    GstStructure* s = gst_caps_get_structure(new_caps, 0);
    if (!s) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }

    const char* media = gst_structure_get_name(s);
    if (!media || std::strcmp(media, "video/x-h264") != 0) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }

    bool changed = false;
    if (!h264_caps_fixup_apply(pad, s, ctx, &changed, nullptr, nullptr)) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }

    if (!changed) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }

    GstQuery* new_query = gst_query_new_accept_caps(new_caps);
    gboolean ok = gst_pad_peer_query(pad, new_query);
    gboolean result = FALSE;
    if (ok) {
      gst_query_parse_accept_caps_result(new_query, &result);
    }
    gst_query_set_accept_caps_result(query, result);
    gst_query_unref(new_query);
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_HANDLED;
  }

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) == 0)
    return GST_PAD_PROBE_OK;

  GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
  if (!ev || GST_EVENT_TYPE(ev) != GST_EVENT_CAPS)
    return GST_PAD_PROBE_OK;

  GstCaps* caps = nullptr;
  gst_event_parse_caps(ev, &caps);
  if (!caps || gst_caps_get_size(caps) < 1)
    return GST_PAD_PROBE_OK;

  GstCaps* new_caps = gst_caps_copy(caps);
  GstStructure* s = gst_caps_get_structure(new_caps, 0);
  if (!s) {
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_OK;
  }

  const char* media = gst_structure_get_name(s);
  if (!media || std::strcmp(media, "video/x-h264") != 0) {
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_OK;
  }

  bool changed = false;
  int log_fps = 0;
  const char* log_source = nullptr;
  H264FallbackFields fallbacks;
  if (!h264_caps_fixup_apply(pad, s, ctx, &changed, &log_fps, &log_source, &fallbacks)) {
    gst_caps_unref(new_caps);
    gst_event_unref(ev);
    return GST_PAD_PROBE_DROP;
  }
  ctx->width_is_fallback.store(fallbacks.width);
  ctx->height_is_fallback.store(fallbacks.height);
  ctx->fps_is_fallback.store(fallbacks.fps);

  if (!changed) {
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_OK;
  }

  if (!ctx->logged) {
    int log_width = 0;
    int log_height = 0;
    gst_structure_get_int(s, "width", &log_width);
    gst_structure_get_int(s, "height", &log_height);
    std::fprintf(stderr, "[rtsp] %s: H264 caps missing fields; applying %dx%d@%d (%s)\n",
                 ctx->element_name.c_str(), log_width, log_height, log_fps, log_source);
    ctx->logged = true;
  }

  GstEvent* new_ev = gst_event_new_caps(new_caps);
  gst_caps_unref(new_caps);
  gst_event_unref(ev);
  GST_PAD_PROBE_INFO_DATA(info) = new_ev;
  return GST_PAD_PROBE_OK;
}

static int rendered_node_index(size_t local_index, const std::vector<int>* node_indices) {
  if (!node_indices || local_index >= node_indices->size()) {
    return static_cast<int>(local_index);
  }
  return (*node_indices)[local_index];
}

static std::string find_rtsp_input_name_for_fixup(const std::vector<std::shared_ptr<Node>>& nodes,
                                                  size_t fixup_index,
                                                  const NameTransform& name_transform,
                                                  const std::vector<int>* node_indices = nullptr) {
  if (fixup_index == 0)
    return {};
  for (size_t i = fixup_index; i-- > 0;) {
    const auto* rtsp = dynamic_cast<const RTSPInput*>(nodes[i].get());
    if (!rtsp)
      continue;
    const int rendered_index = rendered_node_index(i, node_indices);
    const auto names = rendered_element_names(*nodes[i], rendered_index, name_transform);
    if (!names.empty())
      return names[0];
  }
  return {};
}

static std::string
find_h264_capsfilter_name_for_fixup(const std::vector<std::shared_ptr<Node>>& nodes,
                                    size_t fixup_index, const NameTransform& name_transform,
                                    const std::vector<int>* node_indices = nullptr) {
  if (fixup_index == 0)
    return {};
  for (size_t i = fixup_index; i-- > 0;) {
    if (nodes[i]->kind() != "H264Depacketize")
      continue;
    const int rendered_index = rendered_node_index(i, node_indices);
    const auto names = rendered_element_names(*nodes[i], rendered_index, name_transform);
    if (!names.empty())
      return names.back();
  }
  return {};
}

static int find_rtp_jpeg_payload_type_for_fixup(const std::vector<std::shared_ptr<Node>>& nodes,
                                                size_t fixup_index) {
  if (fixup_index == 0)
    return -1;
  for (size_t i = fixup_index; i-- > 0;) {
    const auto* depay = dynamic_cast<const RTPJpegDepacketize*>(nodes[i].get());
    if (depay)
      return depay->payload_type();
  }
  return -1;
}

static int find_h264_payload_type_for_fixup(const std::vector<std::shared_ptr<Node>>& nodes,
                                            size_t fixup_index) {
  for (size_t i = fixup_index; i-- > 0;) {
    if (const auto* depay = dynamic_cast<const H264Depacketize*>(nodes[i].get()))
      return depay->payload_type();
  }
  return -1;
}

static H264CapsFixupCtxRef make_h264_caps_fixup_ctx(GstElement* pipeline, const H264CapsFixup& fix,
                                                    const std::string& element_name,
                                                    const std::string& rtsp_element_name,
                                                    int rtp_payload_type) {
  auto ctx = std::make_shared<H264CapsFixupCtx>();
  ctx->element_name = element_name;
  ctx->rtp_payload_type = rtp_payload_type;
  ctx->fallback_fps = fix.fallback_fps();
  ctx->fallback_width = fix.fallback_width();
  ctx->fallback_height = fix.fallback_height();
  ctx->rtsp_element_name = rtsp_element_name;
  if (!ctx->rtsp_element_name.empty()) {
    GstElement* rtspsrc = gst_bin_get_by_name(GST_BIN(pipeline), ctx->rtsp_element_name.c_str());
    if (rtspsrc) {
      g_signal_connect_data(
          rtspsrc, "on-sdp", G_CALLBACK(h264_caps_fixup_on_sdp), new H264CapsFixupCtxRef(ctx),
          [](gpointer p, GClosure*) { delete static_cast<H264CapsFixupCtxRef*>(p); },
          GConnectFlags(0));
      gst_object_unref(rtspsrc);
    }
  }
  return ctx;
}

static void encoded_caps_fixup_on_sdp(GstElement* /*src*/, GstSDPMessage* sdp, gpointer user_data) {
  auto* ctx = user_data ? static_cast<EncodedCapsFixupCtxRef*>(user_data)->get() : nullptr;
  if (!ctx || !sdp)
    return;

  const int fps = !ctx->rtp_encoding_name.empty()
                      ? parse_sdp_fps_for_rtp_payload(sdp, ctx->rtp_payload_type,
                                                      ctx->rtp_encoding_name.c_str())
                      : parse_sdp_fps(sdp);
  if (fps <= 0)
    return;
  int expected = 0;
  ctx->sdp_fps.compare_exchange_strong(expected, fps);
}

struct RtspDebugCtx {
  std::string element_name;
  std::atomic<bool> stop{false};
  std::thread poller;
  bool poller_started = false;
};

static bool rtsp_stats_debug_enabled() {
  return env_bool("SIMA_RTSP_STATS_DEBUG", false);
}

static int rtsp_stats_worker_poll_ms() {
  return env_int("SIMA_RTSP_STATS_POLL_MS", 0);
}

static GQuark rtsp_debug_quark() {
  static GQuark q = g_quark_from_static_string("sima-rtsp-debug");
  return q;
}

static void stop_rtsp_poller(RtspDebugCtx* ctx) {
  if (!ctx)
    return;
  ctx->stop.store(true, std::memory_order_release);
  if (ctx->poller_started && ctx->poller.joinable()) {
    if (ctx->poller.get_id() == std::this_thread::get_id()) {
      ctx->poller.detach();
    } else {
      ctx->poller.join();
    }
  }
}

static RtspDebugCtx* ensure_rtsp_debug_ctx(GstElement* src, const std::string& name) {
  if (!src)
    return nullptr;
  auto* ctx = static_cast<RtspDebugCtx*>(g_object_get_qdata(G_OBJECT(src), rtsp_debug_quark()));
  if (ctx)
    return ctx;
  ctx = new RtspDebugCtx();
  ctx->element_name = name;
  g_object_set_qdata_full(
      G_OBJECT(src), rtsp_debug_quark(), ctx, +[](gpointer p) {
        auto* ctx = static_cast<RtspDebugCtx*>(p);
        stop_rtsp_poller(ctx);
        delete ctx;
      });
  return ctx;
}

static void rtsp_log_stats(GstElement* src, const RtspDebugCtx* ctx, const char* tag) {
  if (!rtsp_stats_debug_enabled() || !src || !ctx)
    return;
  GstState state = GST_STATE_NULL;
  GstState pending = GST_STATE_VOID_PENDING;
  gst_element_get_state(src, &state, &pending, 0);

  GstStructure* stats = nullptr;
  const GParamSpec* pspec = g_object_class_find_property(G_OBJECT_GET_CLASS(src), "stats");
  if (pspec) {
    g_object_get(src, "stats", &stats, nullptr);
  }
  if (stats) {
    gchar* s = gst_structure_to_string(stats);
    std::fprintf(stderr, "[rtsp] %s name=%s state=%s pending=%s stats=%s\n", tag ? tag : "stats",
                 ctx->element_name.c_str(), gst_element_state_get_name(state),
                 gst_element_state_get_name(pending), s ? s : "<null>");
    g_free(s);
    gst_structure_free(stats);
  } else {
    std::fprintf(stderr, "[rtsp] %s name=%s state=%s pending=%s stats=<none>\n",
                 tag ? tag : "stats", ctx->element_name.c_str(), gst_element_state_get_name(state),
                 gst_element_state_get_name(pending));
  }
}

static void rtsp_timeout_cb(GstElement* src, guint64 timeout, gpointer /*user_data*/) {
  if (!rtsp_stats_debug_enabled())
    return;
  auto* ctx = static_cast<RtspDebugCtx*>(g_object_get_qdata(G_OBJECT(src), rtsp_debug_quark()));
  if (!ctx)
    return;
  std::fprintf(stderr, "[rtsp] timeout name=%s timeout_ns=%" G_GUINT64_FORMAT "\n",
               ctx->element_name.c_str(), timeout);
  rtsp_log_stats(src, ctx, "timeout");
}

static void rtsp_connection_closed_cb(GstElement* src, gpointer /*user_data*/) {
  if (!rtsp_stats_debug_enabled())
    return;
  auto* ctx = static_cast<RtspDebugCtx*>(g_object_get_qdata(G_OBJECT(src), rtsp_debug_quark()));
  if (!ctx)
    return;
  std::fprintf(stderr, "[rtsp] connection-closed name=%s\n", ctx->element_name.c_str());
  rtsp_log_stats(src, ctx, "connection-closed");
}

static bool rtsp_try_connect_signal(GstElement* src, const char* name,
                                    const std::vector<GType>& params, GCallback cb) {
  if (!src || !name || !cb)
    return false;
  const guint id = g_signal_lookup(name, G_OBJECT_TYPE(src));
  if (id == 0)
    return false;
  GSignalQuery query;
  g_signal_query(id, &query);
  if (query.n_params != params.size())
    return false;
  for (guint i = 0; i < query.n_params; ++i) {
    if (query.param_types[i] != params[i])
      return false;
  }
  g_signal_connect(src, name, cb, nullptr);
  return true;
}

static void maybe_start_rtsp_stats_poller(GstElement* src, RtspDebugCtx* ctx) {
  if (!src || !ctx)
    return;
  const int worker_poll_ms = rtsp_stats_worker_poll_ms();
  if (worker_poll_ms <= 0)
    return;
  if (ctx->poller_started)
    return;
  const GParamSpec* pspec = g_object_class_find_property(G_OBJECT_GET_CLASS(src), "stats");
  if (!pspec)
    return;
  ctx->poller_started = true;
  ctx->stop.store(false, std::memory_order_release);
  GstElement* src_ref = GST_ELEMENT(gst_object_ref(src));
  ctx->poller = std::thread([src_ref, ctx, worker_poll_ms]() {
    while (!ctx->stop.load(std::memory_order_acquire)) {
      rtsp_log_stats(src_ref, ctx, "poll");
      const int step = std::max(1, worker_poll_ms);
      for (int waited = 0; waited < step; waited += 50) {
        if (ctx->stop.load(std::memory_order_acquire))
          break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    }
    gst_object_unref(src_ref);
  });
}

static void rtsp_pad_added(GstElement* src, GstPad* pad, gpointer /*user_data*/) {
  if (!rtsp_stats_debug_enabled())
    return;
  auto* ctx = static_cast<RtspDebugCtx*>(g_object_get_qdata(G_OBJECT(src), rtsp_debug_quark()));
  if (!ctx)
    return;
  const char* pad_name = gst_pad_get_name(pad);
  GstCaps* caps = gst_pad_get_current_caps(pad);
  if (!caps)
    caps = gst_pad_query_caps(pad, nullptr);
  gchar* caps_str = caps ? gst_caps_to_string(caps) : nullptr;
  std::fprintf(stderr, "[rtsp] pad-added name=%s pad=%s caps=%s\n", ctx->element_name.c_str(),
               pad_name ? pad_name : "<null>", caps_str ? caps_str : "<none>");
  if (caps)
    gst_caps_unref(caps);
  g_free(caps_str);
  rtsp_log_stats(src, ctx, "pad-added");
  maybe_start_rtsp_stats_poller(src, ctx);
}

static void rtsp_pad_removed(GstElement* src, GstPad* pad, gpointer /*user_data*/) {
  if (!rtsp_stats_debug_enabled())
    return;
  auto* ctx = static_cast<RtspDebugCtx*>(g_object_get_qdata(G_OBJECT(src), rtsp_debug_quark()));
  if (!ctx)
    return;
  const char* pad_name = gst_pad_get_name(pad);
  std::fprintf(stderr, "[rtsp] pad-removed name=%s pad=%s\n", ctx->element_name.c_str(),
               pad_name ? pad_name : "<null>");
  rtsp_log_stats(src, ctx, "pad-removed");
}

struct RtspVideoFilter {
  const char* codec;
  int payload;
};

static std::optional<RtspVideoFilter> rtsp_video_filter(const Node* node) {
  if (auto* h264 = dynamic_cast<const H264Depacketize*>(node))
    return RtspVideoFilter{"H264", h264->payload_type()};
  if (auto* h265 = dynamic_cast<const H265Depacketize*>(node))
    return RtspVideoFilter{"H265", h265->payload_type()};
  if (auto* jpeg = dynamic_cast<const RTPJpegDepacketize*>(node))
    return RtspVideoFilter{"JPEG", jpeg->payload_type()};
  return std::nullopt;
}

static void check_rtsp_video_sdp(GstElement* src, GstSDPMessage* sdp, gpointer data) {
  const auto& requested = *static_cast<const RtspVideoFilter*>(data);
  std::string offered;
  for (guint i = 0; i < gst_sdp_message_medias_len(sdp); ++i) {
    const auto* media = gst_sdp_message_get_media(sdp, i);
    const char* media_type = gst_sdp_media_get_media(media);
    if (!media_type || g_ascii_strcasecmp(media_type, "video") != 0)
      continue;
    if (gst_sdp_media_formats_len(media) == 0)
      return;
    for (guint j = 0; j < gst_sdp_media_formats_len(media); ++j) {
      const char* format = gst_sdp_media_get_format(media, j);
      guint64 payload;
      if (!format || !g_ascii_string_to_unsigned(format, 10, 0, 127, &payload, nullptr))
        return;
      g_autoptr(GstCaps) caps = gst_sdp_media_get_caps_from_media(media, static_cast<int>(payload));
      if (!caps || !gst_caps_get_size(caps))
        return;
      const GstStructure* offer = gst_caps_get_structure(caps, 0);
      // RTPJpegDepacketize(26) selects static JPEG by payload and clock rate alone.
      int clock_rate;
      if (payload == GST_RTP_PAYLOAD_JPEG && requested.payload == GST_RTP_PAYLOAD_JPEG &&
          g_str_equal(requested.codec, "JPEG") &&
          gst_structure_get_int(offer, "clock-rate", &clock_rate) && clock_rate == 90000)
        return;
      const char* codec = gst_structure_get_string(offer, "encoding-name");
      if (!codec && payload < 96) {
        const auto* info = gst_rtp_payload_info_for_pt(static_cast<guint8>(payload));
        if (info && g_strcmp0(info->media, "video") == 0)
          codec = info->encoding_name;
      }
      if (!codec || !*codec)
        return;
      if (g_ascii_strcasecmp(codec, requested.codec) == 0 &&
          (requested.payload <= 0 || static_cast<int>(payload) == requested.payload))
        return;
      if (!offered.empty())
        offered += ", ";
      offered += std::string(codec) + " payload_type=" + format;
    }
  }
  if (offered.empty())
    offered = "no video streams";
  const auto want = std::string(requested.codec) + " payload_type=" +
                    (requested.payload > 0 ? std::to_string(requested.payload) : "any");
  GST_ELEMENT_ERROR_WITH_DETAILS(
      src, CORE, NEGOTIATION, ("No matching RTSP video stream"), (nullptr),
      ("neat-diagnostic-id", G_TYPE_STRING, "rtsp.video_caps_mismatch", "requested", G_TYPE_STRING,
       want.c_str(), "offered", G_TYPE_STRING, offered.c_str(), nullptr));
}

static void attach_rtsp_diagnostics(GstElement* pipeline,
                                    const std::vector<std::shared_ptr<Node>>& nodes,
                                    const NameTransform& name_transform,
                                    const std::vector<int>* node_indices = nullptr) {
  if (!pipeline)
    return;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto* rtsp = dynamic_cast<const RTSPInput*>(nodes[i].get());
    if (!rtsp)
      continue;
    const int rendered_index = rendered_node_index(i, node_indices);
    const auto names = rendered_element_names(*nodes[i], rendered_index, name_transform);
    if (names.empty())
      continue;
    std::size_t downstream = i + 1;
    while (downstream < nodes.size() && nodes[downstream] && nodes[downstream]->kind() == "Queue")
      ++downstream;
    auto filter =
        downstream < nodes.size() ? rtsp_video_filter(nodes[downstream].get()) : std::nullopt;
    if (filter && filter->payload > 127)
      session_build_throw_session_error_simple(
          error_codes::kOptionOutOfRange,
          "RTSP payload_type " + std::to_string(filter->payload) + " exceeds 127.", {}, {});
    if (!filter && !rtsp_stats_debug_enabled())
      continue;
    GstElement* rtspsrc = gst_bin_get_by_name(GST_BIN(pipeline), names[0].c_str());
    if (!rtspsrc)
      continue;
    if (filter) {
      g_signal_connect_data(
          rtspsrc, "on-sdp", G_CALLBACK(check_rtsp_video_sdp), new RtspVideoFilter(*filter),
          [](gpointer p, GClosure*) { delete static_cast<RtspVideoFilter*>(p); }, GConnectFlags(0));
    }
    if (!rtsp_stats_debug_enabled()) {
      gst_object_unref(rtspsrc);
      continue;
    }
    RtspDebugCtx* ctx = ensure_rtsp_debug_ctx(rtspsrc, names[0]);
    (void)ctx;
    g_signal_connect(rtspsrc, "pad-added", G_CALLBACK(rtsp_pad_added), nullptr);
    g_signal_connect(rtspsrc, "pad-removed", G_CALLBACK(rtsp_pad_removed), nullptr);
    rtsp_try_connect_signal(rtspsrc, "timeout", {G_TYPE_UINT64}, G_CALLBACK(rtsp_timeout_cb));
    rtsp_try_connect_signal(rtspsrc, "connection-closed", {},
                            G_CALLBACK(rtsp_connection_closed_cb));
    rtsp_log_stats(rtspsrc, ctx, "attach");
    maybe_start_rtsp_stats_poller(rtspsrc, ctx);
    gst_object_unref(rtspsrc);
  }
}

static void add_h264_caps_fixup_probe(GstPad* pad, unsigned types, const H264CapsFixupCtxRef& ctx) {
  gst_pad_add_probe(
      pad, static_cast<GstPadProbeType>(types), h264_caps_fixup_cb, new H264CapsFixupCtxRef(ctx),
      +[](gpointer p) { delete static_cast<H264CapsFixupCtxRef*>(p); });
}

static void attach_h264_caps_fixups(GstElement* pipeline,
                                    const std::vector<std::shared_ptr<Node>>& nodes,
                                    const NameTransform& name_transform,
                                    const std::vector<int>* node_indices = nullptr) {
  if (!pipeline)
    return;

  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto* fix = dynamic_cast<const H264CapsFixup*>(nodes[i].get());
    if (!fix)
      continue;

    const int rendered_index = rendered_node_index(i, node_indices);
    const auto names = rendered_element_names(*nodes[i], rendered_index, name_transform);
    if (names.empty())
      continue;

    GstElement* elem = gst_bin_get_by_name(GST_BIN(pipeline), names[0].c_str());
    if (!elem)
      continue;

    GstPad* sink = gst_element_get_static_pad(elem, "sink");
    GstPad* src = gst_element_get_static_pad(elem, "src");
    if (!sink || !src) {
      if (sink)
        gst_object_unref(sink);
      if (src)
        gst_object_unref(src);
      gst_object_unref(elem);
      continue;
    }

    const std::string rtsp_name =
        find_rtsp_input_name_for_fixup(nodes, i, name_transform, node_indices);
    const int payload_type = find_h264_payload_type_for_fixup(nodes, i);
    const H264CapsFixupCtxRef ctx =
        make_h264_caps_fixup_ctx(pipeline, *fix, names[0], rtsp_name, payload_type);
    // As for EncodedCapsFixup: CAPS is repaired before the src pad stores it.
    add_h264_caps_fixup_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, ctx);
    add_h264_caps_fixup_probe(src, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM | GST_PAD_PROBE_TYPE_BUFFER,
                              ctx);

    gst_object_unref(sink);
    gst_object_unref(src);
    gst_object_unref(elem);

    const std::string upstream_caps =
        find_h264_capsfilter_name_for_fixup(nodes, i, name_transform, node_indices);
    if (upstream_caps.empty() || upstream_caps == names[0])
      continue;

    GstElement* upstream_elem = gst_bin_get_by_name(GST_BIN(pipeline), upstream_caps.c_str());
    if (!upstream_elem)
      continue;

    GstPad* upstream_src = gst_element_get_static_pad(upstream_elem, "src");
    if (!upstream_src) {
      gst_object_unref(upstream_elem);
      continue;
    }

    add_h264_caps_fixup_probe(
        upstream_src, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM | GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM,
        make_h264_caps_fixup_ctx(pipeline, *fix, upstream_caps, rtsp_name, payload_type));

    gst_object_unref(upstream_src);
    gst_object_unref(upstream_elem);
  }
}

// Pure: also called for ACCEPT_CAPS queries, which are not serialized with CAPS events.
static bool encoded_caps_fixup_apply(GstStructure* s, const EncodedCapsFixupCtx* ctx,
                                     bool* out_changed, bool* out_missing) {
  if (!s || !ctx)
    return false;
  const char* media = gst_structure_get_name(s);
  if (!media || ctx->media_type != media)
    return true;

  bool changed = false;
  int num = 0;
  int den = 0;
  const bool has_fps = gst_structure_get_fraction(s, "framerate", &num, &den) && num > 0 && den > 0;
  if (!has_fps) {
    const int sdp_fps = ctx->sdp_fps.load();
    const int fps = (sdp_fps > 0) ? sdp_fps : ctx->fallback_fps;
    if (fps > 0) {
      gst_structure_set(s, "framerate", GST_TYPE_FRACTION, fps, 1, nullptr);
      changed = true;
    } else if (out_missing) {
      *out_missing = true;
    }
  }

  if (out_changed)
    *out_changed = changed;
  return true;
}

static bool encoded_caps_fixup_apply_caps(GstCaps* caps, const EncodedCapsFixupCtx* ctx,
                                          bool* out_changed, bool* out_missing = nullptr) {
  if (!caps || !ctx)
    return false;
  bool changed = false;
  const guint n = gst_caps_get_size(caps);
  for (guint i = 0; i < n; ++i) {
    GstStructure* s = gst_caps_get_structure(caps, i);
    bool structure_changed = false;
    if (!encoded_caps_fixup_apply(s, ctx, &structure_changed, out_missing)) {
      return false;
    }
    changed = changed || structure_changed;
  }
  if (out_changed)
    *out_changed = changed;
  return true;
}

static void encoded_caps_fixup_log_missing_once(EncodedCapsFixupCtx* ctx) {
  if (ctx->missing_logged)
    return;
  std::fprintf(stderr,
               "[caps] %s: %s missing/invalid framerate; no fallback or RTSP SDP "
               "framerate available. Set an explicit FPS fallback, e.g. "
               "RtspEncodedInput/RtspDecodedInput/HttpMjpegDecodedInput/VideoInputGroup "
               "source_fps\n",
               ctx->element_name.c_str(), ctx->media_type.c_str());
  ctx->missing_logged = true;
}

static int encoded_caps_fixup_applied_fps(const EncodedCapsFixupCtx* ctx) {
  if (!ctx)
    return -1;
  const int sdp_fps = ctx->sdp_fps.load();
  if (sdp_fps > 0)
    return sdp_fps;
  return ctx->fallback_fps;
}

static void encoded_caps_fixup_log_once(EncodedCapsFixupCtx* ctx) {
  const int fps = encoded_caps_fixup_applied_fps(ctx);
  if (!ctx || ctx->logged || fps <= 0)
    return;
  std::fprintf(stderr, "[caps] %s: %s missing/invalid framerate; applying %d/1\n",
               ctx->element_name.c_str(), ctx->media_type.c_str(), fps);
  ctx->logged = true;
}

static GstPadProbeReturn repair_http_mjpeg_pts(GstPadProbeInfo* info, EncodedCapsFixupCtx& ctx) {
  GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  const GstClockTime pts = GST_BUFFER_PTS(buffer);
  const bool have_pts = GST_CLOCK_TIME_IS_VALID(pts);
  const bool have_last_pts = GST_CLOCK_TIME_IS_VALID(ctx.last_pts);
  if (have_pts && (!have_last_pts || pts > ctx.last_pts)) {
    ctx.last_pts = pts;
    return GST_PAD_PROBE_OK;
  }

  // Use the frame interval for unstamped JPEGs. A smaller step for a known PTS
  // that falls behind lets the next HTTP read restore the source timing.
  const GstClockTime step =
      have_pts ? std::min<GstClockTime>(ctx.frame_interval, GST_MSECOND) : ctx.frame_interval;
  const GstClockTime repaired_pts = have_last_pts ? ctx.last_pts + step : 0;
  buffer = gst_buffer_make_writable(buffer);
  GST_PAD_PROBE_INFO_DATA(info) = buffer;
  if (!buffer)
    return GST_PAD_PROBE_DROP;
  GST_BUFFER_PTS(buffer) = repaired_pts;
  ctx.last_pts = repaired_pts;
  return GST_PAD_PROBE_OK;
}

static bool http_mjpeg_timestamping_enabled(const std::vector<std::shared_ptr<Node>>& nodes,
                                            size_t fixup_index) {
  bool saw_multipart_demux = false;
  for (size_t i = fixup_index; i-- > 0;) {
    if (const auto* source = dynamic_cast<const HttpSource*>(nodes[i].get()))
      return saw_multipart_demux && source->options().do_timestamp;
    if (nodes[i]->input_role() != InputRole::None)
      break;
    if (dynamic_cast<const MultipartJpegDemux*>(nodes[i].get()))
      saw_multipart_demux = true;
  }
  return false;
}

static GstPadProbeReturn encoded_caps_fixup_cb(GstPad* pad, GstPadProbeInfo* info,
                                               gpointer user_data) {
  auto* ctx = user_data ? static_cast<EncodedCapsFixupCtxRef*>(user_data)->get() : nullptr;
  if (!ctx)
    return GST_PAD_PROBE_OK;

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_BUFFER) != 0)
    return repair_http_mjpeg_pts(info, *ctx);

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM) != 0) {
    GstQuery* query = GST_PAD_PROBE_INFO_QUERY(info);
    if (!query || GST_QUERY_TYPE(query) != GST_QUERY_ACCEPT_CAPS) {
      return GST_PAD_PROBE_OK;
    }

    GstCaps* caps = nullptr;
    gst_query_parse_accept_caps(query, &caps);
    if (!caps || gst_caps_get_size(caps) < 1)
      return GST_PAD_PROBE_OK;

    GstCaps* new_caps = gst_caps_copy(caps);
    bool changed = false;
    if (!encoded_caps_fixup_apply_caps(new_caps, ctx, &changed)) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }
    if (!changed) {
      gst_caps_unref(new_caps);
      return GST_PAD_PROBE_OK;
    }

    GstQuery* new_query = gst_query_new_accept_caps(new_caps);
    gboolean ok = gst_pad_peer_query(pad, new_query);
    gboolean result = FALSE;
    if (ok) {
      gst_query_parse_accept_caps_result(new_query, &result);
    }
    gst_query_set_accept_caps_result(query, result);
    gst_query_unref(new_query);
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_HANDLED;
  }

  if ((GST_PAD_PROBE_INFO_TYPE(info) & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) == 0)
    return GST_PAD_PROBE_OK;

  GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info);
  if (ev && GST_EVENT_TYPE(ev) == GST_EVENT_SEGMENT)
    ctx->last_pts = GST_CLOCK_TIME_NONE;
  if (!ev || GST_EVENT_TYPE(ev) != GST_EVENT_CAPS)
    return GST_PAD_PROBE_OK;

  GstCaps* caps = nullptr;
  gst_event_parse_caps(ev, &caps);
  if (!caps || gst_caps_get_size(caps) < 1)
    return GST_PAD_PROBE_OK;

  GstCaps* new_caps = gst_caps_copy(caps);
  bool changed = false;
  bool missing = false;
  if (!encoded_caps_fixup_apply_caps(new_caps, ctx, &changed, &missing)) {
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_OK;
  }
  if (missing)
    encoded_caps_fixup_log_missing_once(ctx);
  if (!changed) {
    gst_caps_unref(new_caps);
    return GST_PAD_PROBE_OK;
  }

  encoded_caps_fixup_log_once(ctx);
  GstEvent* new_ev = gst_event_new_caps(new_caps);
  gst_caps_unref(new_caps);
  gst_event_unref(ev);
  GST_PAD_PROBE_INFO_DATA(info) = new_ev;
  return GST_PAD_PROBE_OK;
}

static void attach_encoded_caps_fixups(GstElement* pipeline,
                                       const std::vector<std::shared_ptr<Node>>& nodes,
                                       const NameTransform& name_transform,
                                       const std::vector<int>* node_indices = nullptr) {
  if (!pipeline)
    return;

  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto* fix = dynamic_cast<const EncodedCapsFixup*>(nodes[i].get());
    if (!fix)
      continue;

    const int rendered_index = rendered_node_index(i, node_indices);
    const auto names = rendered_element_names(*nodes[i], rendered_index, name_transform);
    if (names.empty())
      continue;

    GstElement* elem = gst_bin_get_by_name(GST_BIN(pipeline), names[0].c_str());
    if (!elem)
      continue;

    GstPad* sink = gst_element_get_static_pad(elem, "sink");
    GstPad* src = gst_element_get_static_pad(elem, "src");
    if (!sink || !src) {
      if (sink)
        gst_object_unref(sink);
      if (src)
        gst_object_unref(src);
      gst_object_unref(elem);
      continue;
    }

    auto ctx = std::make_shared<EncodedCapsFixupCtx>();
    ctx->element_name = names[0];
    ctx->media_type = fix->options().media_type;
    ctx->fallback_fps = fix->options().fallback_fps;
    ctx->use_rtsp_sdp_fps = fix->options().use_rtsp_sdp_fps;
    unsigned probe_types = GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM;
    if (ctx->media_type == "image/jpeg" && ctx->fallback_fps > 0 && !ctx->use_rtsp_sdp_fps &&
        http_mjpeg_timestamping_enabled(nodes, i)) {
      ctx->frame_interval = std::max<GstClockTime>(GST_SECOND / ctx->fallback_fps, 1);
      probe_types |= GST_PAD_PROBE_TYPE_BUFFER;
    }
    if (ctx->use_rtsp_sdp_fps) {
      ctx->rtsp_element_name =
          find_rtsp_input_name_for_fixup(nodes, i, name_transform, node_indices);
    }
    if (ctx->use_rtsp_sdp_fps && ctx->media_type == "image/jpeg") {
      ctx->rtp_payload_type = find_rtp_jpeg_payload_type_for_fixup(nodes, i);
      ctx->rtp_encoding_name = "JPEG";
    }
    if (!ctx->rtsp_element_name.empty()) {
      GstElement* rtspsrc = gst_bin_get_by_name(GST_BIN(pipeline), ctx->rtsp_element_name.c_str());
      if (rtspsrc) {
        // The source can outlive the fixup element, so the handler keeps its own reference.
        g_signal_connect_data(
            rtspsrc, "on-sdp", G_CALLBACK(encoded_caps_fixup_on_sdp),
            new EncodedCapsFixupCtxRef(ctx),
            [](gpointer p, GClosure*) { delete static_cast<EncodedCapsFixupCtxRef*>(p); },
            GConnectFlags(0));
        gst_object_unref(rtspsrc);
      }
    }
    const auto add_probe = [&ctx](GstPad* pad, unsigned types) {
      gst_pad_add_probe(
          pad, static_cast<GstPadProbeType>(types), encoded_caps_fixup_cb,
          new EncodedCapsFixupCtxRef(ctx),
          +[](gpointer p) { delete static_cast<EncodedCapsFixupCtxRef*>(p); });
    };
    // CAPS is repaired on the sink pad, before the src pad stores it: the src pad then holds
    // the repaired caps, and the event is pushed downstream once.
    add_probe(sink, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM);
    add_probe(src, probe_types);

    gst_object_unref(sink);
    gst_object_unref(src);
    gst_object_unref(elem);
  }
}

// =====================================================================================
// Bus/meta plumbing + improved error diagnostics (parse_error + DOT dumps)
// =====================================================================================

} // namespace

void session_build_prepare_stage_contracts(BuildResult& build, const char* where) {
  prepare_stage_contracts(build, where);
}

GstElement* session_build_parse_pipeline_or_throw(const BuildResult& build, const char* where) {
  return parse_pipeline_or_throw(build, where);
}

void session_build_validate_explicit_launch_names_or_throw(
    std::string_view pipeline, const char* where, std::span<const LaunchNameOrigin> origins) {
  const std::string owned_pipeline(pipeline);
  const auto analysis = gst::launch::analyze(owned_pipeline);
  (void)validate_explicit_bindings_or_throw(analysis, owned_pipeline, where, nullptr, origins);
  if (!analysis.complete) {
    session_build_throw_session_error_simple(
        error_codes::kPipelineShape,
        std::string(where ? where : "Graph") +
            ": explicit GStreamer name bindings could not be analyzed safely.\nPipeline:\n" +
            owned_pipeline,
        "Fix malformed quoting/escaping or use supported gst-launch assignment syntax.",
        owned_pipeline);
  }
}

void session_build_attach_rtsp_diagnostics(GstElement* pipeline,
                                           const std::vector<std::shared_ptr<Node>>& nodes,
                                           const NameTransform& name_transform,
                                           const std::vector<int>* node_indices) {
  attach_rtsp_diagnostics(pipeline, nodes, name_transform, node_indices);
}

void session_build_attach_h264_caps_fixups(GstElement* pipeline,
                                           const std::vector<std::shared_ptr<Node>>& nodes,
                                           const NameTransform& name_transform,
                                           const std::vector<int>* node_indices) {
  attach_h264_caps_fixups(pipeline, nodes, name_transform, node_indices);
}

void session_build_attach_encoded_caps_fixups(GstElement* pipeline,
                                              const std::vector<std::shared_ptr<Node>>& nodes,
                                              const NameTransform& name_transform,
                                              const std::vector<int>* node_indices) {
  attach_encoded_caps_fixups(pipeline, nodes, name_transform, node_indices);
}

void internal::throw_if_device_preparation_error(const simaai::scheduler::client::Error& failure,
                                                 const char* where,
                                                 const std::string& pipeline_string) {
  const auto diagnostic = kernel_preparation_diagnostic(failure, where);
  const auto& code = diagnostic.error_code;
  const bool request_is_wrong = code == error_codes::kKernelRequest ||
                                code == error_codes::kKernelBinding ||
                                (code == error_codes::kKernelUnsupported &&
                                 diagnostic.diagnostic_id != "neatkernelrunner.firmware_mismatch");
  if (!request_is_wrong)
    throw_kernel_preparation_diagnostic(diagnostic, pipeline_string);
}

namespace session_test {

int parse_sdp_fps_for_rtp_payload_for_test(const char* sdp_text, int payload_type,
                                           const char* encoding_name) {
  if (!sdp_text)
    return 0;

  GstSDPMessage* sdp = nullptr;
  if (gst_sdp_message_new(&sdp) != GST_SDP_OK || !sdp)
    return 0;

  const auto* data = reinterpret_cast<const guint8*>(sdp_text);
  const GstSDPResult result =
      gst_sdp_message_parse_buffer(data, static_cast<guint>(std::strlen(sdp_text)), sdp);
  const int fps =
      (result == GST_SDP_OK) ? parse_sdp_fps_for_rtp_payload(sdp, payload_type, encoding_name) : 0;
  gst_sdp_message_free(sdp);
  return fps;
}

} // namespace session_test

} // namespace simaai::neat
