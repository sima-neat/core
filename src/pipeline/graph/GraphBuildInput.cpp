#include "nodes/sima/internal/ImageTransformPolicy.h"
/**
 * @file SessionBuildInput.cpp
 * @brief Graph input-mode build/run methods.
 */

#include "GraphDetail.h"
#include "pipeline/internal/sima/SchedulerStageIntegration.h"
#include "internal/GraphBuildInternal.h"
#include "internal/GraphBuildDecoderQueue.h"
#include "pipeline/internal/RtpJpegEndMarker.h"
#include "pipeline/internal/UxLogging.h"

#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "neat/runtime.h"

#include "builder/InputContractConfigurable.h"
#include "builder/internal/InputSpecSpecialization.h"
#include "builder/OutputSpec.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/sima/Preproc.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/FormatSpec.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/BuildTiming.h"
#include "pipeline/internal/GstDataAdapter.h"
#include "pipeline/internal/contract/ContractApply.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/InputSpecCapabilities.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/internal/PublicInputContract.h"
#include "pipeline/internal/SelectedStageBoundary.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/SegmentBuildPlan.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/SyncBuild.h"
#include "pipeline/internal/TerminalOutputContractQuery.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/RunCore.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include <gst/app/gstappsrc.h>

namespace simaai::neat::graph {
InputOptions input_opts_from_spec(const OutputSpec& spec, bool complete);
} // namespace simaai::neat::graph

namespace simaai::neat {

namespace {

// A build that records its segment's plan and stops there (session_build_segment_plan): where the
// plan goes, on this thread; null for every other build.
thread_local std::shared_ptr<const pipeline_internal::SegmentBuildPlan>* t_segment_plan = nullptr;

// Ends such a build once its plan is recorded, before anything is parsed, started or opened.
struct SegmentPlanRecorded final : std::exception {
  const char* what() const noexcept override {
    return "the pipeline segment's plan is recorded";
  }
};

bool run_options_equal_for_cache_local(const RunOptions& a, const RunOptions& b);
std::string dtype_token_from_tensor(const Tensor& tensor);
std::string layout_token_from_tensor(const Tensor& tensor);
std::string layout_token_from_value(TensorLayout layout);

int max_num_buffers_in_pipeline_local(const std::string& pipeline) {
  const std::string key = "num-buffers=";
  int max_val = 0;
  int min_val = 0;
  size_t pos = 0;
  while ((pos = pipeline.find(key, pos)) != std::string::npos) {
    pos += key.size();
    int value = 0;
    bool found = false;
    while (pos < pipeline.size() && std::isdigit(static_cast<unsigned char>(pipeline[pos]))) {
      found = true;
      value = value * 10 + (pipeline[pos] - '0');
      ++pos;
    }
    if (found) {
      max_val = std::max(max_val, value);
      if (value > 0 && (min_val == 0 || value < min_val)) {
        min_val = value;
      }
    }
  }
  if (min_val == 1) {
    return 1;
  }
  return max_val;
}

const char* run_mode_name(RunMode mode) {
  return (mode == RunMode::Sync) ? "Sync" : "Async";
}

const Input* first_input_node(const std::vector<std::shared_ptr<Node>>& nodes) {
  for (const auto& node : nodes) {
    if (!node) {
      continue;
    }
    return dynamic_cast<const Input*>(node.get());
  }
  return nullptr;
}

template <typename View>
InputOptions linear_seed_input_options(const View& view, const Input& input) {
  const auto source = std::find_if(view.vertices.begin(), view.vertices.end(),
                                   [&input](const auto& node) { return node.get() == &input; });
  return pipeline_internal::normalize_shape_bounds(pipeline_internal::public_input_options(
      view, static_cast<std::size_t>(source - view.vertices.begin())));
}

struct SessionBuildInputDebugFlags {
  bool build_mode_debug = env_bool("SIMA_BUILD_MODE_DEBUG", false);
  bool inputstream_debug = env_bool("SIMA_INPUTSTREAM_DEBUG", false);
  bool inputstream_warn = env_bool("SIMA_INPUTSTREAM_WARN", false);
  bool pipeline_state_debug = env_bool("SIMA_PIPELINE_STATE_DEBUG", false);
  bool preproc_debug_config = env_bool("SIMA_PREPROC_DEBUG_CONFIG", false);
  bool gst_enforce_names = env_bool("SIMA_GST_ENFORCE_NAMES", false);
  bool detess_override_debug = env_bool("SIMA_DETESS_OVERRIDE_DEBUG", false) ||
                               env_bool("SIMA_DETESS_DISPATCH_DEBUG", false);
  bool session_sync_cache_debug = env_bool("SIMA_SESSION_SYNC_CACHE_DEBUG", false) ||
                                  env_bool("SIMA_DETESS_DISPATCH_DEBUG", false) ||
                                  env_bool("SIMA_DETESS_LIFECYCLE_DEBUG", false);
};

const SessionBuildInputDebugFlags& session_build_input_debug_flags() {
  static const SessionBuildInputDebugFlags flags;
  return flags;
}

bool build_mode_debug_enabled() {
  return session_build_input_debug_flags().build_mode_debug;
}

bool inputstream_debug_enabled_for_build() {
  return session_build_input_debug_flags().inputstream_debug;
}

bool inputstream_warn_or_debug_enabled_for_build() {
  const auto& flags = session_build_input_debug_flags();
  return flags.inputstream_warn || flags.inputstream_debug;
}

bool pipeline_state_debug_enabled_for_build() {
  return session_build_input_debug_flags().pipeline_state_debug;
}

bool preproc_debug_config_enabled() {
  return session_build_input_debug_flags().preproc_debug_config;
}

bool gst_enforce_names_enabled() {
  return session_build_input_debug_flags().gst_enforce_names;
}

void require_nonempty_images(const std::vector<cv::Mat>& inputs, const char* where) {
  if (inputs.empty()) {
    throw std::runtime_error(std::string(where) + ": empty image list");
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].empty()) {
      throw std::runtime_error(std::string(where) + ": empty image input at index " +
                               std::to_string(i));
    }
  }
}

TensorList tensor_list_from_mats(const std::vector<cv::Mat>& inputs, const InputOptions& opt,
                                 const char* where, pipeline_internal::InputMemoryTarget target) {
  TensorList out;
  out.reserve(inputs.size());
  const InputOptions normalized = pipeline_internal::normalize_shape_bounds(opt);
  for (const auto& input : inputs)
    validate_public_input(input, normalized, InputStreamOptions{}, where);
  for (const auto& input : inputs) {
    out.emplace_back(tensor_from_cv_mat(input, normalized, where, target));
  }
  return out;
}

const runtime::PipelineSegmentPlan&
connected_default_input_segment_or_throw(const runtime::ExecutionGraphPlan& plan,
                                         const char* where) {
  const std::string tag = where ? where : "Graph::build(inputs)";
  if (!plan.default_input.has_value()) {
    throw std::runtime_error(tag +
                             ": graph has no unambiguous default input; build without a seed or "
                             "make the connected graph topology unambiguous");
  }
  const std::size_t segment = plan.default_input->segment;
  if (segment == static_cast<std::size_t>(-1) || segment >= plan.pipeline_segments.size()) {
    throw std::runtime_error(tag + ": graph default input does not resolve to a pipeline segment");
  }
  return plan.pipeline_segments[segment];
}

pipeline_internal::InputRouteProcessorPtr
connected_default_route_processor(const runtime::PipelineSegmentPlan& segment,
                                  pipeline_internal::InputRouteProcessorPtr fallback) {
  if (segment.boundary_hints.has_value() && segment.boundary_hints->input_route_processor) {
    return segment.boundary_hints->input_route_processor;
  }
  return std::move(fallback);
}

TensorList tensor_list_from_mats_for_connected_default(const std::vector<cv::Mat>& inputs,
                                                       const runtime::PipelineSegmentPlan& segment,
                                                       const char* where) {
  if (inputs.empty()) {
    throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                             ": empty image list");
  }
  if (segment.boundary_hints && segment.boundary_hints->input_route_processor) {
    segment.boundary_hints->input_route_processor->validate_images(inputs, where);
  } else {
    for (std::size_t i = 0; i < inputs.size(); ++i)
      validate_public_input(inputs[i], runtime::pipeline_segment_declared_ingress(segment, i),
                            segment.stream_options, where);
  }
  TensorList out;
  out.reserve(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].empty()) {
      throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                               ": empty image input at index " + std::to_string(i));
    }
    const auto ingress =
        runtime::pipeline_segment_ingress_input(segment, i).value_or(runtime::PipelineIngress{});
    out.emplace_back(tensor_from_cv_mat(inputs[i],
                                        pipeline_internal::normalize_shape_bounds(ingress.options),
                                        where, ingress.allocation));
  }
  return out;
}

Sample connected_seed_from_tensors(const runtime::ExecutionGraphPlan& plan,
                                   const TensorList& inputs,
                                   pipeline_internal::InputRouteProcessorPtr fallback_route,
                                   const char* where) {
  if (inputs.empty()) {
    throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                             ": empty tensor list");
  }
  const auto& segment = connected_default_input_segment_or_throw(plan, where);
  if (auto route = connected_default_route_processor(segment, std::move(fallback_route))) {
    return route->seed_tensors(inputs, where);
  }
  if (segment.public_input_contract)
    pipeline_internal::validate_ordered_public_input(*segment.public_input_contract,
                                                     sample_from_tensors(inputs));
  if (auto ingress = runtime::pipeline_segment_ingress_input(segment)) {
    return pipeline_internal::sample_from_tensors_for_input(inputs, ingress->options);
  }
  return sample_from_tensors(inputs);
}

Sample connected_seed_from_images(const runtime::ExecutionGraphPlan& plan,
                                  const std::vector<cv::Mat>& inputs,
                                  pipeline_internal::InputRouteProcessorPtr fallback_route,
                                  const char* where) {
  const auto& segment = connected_default_input_segment_or_throw(plan, where);
  TensorList tensors = tensor_list_from_mats_for_connected_default(inputs, segment, where);
  if (auto route = connected_default_route_processor(segment, std::move(fallback_route))) {
    return route->seed_tensors(tensors, where);
  }
  const auto ingress = runtime::pipeline_segment_ingress_input(segment);
  if ((!ingress ||
       lower_copy(resolve_input_media_type(ingress->options)) != "application/vnd.simaai.tensor") &&
      tensors.size() != 1U) {
    throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                             ": raw-image graph ingress supports exactly one cv::Mat per "
                             "inference item");
  }
  if (ingress) {
    return pipeline_internal::sample_from_tensors_for_input(tensors, ingress->options);
  }
  return sample_from_tensors(tensors);
}

Sample connected_seed_from_samples(const runtime::ExecutionGraphPlan& plan, const Sample& inputs,
                                   pipeline_internal::InputRouteProcessorPtr fallback_route,
                                   const char* where) {
  if (inputs.empty()) {
    throw std::runtime_error(std::string(where ? where : "Graph::build(inputs)") +
                             ": empty sample list");
  }
  const auto& segment = connected_default_input_segment_or_throw(plan, where);
  if (auto route = connected_default_route_processor(segment, std::move(fallback_route))) {
    return route->seed_samples(inputs, where);
  }
  if (segment.public_input_contract)
    pipeline_internal::validate_ordered_public_input(*segment.public_input_contract,
                                                     inputs.front());
  return inputs.front();
}

bool input_options_expect_tensor_media(const InputOptions& opt) {
  return lower_copy(resolve_input_media_type(opt)) == "application/vnd.simaai.tensor";
}

bool detess_override_debug_enabled() {
  return session_build_input_debug_flags().detess_override_debug;
}

bool session_sync_cache_debug_enabled() {
  return session_build_input_debug_flags().session_sync_cache_debug;
}

std::vector<const Tensor*> tensor_payload_from_sample(const Sample& sample) {
  std::vector<const Tensor*> out;
  if (sample_has_tensor_list(sample)) {
    out.reserve(sample.tensors.size());
    for (const auto& tensor : sample.tensors) {
      out.push_back(&tensor);
    }
    return out;
  }
  out.reserve(sample.fields.size());
  for (const auto& field : sample.fields) {
    if (!sample_has_tensor_list(field) || field.tensors.empty()) {
      continue;
    }
    out.push_back(&field.tensors.front());
  }
  return out;
}

const char* run_input_kind_name(RunInputKind kind) {
  switch (kind) {
  case RunInputKind::Mat:
    return "Mat";
  case RunInputKind::Tensor:
    return "Tensor";
  case RunInputKind::Sample:
    return "Sample";
  default:
    return "Unknown";
  }
}

std::string infer_first_effective_downstream_kind(const std::vector<std::shared_ptr<Node>>& nodes) {
  if (nodes.size() <= 1U) {
    return "<none>";
  }
  for (std::size_t i = 1U; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    if (!node) {
      continue;
    }
    const std::string kind = node->kind();
    if (kind == "Cast") {
      continue;
    }
    return kind;
  }
  return "<none>";
}

void maybe_log_build_mode(const char* where, RunMode mode, bool insert_queue2) {
  if (!build_mode_debug_enabled())
    return;
  std::fprintf(stderr, "[DBG] %s mode=%s(%d) async=%d sync=%d insert_queue2=%d\n",
               where ? where : "build", run_mode_name(mode), static_cast<int>(mode),
               static_cast<int>(RunMode::Async), static_cast<int>(RunMode::Sync),
               insert_queue2 ? 1 : 0);
}

bool preset_default_zero_copy(RunPreset preset) {
  switch (preset) {
  case RunPreset::Realtime:
    return true;
  case RunPreset::Balanced:
    return true;
  case RunPreset::Reliable:
    return false;
  }
  return false;
}

int preset_default_worker_poll_ms(RunPreset preset) {
  switch (preset) {
  case RunPreset::Realtime:
    return 10;
  case RunPreset::Balanced:
    return 20;
  case RunPreset::Reliable:
    return 30;
  }
  return 20;
}

int preset_default_stability_frames(RunPreset preset) {
  switch (preset) {
  case RunPreset::Realtime:
    return 1;
  case RunPreset::Balanced:
    return 2;
  case RunPreset::Reliable:
    return 2;
  }
  return 2;
}

int preset_default_queue_depth(RunPreset preset) {
  switch (preset) {
  case RunPreset::Realtime:
    return 2;
  case RunPreset::Balanced:
    return 4;
  case RunPreset::Reliable:
    return 8;
  }
  return 4;
}

RunOptions sync_run_defaults() {
  RunOptions opt;
  opt.preset = RunPreset::Reliable;
  opt.queue_depth = 1;
  opt.output_memory = OutputMemory::Auto;
  opt.advanced.copy_input = false;
  opt.advanced.max_input_bytes = 0;
  opt.advanced.sync_num_buffers_override = -1;
  if (env_bool("SIMA_DETESS_ZERO_COPY", false)) {
    opt.output_memory = OutputMemory::ZeroCopy;
  }
  return opt;
}

bool is_default_run_options(const RunOptions& opt) {
  const RunOptions d{};
  return run_options_equal_for_cache_local(opt, d) && !opt.on_input_drop;
}

// Resolved public-output memory policy. Single authority consulted by the
// public-boundary stream-option builder so every entry point (Model::build,
// Graph::build/source) agrees on output storage kind.
struct OutputMemoryResolution {
  bool zero_copy;          ///< non-DMA outputs share backing GstSample
  bool preserve_framework; ///< Auto retains actual standard DMA-BUF storage
};

// THE definition of what Auto/ZeroCopy/Owned mean for a public output.
//
// - Explicit ZeroCopy/Owned are always honored verbatim.
// - Auto retains standard DMA-BUF payloads in every mode. Other storage keeps
//   the existing preset/mode policy: sync defaults to owned output. The actual
//   payload is inspected at the public boundary, not guessed from graph nodes.
// - SIMA_OUTPUT_MEMORY_DEFAULT={owned|zerocopy} is a reversible, Auto-only
//   global override for staged rollout / incident response. It never overrides
//   an explicit per-run ZeroCopy/Owned choice.
//
// NOTE: this governs the PUBLIC output boundary only. Internal stage-chaining
// defaults (StageRun ZeroCopy forces, Model ingress-branch sub-runs) deliberately
// stay ZeroCopy to preserve packed tensor topology and must NOT be routed here.
OutputMemoryResolution resolve_output_memory(const RunOptions& opt, RunMode mode,
                                             OutputPlacement placement,
                                             const std::string& output_name) {
  if (placement == OutputPlacement::DSP) {
    if (opt.output_memory == OutputMemory::Owned)
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape,
          "Output '" + output_name + "': DSP placement is incompatible with OutputMemory::Owned.",
          "Use Auto or ZeroCopy to retain CMA output storage.");
    return {true, true};
  }
  bool zero_copy;
  bool preserve_framework = false;
  switch (opt.output_memory) {
  case OutputMemory::ZeroCopy:
    zero_copy = true;
    break;
  case OutputMemory::Owned:
    zero_copy = false;
    break;
  case OutputMemory::Auto:
    preserve_framework = true;
    zero_copy = preset_default_zero_copy(opt.preset) && (mode != RunMode::Sync);
    if (const char* raw = std::getenv("SIMA_OUTPUT_MEMORY_DEFAULT"); raw && *raw) {
      const std::string value(raw);
      if (value == "owned") {
        zero_copy = false;
        preserve_framework = false;
      } else if (value == "zerocopy") {
        zero_copy = true;
      }
    }
    break;
  }
  return {zero_copy, preserve_framework};
}

int resolved_input_timeout_ms(const RunOptions& opt) {
  if (opt.input_timeout_ms >= 0) {
    return std::max(10, opt.input_timeout_ms);
  }
  return std::max(10, std::atoi(env_str("SIMA_GST_RUN_INPUT_TIMEOUT_MS", "10000").c_str()));
}

bool preset_default_insert_queue2(RunPreset preset) {
  switch (preset) {
  case RunPreset::Realtime:
    return false;
  case RunPreset::Balanced:
    return true;
  case RunPreset::Reliable:
    return true;
  }
  return true;
}

bool should_insert_async_queue2(RunMode mode, const RunOptions& opt) {
  if (mode != RunMode::Async)
    return false;
  const bool def_val = preset_default_insert_queue2(opt.preset);
  return env_bool("SIMA_ENABLE_ASYNC_QUEUE2", def_val);
}

int find_output_appsink_index_local(const std::vector<std::shared_ptr<Node>>& nodes) {
  int found = -1;
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!nodes[i])
      continue;
    if (nodes[i]->kind() != "Output")
      continue;
    if (found >= 0) {
      session_build_throw_session_error_simple(error_codes::kPipelineShape,
                                               "InvalidPipeline: multiple Output nodes found");
    }
    found = static_cast<int>(i);
  }
  return found;
}

pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector
public_output_endpoint_selector_local(const std::vector<std::shared_ptr<Node>>& nodes,
                                      bool for_delivery) {
  pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector selector;
  const int output_index = find_output_appsink_index_local(nodes);
  if (output_index < 0 || static_cast<std::size_t>(output_index) >= nodes.size() ||
      !nodes[static_cast<std::size_t>(output_index)]) {
    return selector;
  }

  const auto& terminal = nodes[static_cast<std::size_t>(output_index)];
  const auto* output = dynamic_cast<const Output*>(terminal.get());
  const bool select_output_label =
      for_delivery && (!output || output->options().placement == OutputPlacement::Auto);
  for (int i = output_index - 1; i >= 0; --i) {
    const auto& upstream = nodes[static_cast<std::size_t>(i)];
    // Allocation follows the producer through queues. Legacy Auto delivery uses the immediate
    // terminal, preserving the queued sample's original publication when it has no manifest.
    if (!upstream || upstream->kind() == "Output" ||
        (!select_output_label && dynamic_cast<const Queue*>(upstream.get()))) {
      continue;
    }
    selector.terminal_node_kind = upstream->kind();
    const bool is_container_terminal = selector.terminal_node_kind == "ModelFragment";
    selector.terminal_stage_key_required = !is_container_terminal;
    selector.allow_unresolved_terminal_stage_fallback = is_container_terminal;
    selector.terminal_stage_key = upstream->user_label();
    if (selector.terminal_stage_key.empty()) {
      const auto names = upstream->element_names(i);
      if (!names.empty()) {
        selector.terminal_stage_key = names.front();
      }
    }
    break;
  }

  if (select_output_label)
    pipeline_internal::terminal_output_contract::set_output_selector(selector,
                                                                     terminal->user_label());
  return selector;
}

std::string dtype_token_from_value(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
    return "UINT8";
  case TensorDType::Int8:
    return "INT8";
  case TensorDType::UInt16:
    return "UINT16";
  case TensorDType::Int16:
    return "INT16";
  case TensorDType::Int32:
    return "INT32";
  case TensorDType::BFloat16:
    return "BF16";
  case TensorDType::Float32:
    return "FP32";
  case TensorDType::Float64:
    return "FP64";
  }
  return "UINT8";
}

std::string layout_token_from_tensor(const Tensor& tensor) {
  return layout_token_from_value(tensor.layout);
}

std::string dtype_token_from_tensor(const Tensor& tensor) {
  return dtype_token_from_value(tensor.dtype);
}

std::string dtype_token_from_spec(const SampleSpec& spec) {
  return dtype_token_from_value(spec.dtype);
}

std::string layout_token_from_value(TensorLayout layout) {
  switch (layout) {
  case TensorLayout::HW:
    return "HW";
  case TensorLayout::HWC:
    return "HWC";
  case TensorLayout::CHW:
    return "CHW";
  case TensorLayout::Unknown:
  default:
    return "UNKNOWN";
  }
}

std::string layout_token_from_spec(const SampleSpec& spec) {
  return layout_token_from_value(spec.layout);
}

std::string format_token_from_tensor(const Tensor& tensor) {
  if (tensor.semantic.tess.has_value()) {
    return upper_copy(tensor.semantic.tess->format);
  }
  if (tensor.semantic.image.has_value()) {
    switch (tensor.semantic.image->format) {
    case ImageSpec::PixelFormat::RGB:
      return "RGB";
    case ImageSpec::PixelFormat::BGR:
      return "BGR";
    case ImageSpec::PixelFormat::GRAY8:
      return "GRAY8";
    case ImageSpec::PixelFormat::NV12:
      return "NV12";
    case ImageSpec::PixelFormat::NV16:
      return "NV16";
    case ImageSpec::PixelFormat::I420:
      return "I420";
    case ImageSpec::PixelFormat::UNKNOWN:
      break;
    }
  }
  return dtype_token_from_tensor(tensor);
}

InputContract input_contract_from_tensor(const Tensor& tensor) {
  InputContract out;
  if (tensor.semantic.image.has_value()) {
    out.payload_type = PayloadType::Image;
    out.media_type = "video/x-raw";
  } else {
    out.payload_type = PayloadType::Tensor;
    out.media_type = "application/vnd.simaai.tensor";
  }
  out.format = format_token_from_tensor(tensor);
  out.dtype = dtype_token_from_tensor(tensor);
  out.layout = layout_token_from_tensor(tensor);
  if (!tensor.shape.empty()) {
    if (tensor.layout == TensorLayout::HW) {
      out.height = tensor.shape.size() > 0 ? static_cast<int>(tensor.shape[0]) : 0;
      out.width = tensor.shape.size() > 1 ? static_cast<int>(tensor.shape[1]) : 0;
      out.depth = 1;
    } else if (tensor.layout == TensorLayout::CHW) {
      out.depth = tensor.shape.size() > 0 ? static_cast<int>(tensor.shape[0]) : 0;
      out.height = tensor.shape.size() > 1 ? static_cast<int>(tensor.shape[1]) : 0;
      out.width = tensor.shape.size() > 2 ? static_cast<int>(tensor.shape[2]) : 0;
    } else {
      out.height = tensor.shape.size() > 0 ? static_cast<int>(tensor.shape[0]) : 0;
      out.width = tensor.shape.size() > 1 ? static_cast<int>(tensor.shape[1]) : 0;
      out.depth = tensor.shape.size() > 2 ? static_cast<int>(tensor.shape[2]) : 0;
    }
  }
  if (tensor.semantic.quant.has_value()) {
    const auto& q = *tensor.semantic.quant;
    if (!q.scales.empty()) {
      out.q_scale = q.scales.front();
    }
    if (!q.zero_points.empty()) {
      out.q_zp = q.zero_points.front();
    }
  }
  return out;
}

#if defined(SIMA_WITH_OPENCV)
InputContract input_contract_from_mat(const cv::Mat& input) {
  InputContract out;
  out.payload_type = PayloadType::Image;
  out.media_type = "video/x-raw";
  out.width = input.cols;
  out.height = input.rows;
  out.depth = input.channels();
  out.format = (out.depth == 1) ? "GRAY8" : "BGR";
  return out;
}
#endif

InputContract input_contract_from_output_spec(const OutputSpec& spec) {
  InputContract out;
  out.payload_type = spec.payload_type != PayloadType::Auto
                         ? spec.payload_type
                         : payload_type_from_media_type(spec.media_type);
  out.media_type = spec.media_type;
  out.format = spec.format;
  out.dtype = spec.dtype;
  out.layout = spec.layout;
  out.width = spec.width;
  out.height = spec.height;
  out.depth = spec.depth;
  return out;
}

InputContract input_contract_from_sample_spec(const SampleSpec& spec) {
  InputContract out;
  out.payload_type = payload_type_from_media_type(spec.media_type);
  out.media_type = spec.media_type;
  out.format = spec.format;
  out.dtype = dtype_token_from_spec(spec);
  out.layout = layout_token_from_spec(spec);
  if (spec.tensor_envelope_transport && spec.kind != SampleMediaKind::RawVideo) {
    return out;
  }
  out.width = spec.width;
  out.height = spec.height;
  out.depth = spec.depth;
  return out;
}

template <typename InputT> InputContract input_contract_from_input(const InputT& sample);

#if defined(SIMA_WITH_OPENCV)
template <> InputContract input_contract_from_input(const cv::Mat& sample) {
  return input_contract_from_mat(sample);
}
#endif

template <> InputContract input_contract_from_input(const Tensor& sample) {
  return input_contract_from_tensor(sample);
}

template <> InputContract input_contract_from_input(const Sample& sample) {
  if (sample_has_tensor_list(sample) ||
      (sample.kind == SampleKind::Tensor && sample.tensor.has_value())) {
    return input_contract_from_sample_spec(derive_sample_spec_or_throw(sample));
  }
  InputContract out;
  out.payload_type = sample_payload_type(sample);
  out.media_type = sample.media_type;
  return out;
}

struct ResizeInputBounds {
  int width = 0;
  int height = 0;
};

void apply_input_contract_to_nodes(const std::vector<std::shared_ptr<Node>>& nodes,
                                   const InputContract& seed_contract,
                                   std::span<const ResizeInputBounds> resize_bounds = {}) {
  if (nodes.empty()) {
    return;
  }
  InputContract current = seed_contract;
  for (std::size_t i = 1; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    if (!node) {
      continue;
    }
    if (!resize_bounds.empty()) {
      const auto& bounds = resize_bounds[i];
      if (bounds.width > 0 && bounds.height > 0 && current.width > 0 && current.height > 0 &&
          (current.width > bounds.width || current.height > bounds.height)) {
        throw std::invalid_argument(pipeline_internal::resize_bound_exceeded_message(
            current.width, current.height, bounds.width, bounds.height));
      }
    }
    if (auto* configurable = dynamic_cast<InputContractConfigurable*>(node.get())) {
      std::string err;
      configurable->apply_input_contract(current, &err);
      if (!err.empty()) {
        throw std::runtime_error(err);
      }
    }
    if (auto* provider = dynamic_cast<OutputSpecProvider*>(node.get())) {
      OutputSpec in_spec;
      in_spec.media_type = current.media_type;
      in_spec.format = current.format;
      in_spec.dtype = current.dtype;
      in_spec.layout = current.layout;
      in_spec.width = current.width;
      in_spec.height = current.height;
      in_spec.depth = current.depth;
      current = input_contract_from_output_spec(provider->output_spec(in_spec));
    }
  }
}

void maybe_compile_build_result_contracts(BuildResult* build_result,
                                          std::vector<std::shared_ptr<Node>>* nodes,
                                          const GraphOptions& sess_opt,
                                          const InputContract& ingress_contract,
                                          const SampleSpec& ingress_spec,
                                          const std::optional<Sample>& ingress_sample,
                                          const char* where) {
  if (!build_result || !nodes) {
    return;
  }

  ContractCompileInput compile_input;
  compile_input.pipeline_label = where ? where : "Graph::build(input)";
  compile_input.processcvu_requested_run_target = sess_opt.processcvu_requested_run_target;
  compile_input.processcvu = sess_opt.processcvu;
  compile_input.ingress.ingress_contract = ingress_contract;
  OutputSpec spec;
  spec.media_type = ingress_spec.media_type;
  spec.format = ingress_spec.format;
  spec.dtype = dtype_token_from_spec(ingress_spec);
  spec.layout = layout_token_from_spec(ingress_spec);
  spec.width = ingress_spec.width;
  spec.height = ingress_spec.height;
  spec.depth = ingress_spec.depth;
  spec.fps_num = ingress_spec.fps_n;
  spec.fps_den = ingress_spec.fps_d;
  compile_input.ingress.ingress_spec = spec;
  compile_input.ingress.ingress_sample = ingress_sample;
  session_build_compile_contracts(build_result, *nodes, compile_input, where, nodes);
}

const std::shared_ptr<Node>&
first_effective_downstream_node(const std::vector<std::shared_ptr<Node>>& nodes) {
  static const std::shared_ptr<Node> kNullNode;
  if (nodes.size() <= 1U) {
    return kNullNode;
  }
  for (std::size_t i = 1U; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    if (!node) {
      continue;
    }
    const std::string kind = node->kind();
    if (kind == "Output") {
      break;
    }
    if (kind == "Cast") {
      continue;
    }
    return node;
  }
  return kNullNode;
}

bool sample_spec_is_byte_stream_tensor(const SampleSpec& spec) {
  if (lower_copy(spec.media_type) != "application/vnd.simaai.tensor") {
    return false;
  }
  if (spec.kind != SampleMediaKind::Tensor) {
    return false;
  }
  try {
    return FormatSpec{spec.format}.tag == FormatTag::ByteStream;
  } catch (...) {
    return false;
  }
}

void validate_inference_only_ingress_or_throw(const std::vector<std::shared_ptr<Node>>& nodes,
                                              const SampleSpec& seed_spec) {
  // The strict byte-size guard only makes sense when the seed sample feeds
  // directly into MLA. mla_input.span_size_bytes comes from the output of
  // the last kernel before MLA in the MPK — always BF16 or INT8 bytes — so
  // comparing it to seed_spec.required_bytes_actual is only valid when
  // nothing sits between Input and ModelFragment that transforms the data
  // type or shape. A Cast (FP32 → BF16 for _MLATess routes), a Quant, a
  // QuantTess, a Preproc, etc. all change the byte budget by design, so the
  // seed is allowed to be a different size than the MLA ingress. Look at
  // the *immediate* next non-null node — not first_effective_downstream_node,
  // which intentionally skips Cast for unrelated purposes.
  const Node* immediate_next = nullptr;
  for (std::size_t i = 1U; i < nodes.size(); ++i) {
    if (nodes[i]) {
      immediate_next = nodes[i].get();
      break;
    }
  }
  if (!immediate_next || immediate_next->kind() != "ModelFragment") {
    return;
  }
  const auto direct_mla_input = pipeline_internal::direct_model_mla_input_info(nodes);
  if (!direct_mla_input) {
    // The selected fragment starts with a transform, not MLA. Its actual
    // application ingress is admitted by the seeded compiler below.
    return;
  }
  const auto& mla_input = *direct_mla_input;
  if (mla_input.span_size_bytes <= 0) {
    return;
  }

  const std::size_t expected_bytes = static_cast<std::size_t>(mla_input.span_size_bytes);
  const std::size_t got_bytes = seed_spec.tensor_view_bytes_actual > 0U
                                    ? seed_spec.tensor_view_bytes_actual
                                    : seed_spec.required_bytes_actual;
  const bool byte_stream = sample_spec_is_byte_stream_tensor(seed_spec);
  const bool byte_size_matches = expected_bytes == 0U || got_bytes == expected_bytes;
  // Accept either a byte-stream tensor or any application/vnd.simaai.tensor
  // payload (typed EVXX_FLOAT32/EVXX_BFLOAT16/etc.) as long as the byte size
  // matches the MLA's ingress contract. The matrix tests (yolov8_variant_
  // route_matrix_test, preproc_yolov8_matrix_test) legitimately feed typed
  // tensors directly into MLA-only routes when the byte budget is right;
  // the strict guard exists to catch image input (video/x-raw) into MLA,
  // which already fails on the media_type check below — typed tensor data
  // of the correct width is not the bug we're guarding against.
  const bool is_simaai_tensor =
      lower_copy(seed_spec.media_type) == "application/vnd.simaai.tensor" &&
      seed_spec.kind == SampleMediaKind::Tensor;
  if (byte_size_matches && (byte_stream || is_simaai_tensor)) {
    return;
  }

  std::ostringstream msg;
  msg << "Graph::build(input): inference-only expects application/vnd.simaai.tensor / "
         "ByteFormat.Raw byte-stream input";
  if (!mla_input.segment_name.empty()) {
    msg << " for '" << mla_input.segment_name << "'";
  }
  msg << "; expected " << expected_bytes << " bytes, got " << got_bytes << " bytes";
  if (!seed_spec.media_type.empty() || !seed_spec.format.empty()) {
    msg << " (got media_type=" << (seed_spec.media_type.empty() ? "<empty>" : seed_spec.media_type)
        << ", format=" << (seed_spec.format.empty() ? "<empty>" : seed_spec.format) << ")";
  }

  session_build_throw_session_error_simple(
      error_codes::kCaps, msg.str(),
      "Insert the model preprocessing stage before groups.mla(model), or pass an exact raw-byte "
      "Tensor using Tensor.from_numpy(..., byte_format=pyneat.ByteFormat.Raw).");
}

std::optional<Sample> contract_compile_sample_from_input(const Sample& sample) {
  return sample;
}

template <typename InputT> std::optional<Sample> contract_compile_sample_from_input(const InputT&) {
  return std::nullopt;
}

bool has_rtsp_input_nodes(const std::vector<std::shared_ptr<Node>>& nodes) {
  for (const auto& node : nodes) {
    if (!node)
      continue;
    if (dynamic_cast<const RTSPInput*>(node.get()))
      return true;
  }
  return false;
}

// "Left at the defaults": OutputOptions has no defaulted operator== and its public header is not
// changed for this. A field added to OutputOptions must be added here; the size check makes such
// a change fail to compile instead of reading the new field's non-default value as "defaults".
static_assert(sizeof(OutputOptions) == 80,
              "OutputOptions changed: compare its new fields in output_options_are_defaults");
bool output_options_are_defaults(const OutputOptions& options) {
  const OutputOptions defaults;
  return options.max_buffers == defaults.max_buffers && options.drop == defaults.drop &&
         options.sync == defaults.sync && options.combine_policy == defaults.combine_policy &&
         options.placement == defaults.placement && options.match_within == defaults.match_within &&
         options.reuse_last == defaults.reuse_last;
}

// The camera's dropping Queue right behind its decoder that ends the graph's
// pipeline, as the last node or in front of the Output; nullptr when there is none.
std::optional<DecoderQueuePair>
terminal_decoder_queue(const std::vector<std::shared_ptr<Node>>& nodes, bool before_output) {
  for (const DecoderQueuePair& pair : find_decoder_dropping_queues(nodes)) {
    if (pair.queue + (before_output ? 2U : 1U) == nodes.size()) {
      return pair;
    }
  }
  return std::nullopt;
}

void maybe_enable_rtsp_appsink_drop(InputStreamOptions& stream_opt,
                                    const std::vector<std::shared_ptr<Node>>& nodes) {
  if (!has_rtsp_input_nodes(nodes))
    return;
  // SIMA_RTSP_ALLOW_BACKPRESSURE=1 switches off every case below, the camera Queue's included.
  if (env_bool("SIMA_RTSP_ALLOW_BACKPRESSURE", false))
    return;
  // An explicit public Output owns the terminal queue contract.  RTSP's
  // anti-backpressure default is only for framework-created/internal
  // boundaries, where no user OutputOptions would otherwise define it.
  if (const Output* output =
          graph_build_internal::explicit_public_terminal_output(stream_opt, nodes)) {
    // One exception: the camera's dropping Queue right behind its decoder
    // feeds this Output, and the Output's options are the defaults (OutputOptions cannot tell
    // "left at the defaults" from "set to them"). Then the Queue decides: the appsink holds one
    // frame, replacing it under KeepLatest and waiting under DropIncoming (the Queue keeps the
    // waiting frames and drops the newcomers). Any other OutputOptions are the user's.
    if (!output_options_are_defaults(output->options()))
      return;
    if (const auto pair = terminal_decoder_queue(nodes, true)) {
      stream_opt.appsink_max_buffers = 1;
      stream_opt.appsink_drop = pair->policy == OverflowPolicy::KeepLatest;
    }
    return;
  }
  stream_opt.appsink_drop = true;
  if (stream_opt.appsink_max_buffers <= 0) {
    stream_opt.appsink_max_buffers = 1;
  }
  // The camera's dropping Queue as the last node: the framework's appsink holds one frame,
  // replaced under KeepLatest and waiting under DropIncoming, so the Queue decides.
  if (const auto pair = terminal_decoder_queue(nodes, false)) {
    stream_opt.appsink_max_buffers = 1;
    stream_opt.appsink_drop = pair->policy == OverflowPolicy::KeepLatest;
  }
}

void maybe_apply_public_terminal_output_override(const BuildResult& build_result,
                                                 const std::vector<std::shared_ptr<Node>>& nodes,
                                                 InputStreamOptions& stream_opt,
                                                 const char* where) {
  if (!stream_opt.public_output_contract || !build_result.prepared_manifest.has_value()) {
    return;
  }
  auto endpoint = session_build_public_output_endpoint_selector(nodes);
  if (!endpoint.terminal_stage_key.empty())
    endpoint.terminal_stage_key =
        apply_name_transform(build_result.name_transform, endpoint.terminal_stage_key);
  std::string error;
  auto override = build_public_terminal_output_override_with_fallback(
      *build_result.prepared_manifest, endpoint, &error);
  if (override.has_value()) {
    stream_opt.output_override = std::move(*override);
  } else if (detess_override_debug_enabled()) {
    std::fprintf(stderr, "[output-override] %s terminal override unavailable: %s\n",
                 where ? where : "Graph::build(input)", error.c_str());
  }
}

InputStreamOptions make_stream_options(const RunOptions& opt, RunMode mode,
                                       OutputPlacement placement, const std::string& output_name) {
  InputStreamOptions stream_opt;
  stream_opt.output_placement = placement;
  const int queue_depth = (opt.queue_depth > 0) ? opt.queue_depth : 0;
  // Single source of truth for public-output memory kind (mode-aware Auto +
  // reversible env override). See resolve_output_memory().
  const OutputMemoryResolution output_mem =
      resolve_output_memory(opt, mode, placement, output_name);
  stream_opt.appsink_sync = false;
  stream_opt.appsink_drop = runtime::resolve_overflow_policy(opt) != OverflowPolicy::Block;
  stream_opt.appsink_max_buffers = queue_depth;
  stream_opt.stability_frames = preset_default_stability_frames(opt.preset);
  stream_opt.max_input_bytes = opt.advanced.max_input_bytes;
  stream_opt.copy_output = !output_mem.zero_copy;
  stream_opt.preserve_framework_output = output_mem.preserve_framework;
  if (output_mem.zero_copy || output_mem.preserve_framework) {
    stream_opt.holder_loan_sample_window = std::max(3, queue_depth + 2);
    stream_opt.holder_loan_credits = stream_opt.holder_loan_sample_window;
    stream_opt.holder_loan_credits_auto = true;
  } else {
    stream_opt.holder_loan_credits = 0;
    stream_opt.holder_loan_credits_auto = false;
  }
  // Honor opt.advanced.copy_input as the single source of truth for input
  // lifetime semantics. The previous "|| mode == RunMode::Sync" override
  // was a heuristic from when Sync-mode callers were assumed to pass
  // short-lived raw inputs; today, per-stage helpers (stages::Preproc/
  // Infer/MLA/Postprocess) and tensor handoffs hand us GstSample-backed
  // tensors whose holders own the segment-backed memory across the entire
  // Sync push/pull cycle. Forcing a copy in that path discards the
  // segment-backed memory, leaving downstream MLA with a SystemMemory
  // buffer that fails its zero-copy bind contract. The buffer adapter
  // (buffer_from_tensor_or_copy / wrap_cpu_video_zero_copy) already does
  // per-storage durability discrimination, so callers who genuinely need
  // a copy must request it via opt.advanced.copy_input = true.
  stream_opt.copy_input = opt.advanced.copy_input;
  stream_opt.reuse_input_buffer = false;
  stream_opt.on_input_drop = opt.on_input_drop;
  stream_opt.enable_timings = true;
  stream_opt.timeout_ms = resolved_input_timeout_ms(opt);
  stream_opt.startup_preflight = opt.startup_preflight;
  stream_opt.worker_poll_ms = preset_default_worker_poll_ms(opt.preset);
  return stream_opt;
}

void finalize_public_zero_copy_holder_loan_credits(InputStreamOptions& stream_opt) {
  if (!stream_opt.holder_loan_credits_auto ||
      (stream_opt.copy_output && !stream_opt.preserve_framework_output) ||
      !stream_opt.public_output_contract) {
    return;
  }
  const int sample_window = std::max(1, stream_opt.holder_loan_sample_window);
  int arity = 1;
  if (stream_opt.output_override.has_value()) {
    arity = estimate_public_zero_copy_holder_arity(*stream_opt.output_override);
  }
  stream_opt.holder_loan_per_sample_arity = std::max(1, arity);
  stream_opt.holder_loan_credits = sample_window * stream_opt.holder_loan_per_sample_arity;
}

void validate_shape_limits_or_throw(const InputStreamOptions::ResolvedShapeLimits& limits,
                                    const char* where) {
  const char* tag = where ? where : "Graph::build(input)";
  const std::optional<std::string> err = pipeline_internal::validate_shape_limits(limits);
  if (!err.has_value())
    return;

  if (err->find("width") != std::string::npos) {
    session_build_throw_session_error_simple(
        error_codes::kInputShape, std::string(tag) + ": " + *err,
        "Set width <= max_width (or clear width to infer seed dynamically).");
  }
  if (err->find("height") != std::string::npos) {
    session_build_throw_session_error_simple(
        error_codes::kInputShape, std::string(tag) + ": " + *err,
        "Set height <= max_height (or clear height to infer seed dynamically).");
  }
  session_build_throw_session_error_simple(
      error_codes::kInputShape, std::string(tag) + ": " + *err,
      "Set depth <= max_depth (or clear depth to infer seed dynamically).");
}

InputStreamOptions::DynamicCapability
detect_dynamic_capability(const std::vector<std::shared_ptr<Node>>& nodes,
                          const InputOptions& src_opt, const SampleSpec& seed,
                          InputStreamOptions::ShapePolicy policy) {
  if (policy == InputStreamOptions::ShapePolicy::LockedByCapsOverride) {
    return InputStreamOptions::DynamicCapability::StaticOnly;
  }

  if (seed.kind != SampleMediaKind::RawVideo) {
    return InputStreamOptions::DynamicCapability::StaticOnly;
  }

  const std::string src_media = resolve_input_media_type(src_opt);
  const std::string media = lower_copy(src_media.empty() ? seed.media_type : src_media);
  if (media != "video/x-raw") {
    return InputStreamOptions::DynamicCapability::StaticOnly;
  }

  bool all_dynamic_after_input = true;
  for (std::size_t i = 1; i < nodes.size(); ++i) {
    if (!nodes[i])
      continue;
    if (nodes[i]->caps_behavior() != NodeCapsBehavior::Dynamic) {
      all_dynamic_after_input = false;
      break;
    }
  }
  if (all_dynamic_after_input) {
    return InputStreamOptions::DynamicCapability::FullyDynamic;
  }

  const Preproc* dynamic_preproc = nullptr;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto* preproc = dynamic_cast<const Preproc*>(nodes[i].get());
    if (preproc && preproc->options().dynamic_input_dims) {
      dynamic_preproc = preproc;
      break;
    }
  }
  if (!dynamic_preproc) {
    return InputStreamOptions::DynamicCapability::StaticOnly;
  }

  const auto& pre_opt = dynamic_preproc->options();
  if (pre_opt.output_width() <= 0 || pre_opt.output_height() <= 0 ||
      pre_opt.output_img_type.empty()) {
    return InputStreamOptions::DynamicCapability::StaticOnly;
  }

  return InputStreamOptions::DynamicCapability::IngressDynamicCvuOnly;
}

const char* shape_policy_name(InputStreamOptions::ShapePolicy policy) {
  switch (policy) {
  case InputStreamOptions::ShapePolicy::BoundedDynamic:
    return "BoundedDynamic";
  case InputStreamOptions::ShapePolicy::ElasticDynamic:
    return "ElasticDynamic";
  case InputStreamOptions::ShapePolicy::LockedByCapsOverride:
    return "LockedByCapsOverride";
  }
  return "Unknown";
}

const char* dynamic_capability_name(InputStreamOptions::DynamicCapability capability) {
  switch (capability) {
  case InputStreamOptions::DynamicCapability::StaticOnly:
    return "StaticOnly";
  case InputStreamOptions::DynamicCapability::IngressDynamicCvuOnly:
    return "IngressDynamicCvuOnly";
  case InputStreamOptions::DynamicCapability::FullyDynamic:
    return "FullyDynamic";
  }
  return "Unknown";
}

const char* limit_origin_name(InputStreamOptions::LimitOrigin origin) {
  switch (origin) {
  case InputStreamOptions::LimitOrigin::Unset:
    return "unset";
  case InputStreamOptions::LimitOrigin::SeedInput:
    return "seed_input";
  case InputStreamOptions::LimitOrigin::UserSeed:
    return "user_seed";
  case InputStreamOptions::LimitOrigin::UserMax:
    return "user_max";
  }
  return "unset";
}

const char* byte_guard_origin_name(InputStreamOptions::ByteGuardOrigin origin) {
  switch (origin) {
  case InputStreamOptions::ByteGuardOrigin::Unset:
    return "unset";
  case InputStreamOptions::ByteGuardOrigin::User:
    return "user";
  case InputStreamOptions::ByteGuardOrigin::DerivedElasticDefault:
    return "derived_elastic_default";
  case InputStreamOptions::ByteGuardOrigin::DerivedBoundedEstimate:
    return "derived_bounded_estimate";
  }
  return "unset";
}

bool is_supported_raw_ingress_format(std::string fmt) {
  fmt = upper_copy(fmt);
  if (fmt == "GRAY")
    fmt = "GRAY8";
  if (fmt == "IYUV")
    fmt = "I420";
  return fmt == "RGB" || fmt == "BGR" || fmt == "GRAY8" || fmt == "NV12" || fmt == "NV16" ||
         fmt == "I420";
}

int raw_depth_for_format(std::string fmt) {
  fmt = upper_copy(fmt);
  if (fmt == "GRAY" || fmt == "GRAY8")
    return 1;
  if (fmt == "RGB" || fmt == "BGR")
    return 3;
  return -1;
}

std::string canonical_raw_format(std::string fmt) {
  fmt = upper_copy(fmt);
  if (fmt == "GRAY")
    return "GRAY8";
  if (fmt == "IYUV")
    return "I420";
  return fmt;
}

void add_unique_ingress_format(std::vector<std::string>& out, const std::string& fmt) {
  std::string c = canonical_raw_format(fmt);
  if (c.empty() || !is_supported_raw_ingress_format(c))
    return;
  if (std::find(out.begin(), out.end(), c) == out.end())
    out.push_back(c);
}

OutputSpec make_ingress_spec_for_format(const SampleSpec& seed, const std::string& fmt) {
  OutputSpec in;
  in.media_type = "video/x-raw";
  in.format = canonical_raw_format(fmt);
  in.width = seed.width;
  in.height = seed.height;
  in.depth = raw_depth_for_format(in.format);
  in.layout.clear();
  in.dtype = "UInt8";
  in.memory = "SystemMemory";
  in.certainty = SpecCertainty::Authoritative;
  in.byte_size = expected_byte_size(in);
  return in;
}

bool output_contract_equal(const OutputSpec& a, const OutputSpec& b) {
  return a.media_type == b.media_type && a.format == b.format && a.width == b.width &&
         a.height == b.height && a.depth == b.depth && a.layout == b.layout && a.dtype == b.dtype;
}

bool derive_downstream_contract_for_ingress_format(const std::vector<std::shared_ptr<Node>>& nodes,
                                                   std::size_t start_idx, const SampleSpec& seed,
                                                   const std::string& fmt, OutputSpec* out) {
  if (!out || seed.width <= 0 || seed.height <= 0)
    return false;
  if (start_idx >= nodes.size())
    return false;
  std::vector<std::shared_ptr<Node>> downstream(
      nodes.begin() + static_cast<std::ptrdiff_t>(start_idx), nodes.end());
  if (downstream.empty())
    return false;

  try {
    *out = derive_output_spec(downstream, make_ingress_spec_for_format(seed, fmt));
    return !out->media_type.empty();
  } catch (...) {
    return false;
  }
}

bool detect_allow_ingress_format_renegotiation(const std::vector<std::shared_ptr<Node>>& nodes,
                                               const InputOptions& src_opt, const SampleSpec& seed,
                                               InputStreamOptions::ShapePolicy policy,
                                               InputStreamOptions::DynamicCapability capability) {
  if (policy == InputStreamOptions::ShapePolicy::LockedByCapsOverride)
    return false;
  if (capability != InputStreamOptions::DynamicCapability::IngressDynamicCvuOnly)
    return false;
  if (seed.kind != SampleMediaKind::RawVideo || seed.width <= 0 || seed.height <= 0)
    return false;

  const Preproc* dynamic_preproc = nullptr;
  std::size_t preproc_idx = 0;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto* preproc = dynamic_cast<const Preproc*>(nodes[i].get());
    if (preproc && preproc->options().dynamic_input_dims) {
      dynamic_preproc = preproc;
      preproc_idx = i;
      break;
    }
  }
  if (!dynamic_preproc)
    return false;
  if (internal::ImageTransformAccess::policy(*dynamic_preproc))
    return false; // Typed image frontends fix the input format for the run.

  const auto& pre_opt = dynamic_preproc->options();
  if (pre_opt.output_width() <= 0 || pre_opt.output_height() <= 0 ||
      pre_opt.output_img_type.empty())
    return false;

  std::vector<std::string> formats;
  add_unique_ingress_format(formats, seed.format);
  add_unique_ingress_format(formats, src_opt.format);
  add_unique_ingress_format(formats, pre_opt.input_img_type);

  const std::string baseline =
      !formats.empty() ? formats.front() : canonical_raw_format(seed.format);
  if (!is_supported_raw_ingress_format(baseline))
    return false;

  if (baseline == "RGB")
    add_unique_ingress_format(formats, "BGR");
  else if (baseline == "BGR")
    add_unique_ingress_format(formats, "RGB");
  else if (baseline == "NV12")
    add_unique_ingress_format(formats, "I420");
  else if (baseline == "I420")
    add_unique_ingress_format(formats, "NV12");

  OutputSpec baseline_out;
  if (!derive_downstream_contract_for_ingress_format(nodes, preproc_idx, seed, baseline,
                                                     &baseline_out)) {
    return false;
  }

  bool saw_alternate = false;
  for (const auto& fmt : formats) {
    if (fmt == baseline)
      continue;
    OutputSpec alt_out;
    if (!derive_downstream_contract_for_ingress_format(nodes, preproc_idx, seed, fmt, &alt_out)) {
      continue;
    }
    saw_alternate = true;
    if (!output_contract_equal(baseline_out, alt_out)) {
      return false;
    }
  }

  return saw_alternate;
}

void add_build_adaptation_action(BuildAdaptationSummary& summary, const std::string& target,
                                 bool applied, const std::string& detail,
                                 const std::string& reason = {}) {
  BuildAdaptationAction action;
  action.target = target;
  action.applied = applied;
  action.detail = detail;
  action.reason = reason;
  summary.actions.push_back(std::move(action));
}

std::vector<std::shared_ptr<Node>>
replace_first_input_node_for_build(const std::vector<std::shared_ptr<Node>>& nodes,
                                   const InputOptions& seeded_input_opt) {
  std::vector<std::shared_ptr<Node>> patched = nodes;
  if (!patched.empty()) {
    patched.front() = nodes::Input(seeded_input_opt);
  }
  return patched;
}

RunOptions resolve_build_opt(RunMode mode, const RunOptions& opt) {
  if (opt.advanced.prepare_output_cpu_visible) {
    static std::once_flag warned;
    std::call_once(warned, []() {
      std::fprintf(stderr,
                   "[WARN] RunAdvancedOptions::prepare_output_cpu_visible is deprecated in 0.7 "
                   "and will be removed in 1.0. Leave it unset. Mapping output tensors handles "
                   "CPU visibility.\n");
    });
  }
  if (opt.queue_depth < 0) {
    session_build_throw_session_error_simple(error_codes::kOptionOutOfRange,
                                             "RunOptions.queue_depth must be >= 0");
  }
  RunOptions out = opt;
  const RunOptions defaults{};
  if (mode == RunMode::Sync) {
    const RunOptions sync_defaults = sync_run_defaults();
    if (out.preset == defaults.preset) {
      out.preset = sync_defaults.preset;
    }
    if (out.queue_depth == defaults.queue_depth) {
      out.queue_depth = sync_defaults.queue_depth;
    }
    if (out.output_memory == defaults.output_memory) {
      out.output_memory = sync_defaults.output_memory;
    }
    if (out.advanced.copy_input == defaults.advanced.copy_input) {
      out.advanced.copy_input = sync_defaults.advanced.copy_input;
    }
    if (out.advanced.max_input_bytes == defaults.advanced.max_input_bytes) {
      out.advanced.max_input_bytes = sync_defaults.advanced.max_input_bytes;
    }
    if (out.advanced.sync_num_buffers_override == defaults.advanced.sync_num_buffers_override) {
      out.advanced.sync_num_buffers_override = sync_defaults.advanced.sync_num_buffers_override;
    }
  }
  if (out.queue_depth == defaults.queue_depth) {
    out.queue_depth = preset_default_queue_depth(out.preset);
  }
  out.overflow_policy = runtime::resolve_overflow_policy(out);
  return out;
}

BuildInputContext prepare_build_input_context(const std::vector<std::shared_ptr<Node>>& nodes,
                                              const GraphOptions& sess_opt, RunMode mode,
                                              const RunOptions& opt, bool public_output_contract) {
  BuildInputContext ctx;
  ctx.mode = mode;
  const RunOptions requested_opt = resolve_build_opt(mode, opt);
  ctx.merged_opt = requested_opt;

  enforce_caps_behavior(nodes, "Graph::build(input)");
  enforce_sink_last_if_present(nodes, "Graph::build(input)");
  enforce_push_run_mode(nodes, "Graph::build(input)");
  require_input_appsrc(nodes, "Graph::build(input)", &ctx.src_node);

  ctx.stream_opt = make_stream_options(ctx.merged_opt, ctx.mode,
                                       graph_build_internal::terminal_output_placement(nodes),
                                       nodes.empty() ? std::string{} : nodes.back()->user_label());
  ctx.stream_opt.public_output_contract = public_output_contract;
  graph_build_internal::apply_explicit_public_output_options(ctx.stream_opt, nodes);
  maybe_enable_rtsp_appsink_drop(ctx.stream_opt, nodes);
  ctx.insert_queue2 = should_insert_async_queue2(ctx.mode, ctx.merged_opt);
  maybe_log_build_mode("Graph::build(input)", ctx.mode, ctx.insert_queue2);

  ctx.sync_num_buffers_override = ctx.merged_opt.advanced.sync_num_buffers_override;
  ctx.name_transform = make_name_transform(sess_opt);
  return ctx;
}

void maybe_log_appsrc_state(GstElement* appsrc) {
  if (!appsrc || !inputstream_debug_enabled_for_build())
    return;
  gboolean block = FALSE;
  gint64 max_bytes = 0;
  guint64 max_buffers = 0;
  g_object_get(G_OBJECT(appsrc), "block", &block, "max-bytes", &max_bytes, "max-buffers",
               &max_buffers, nullptr);
  std::fprintf(stderr, "[DBG] appsrc block=%d max-bytes=%lld max-buffers=%llu\n",
               static_cast<int>(block), static_cast<long long>(max_bytes),
               static_cast<unsigned long long>(max_buffers));
}

void maybe_log_appsink_state(GstElement* appsink) {
  if (!appsink || !inputstream_debug_enabled_for_build())
    return;
  gboolean drop = FALSE;
  guint max_buffers = 0;
  gboolean sync = FALSE;
  g_object_get(G_OBJECT(appsink), "drop", &drop, "max-buffers", &max_buffers, "sync", &sync,
               nullptr);
  std::fprintf(stderr, "[DBG] appsink drop=%d max-buffers=%u sync=%d\n", static_cast<int>(drop),
               static_cast<unsigned int>(max_buffers), static_cast<int>(sync));
}

void maybe_log_pipeline_state(GstElement* pipeline, const char* where) {
  if (!pipeline || !pipeline_state_debug_enabled_for_build())
    return;
  GstState cur = GST_STATE_VOID_PENDING;
  GstState pend = GST_STATE_VOID_PENDING;
  gst_element_get_state(pipeline, &cur, &pend, 0);
  std::fprintf(stderr, "[DBG] %s state cur=%s pending=%s\n", where ? where : "pipeline",
               gst_element_state_get_name(cur), gst_element_state_get_name(pend));
}

void update_preproc_snapshot_format(const std::string& path, const std::string& format) {
  if (path.empty() || format.empty())
    return;
  std::ifstream in(path);
  if (!in.is_open())
    return;
  nlohmann::json j;
  try {
    in >> j;
  } catch (const std::exception&) {
    return;
  }
  in.close();
  if (j.contains("input_img_type") && j["input_img_type"].is_string() &&
      j["input_img_type"].get<std::string>() == format) {
    return;
  }
  j["input_img_type"] = format;
  std::ofstream out(path);
  if (!out.is_open())
    return;
  out << j.dump(4);
}

void install_input_contract_caps_change_callback(InputStream& stream,
                                                 const std::vector<std::shared_ptr<Node>>& nodes,
                                                 const SampleSpec& initial_spec) {
  std::vector<std::string> snapshot_paths;
  std::vector<ResizeInputBounds> resize_bounds;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    auto* preproc = dynamic_cast<simaai::neat::Preproc*>(nodes[i].get());
    if (!preproc)
      continue;
    const auto* policy = internal::ImageTransformAccess::policy(*preproc);
    if (policy && policy->dynamic_input()) {
      if (resize_bounds.empty())
        resize_bounds.resize(nodes.size());
      // Later caps changes update the node's observed size. Keep the bounds of this run.
      const auto& options = preproc->options();
      resize_bounds[i] = {
          policy->max_input_width > 0 ? policy->max_input_width : options.input_width(),
          policy->max_input_height > 0 ? policy->max_input_height : options.input_height()};
    }
    const std::string& snap = preproc->config_snapshot_path();
    if (!snap.empty())
      snapshot_paths.push_back(snap);
  }
  if (preproc_debug_config_enabled()) {
    for (const auto& path : snapshot_paths) {
      std::fprintf(stderr, "[DBG] preproc snapshot path=%s\n", path.c_str());
    }
  }
  std::string last_format = initial_spec.format;
  stream.set_on_caps_change([nodes, snapshot_paths, last_format,
                             resize_bounds = std::move(resize_bounds)](
                                const SampleSpec&, const SampleSpec& new_spec) mutable {
    apply_input_contract_to_nodes(nodes, input_contract_from_sample_spec(new_spec), resize_bounds);

    if (new_spec.kind != SampleMediaKind::RawVideo)
      return;
    if (new_spec.format.empty())
      return;
    if (!last_format.empty() && new_spec.format == last_format)
      return;
    if (preproc_debug_config_enabled()) {
      std::fprintf(stderr, "[DBG] preproc snapshot update format=%s width=%d height=%d depth=%d\n",
                   new_spec.format.c_str(), new_spec.width, new_spec.height, new_spec.depth);
    }
    for (const auto& path : snapshot_paths) {
      update_preproc_snapshot_format(path, new_spec.format);
    }
    last_format = new_spec.format;
  });
}

bool resolve_startup_preflight(const InputStreamOptions& opt) {
  const char* env = std::getenv("SIMA_INPUTSTREAM_PREFLIGHT_RUN");
  if (env && *env)
    return std::atoi(env) != 0;
  return opt.startup_preflight;
}

std::string parse_named_element_for_error(const std::string& pipeline, const std::string& element) {
  const std::size_t elem_pos = pipeline.find(element);
  if (elem_pos == std::string::npos)
    return "";
  const std::size_t seg_end = pipeline.find('!', elem_pos);
  const std::size_t name_pos = pipeline.find("name=", elem_pos);
  if (name_pos == std::string::npos)
    return "";
  if (seg_end != std::string::npos && name_pos > seg_end)
    return "";
  std::size_t vpos = name_pos + 5;
  std::size_t vend = vpos;
  while (vend < pipeline.size()) {
    const char c = pipeline[vend];
    if (std::isspace(static_cast<unsigned char>(c)) || c == '!' || c == '"')
      break;
    ++vend;
  }
  if (vend <= vpos)
    return "";
  return pipeline.substr(vpos, vend - vpos);
}

std::string infer_error_node_name(const std::string& pipeline) {
  for (const char* element : {"neatdecoder", "neatencoder", "neatkernelrunner", "neatprocessmla",
                              "neatobjectdecode", "neatdequant", "neatdetess"}) {
    const std::string name = parse_named_element_for_error(pipeline, element);
    if (!name.empty())
      return name;
  }
  return parse_named_element_for_error(pipeline, "name=");
}

std::string summarize_pipeline_stage_chain(const std::string& pipeline) {
  // List neat stage instance names in pipeline order. A preflight *timeout*
  // posts no per-element bus error, so infer_error_node_name() can only return
  // the first stage *type* present (e.g. neatkernelrunner -> "cast_1") and never
  // the stage that actually stalled. Emitting the whole chain shows every
  // candidate stage instead of mis-blaming the first one.
  std::string chain;
  std::size_t pos = 0;
  while ((pos = pipeline.find("name=", pos)) != std::string::npos) {
    std::size_t vpos = pos + 5;
    std::size_t vend = vpos;
    while (vend < pipeline.size()) {
      const char c = pipeline[vend];
      if (std::isspace(static_cast<unsigned char>(c)) || c == '!' || c == '"')
        break;
      ++vend;
    }
    if (vend > vpos) {
      const std::string nm = pipeline.substr(vpos, vend - vpos);
      // Keep neat compute/decode stages; drop transport/scaffolding elements.
      const bool scaffolding = nm.rfind("queue", 0) == 0 || nm.rfind("mysrc", 0) == 0 ||
                               nm.rfind("mysink", 0) == 0 || nm.rfind("appsrc", 0) == 0 ||
                               nm.rfind("appsink", 0) == 0 || nm.rfind("tap_", 0) == 0;
      if (!scaffolding)
        chain += (chain.empty() ? "" : " -> ") + nm;
    }
    pos = vend;
  }
  return chain;
}

[[noreturn]] void throw_preflight_failure(const char* where, const std::string& pipeline,
                                          const std::shared_ptr<DiagCtx>& diag,
                                          const std::string& detail) {
  GraphReport rep = diag ? diag->snapshot_basic() : GraphReport{};
  rep.error_code = error_codes::kRuntimePull;

  std::ostringstream note;
  note << "where=" << (where ? where : "Graph::build(input)_preflight")
       << " code=" << rep.error_code << " summary=GST ERROR";
  const bool is_timeout = detail.find("timeout") != std::string::npos;
  const std::string node = infer_error_node_name(pipeline);
  if (!node.empty()) {
    note << " node='" << node << "'";
    if (is_timeout)
      note << " (best-effort: first stage in the pipeline, not necessarily the staller)";
  }
  const std::string stage_chain = summarize_pipeline_stage_chain(pipeline);
  if (is_timeout && !stage_chain.empty()) {
    note << " stage_chain='" << stage_chain << "'";
  }
  note << " details='preflight failed: " << detail << "'";
  const std::string boundary = boundary_summary_local(diag);
  if (!boundary.empty()) {
    note << "\n" << boundary;
  }
  if (is_timeout) {
    note << "\nHint: a stage did not emit output within the preflight timeout and no element "
            "posted a "
            "bus error, so 'node' is the first pipeline stage rather than a confirmed culprit -- "
            "inspect "
            "every stage in stage_chain. This preflight stall is often intermittent (EV74 dispatch "
            "warm-up); retry, raise the build/run timeout, or set "
            "Model::Options.verbose.planner=true "
            "for per-stage progress.";
  } else {
    note << "\nHint: inspect node configuration/caps and upstream bus diagnostics.";
  }
  rep.repro_note = note.str();
  const std::string message =
      session_build_decorate_with_error_code(rep.error_code, rep.repro_note);
  throw NeatError(message, std::move(rep));
}

std::string single_sample_preflight_unsupported_reason(GstElement* parsed_pipeline,
                                                       const std::string& pipeline,
                                                       const InputStreamOptions& opt) {
  const std::string lower = lower_copy(pipeline);
  if (lower.find("neatencoder") != std::string::npos) {
    return "pipeline contains neatencoder";
  }

  g_autoptr(GstIterator) decoders =
      gst_bin_iterate_all_by_element_factory_name(GST_BIN(parsed_pipeline), "neatdecoder");
  g_auto(GValue) decoder = G_VALUE_INIT;
  const auto is_buffered_video = [](gconstpointer item, gconstpointer) -> gint {
    g_autofree gchar* type = nullptr;
    g_object_get(g_value_get_object(static_cast<const GValue*>(item)), "dec-type", &type, nullptr);
    // Before negotiation a bare decoder reports H264. Skip the speculative single-frame
    // probe in that case; the first real buffer still negotiates its actual codec.
    // GstIterator matches when the comparator returns zero.
    return g_strcmp0(type, "h264") != 0 && g_strcmp0(type, "h265") != 0;
  };
  if (decoders && gst_iterator_find_custom(decoders, is_buffered_video, &decoder, nullptr))
    return "video decoder can require multiple access units before producing a frame";

  const bool has_async_hardware_stage = (lower.find("neatprocessmla") != std::string::npos ||
                                         lower.find("neatkernelrunner") != std::string::npos) &&
                                        lower.find("async=true") != std::string::npos;
  // A hidden build-time preflight frame must not be sent through a zero-copy
  // async hardware stage that owns only one output pool slot.  Even if the
  // appsink sample is pulled and unref'd, there is no generic GStreamer
  // barrier proving the plugin-side buffer pool slot has been returned before
  // the public first frame is pushed.
  if ((!opt.copy_output || opt.preserve_framework_output) && has_async_hardware_stage &&
      max_num_buffers_in_pipeline_local(lower) == 1) {
    return "hardware zero-copy pipeline uses an async stage with a single output buffer";
  }

  return {};
}

template <typename InputT> bool supports_single_sample_preflight_input(const InputT&) {
  return true;
}

template <typename InputT> struct BuildInputStreamTraits;

template <> struct BuildInputStreamTraits<cv::Mat> {
  static const char* trace_start() {
    return "build(input): start";
  }
  static const char* trace_parsed() {
    return "build(input): parsed";
  }
  static const char* trace_set_state_playing() {
    return "build(input): set_state PLAYING";
  }
  static const char* trace_playing() {
    return "build(input): playing";
  }
  static const char* trace_preflight_start() {
    return "build(input): preflight start";
  }
  static const char* trace_preflight_done() {
    return "build(input): preflight done";
  }
  static const char* trace_done() {
    return "build(input): done";
  }
  static const char* pipeline_state_label() {
    return "build(input)";
  }
  static const char* debug_label() {
    return "build(input)";
  }
  static bool dump_pipeline_string() {
    return false;
  }
  static bool warn_pipeline_state() {
    return true;
  }
  static void run_preflight(InputStream& stream, const cv::Mat& sample, int timeout_ms) {
    stream.push(sample);
    stream.pull_and_discard(timeout_ms);
  }
};

template <> struct BuildInputStreamTraits<simaai::neat::Tensor> {
  static const char* trace_start() {
    return "build(input neat): start";
  }
  static const char* trace_parsed() {
    return "build(input neat): parsed";
  }
  static const char* trace_set_state_playing() {
    return "build(input neat): set_state PLAYING";
  }
  static const char* trace_playing() {
    return "build(input neat): playing";
  }
  static const char* trace_preflight_start() {
    return "build(input neat): preflight start";
  }
  static const char* trace_preflight_done() {
    return "build(input neat): preflight done";
  }
  static const char* trace_done() {
    return "build(input neat): done";
  }
  static const char* pipeline_state_label() {
    return "build(input neat)";
  }
  static const char* debug_label() {
    return "build(input neat)";
  }
  static bool dump_pipeline_string() {
    return false;
  }
  static bool warn_pipeline_state() {
    return true;
  }
  static void run_preflight(InputStream& stream, const simaai::neat::Tensor& sample,
                            int timeout_ms) {
    stream.push(sample);
    stream.pull_and_discard(timeout_ms);
  }
};

template <> struct BuildInputStreamTraits<Sample> {
  static const char* trace_start() {
    return "build(input sample): start";
  }
  static const char* trace_parsed() {
    return "build(input sample): parsed";
  }
  static const char* trace_set_state_playing() {
    return "build(input sample): set_state PLAYING";
  }
  static const char* trace_playing() {
    return "build(input sample): playing";
  }
  static const char* trace_preflight_start() {
    return "build(input sample): preflight start";
  }
  static const char* trace_preflight_done() {
    return "build(input sample): preflight done";
  }
  static const char* trace_done() {
    return "build(input sample): done";
  }
  static const char* pipeline_state_label() {
    return "build(input)";
  }
  static const char* debug_label() {
    return "build(input sample)";
  }
  static bool dump_pipeline_string() {
    return true;
  }
  static bool warn_pipeline_state() {
    return false;
  }
  static void run_preflight(InputStream& stream, const Sample& sample, int timeout_ms) {
    Sample preflight_sample = pipeline_internal::canonicalize_tensor_transport_sample(sample);
    stream.push_message(preflight_sample);
    stream.pull_and_discard(timeout_ms);
  }
};

template <typename InputT>
InputStream run_input_stream_internal_typed(const std::vector<std::shared_ptr<Node>>& nodes,
                                            const std::shared_ptr<void>& guard, const void* owner,
                                            std::string& last_pipeline, const InputT& sample,
                                            const GraphOptions& sess_opt,
                                            const InputStreamOptions& opt,
                                            const NameTransform& name_transform, bool insert_queue2,
                                            int sync_num_buffers_override, bool sync_mode) {
  using Traits = BuildInputStreamTraits<InputT>;
  const pipeline_internal::ScopedBuildTiming timing(
      "run_input_stream_internal", std::string("kind=") + Traits::debug_label() +
                                       " nodes=" + std::to_string(nodes.size()) +
                                       " sync=" + std::to_string(sync_mode ? 1 : 0));

  session_build_init_gstreamer();
  enforce_push_run_mode(nodes, "Graph::build(input)");
  trace_step(Traits::trace_start());

  const bool has_sink = session_build_has_output_appsink(nodes);
  enforce_sink_last_if_present(nodes, "Graph::build(input)");

  const Input* src_node = nullptr;
  require_input_appsrc(nodes, "Graph::build(input)", &src_node);
  const InputOptions normalized_input_opt =
      pipeline_internal::normalize_shape_bounds(src_node->options());
  SampleSpec seed_spec = infer_input_spec(normalized_input_opt, sample, "Graph::build(input)");
  project_model_input_spec(seed_spec, opt.model_input_shape);
  InputOptions seeded_input_opt =
      pipeline_internal::complete_input_options_from_seed_spec(src_node->options(), seed_spec);
  std::vector<std::shared_ptr<Node>> build_nodes =
      replace_first_input_node_for_build(nodes, seeded_input_opt);
  build_nodes =
      session_build_materialize_model_bound_nodes(build_nodes, sync_mode, &seeded_input_opt);
  apply_input_contract_to_nodes(build_nodes, input_contract_from_input(sample));
  validate_inference_only_ingress_or_throw(build_nodes, seed_spec);

  // The plugins a pipeline would need: GStreamer's registry, which a build without GStreamer
  // (SessionBuildWithoutGstreamer: a plan recorded for the Dataflow backend) neither has nor needs.
  if (!session_build_without_gstreamer()) {
    require_element("appsrc", "Graph::build(input)");
    if (has_sink) {
      require_element("appsink", "Graph::build(input)");
      require_element("identity", "Graph::build(input)");
    }
  }

  const bool insert_boundaries =
      should_insert_boundaries_for_mode("SIMA_GST_RUN_INSERT_BOUNDARIES", false);

  BuildResult br = build_pipeline_full(build_nodes, insert_boundaries, "mysink", insert_queue2,
                                       name_transform, &sess_opt);
  session_build_configure_output_storage(br, build_nodes, opt, opt.compatible_output_names);
  maybe_compile_build_result_contracts(
      &br, &build_nodes, sess_opt, input_contract_from_input(sample), seed_spec,
      contract_compile_sample_from_input(sample), "Graph::build(input)");
  InputStreamOptions stream_opt = opt;
  // Execution and output ownership are independent: a completed frame may
  // remain retained by the application after its execution slot is reusable.
  br.kernel_runner_capacity =
      sync_mode ? 1U : session_build_kernel_runner_capacity(sess_opt.async_queue_depth);
  const bool legacy_observer = env_bool("SIMA_GST_FLOW_DEBUG", false) ||
                               env_bool("SIMA_GST_BOUNDARY_PROBES", false) ||
                               env_bool("SIMA_GST_DETESS_INPUT_DEBUG", false) ||
                               env_bool("SIMA_GST_DETESS_OUTPUT_DEBUG", false) ||
                               env_bool("SIMA_GST_APPSINK_BUFFER_DEBUG", false) ||
                               env_bool("SIMA_GST_ALL_BUFFER_DEBUG", false) ||
                               env_bool("SIMA_GST_BOXDECODE_BUFFER_DEBUG", false) ||
                               !env_str("SIMA_GST_ELEMENT_BUFFER_DEBUG", "").empty();
  br.kernel_runner_compact =
      !insert_boundaries && !legacy_observer && env_bool("SIMA_CORE_COMPACT_METADATA", false);

  if (sync_mode) {
    session_build_clamp_sync_kernel_runner_capacity(br);
  }
  session_build_prepare_stage_contracts(br, "Graph::build(input)");
  if (t_segment_plan) {
    // What the parse records on the segment's diagnostics (SegmentBuildPlan): nothing between
    // here and there changes the node reports or the prepared manifest.
    auto plan = std::make_shared<pipeline_internal::SegmentBuildPlan>();
    plan->node_reports = br.diag->node_reports;
    plan->rendered_manifest = br.prepared_manifest;
    *t_segment_plan = std::move(plan);
    throw SegmentPlanRecorded{};
  }
  if (has_sink) {
    maybe_apply_public_terminal_output_override(br, build_nodes, stream_opt, "Graph::build(input)");
  }
  finalize_public_zero_copy_holder_loan_credits(stream_opt);
  session_build_reserve_kernel_runner_outputs(br, stream_opt);
  if (sync_mode) {
    br.pipeline_string = session_build_clamp_sync_build_result(br, sync_num_buffers_override);
    br.diag->pipeline_string = br.pipeline_string;
  }
  last_pipeline = br.pipeline_string;
  br.pipeline_string = last_pipeline;
  br.diag->pipeline_string = last_pipeline;
  const auto teardown_policy = inputstream_pipeline_teardown_policy(last_pipeline);
  if (teardown_policy == pipeline_internal::InputStreamTeardownPolicy::MustReachNull) {
    stream_opt.teardown_policy = teardown_policy;
  }
  session_build_enforce_mla_num_buffers(last_pipeline, "Graph::build(input)", sync_mode);
  if (Traits::dump_pipeline_string()) {
    session_build_maybe_dump_pipeline_string(last_pipeline, "build_input");
  }
  enforce_mla_pipeline_guard("Graph::build(input)", last_pipeline, owner);

  GstElement* pipeline = session_build_parse_pipeline_or_throw(br, "Graph::build(input)");
  session_build_dump_pipeline_element_properties(pipeline);
  trace_step(Traits::trace_parsed());

  if (gst_enforce_names_enabled()) {
    enforce_names_contract(pipeline, br);
  }

  pipeline_internal::attach_rtp_jpeg_end_marker_probes(pipeline);
  attach_boundary_probes(pipeline, br.diag);
  attach_stage_timing_probes(pipeline, br.diag, stream_opt.enable_timings);
  attach_element_timing_probes(pipeline, br.diag, stream_opt.enable_timings);
  attach_element_flow_probes(pipeline, br.diag);
  session_build_attach_debug_detess_input_probes(pipeline);
  session_build_attach_debug_appsink_probes(pipeline);
  session_build_attach_debug_all_buffer_probes(pipeline);
  session_build_attach_debug_element_buffer_probes(pipeline);
  session_build_attach_encoded_caps_fixups(pipeline, build_nodes, name_transform);

  GstElement* sink = nullptr;
  if (has_sink) {
    const std::string appsink_name = apply_name_transform(name_transform, "mysink");
    sink = gst_bin_get_by_name(GST_BIN(pipeline), appsink_name.c_str());
    if (!sink) {
      maybe_dump_dot(pipeline, "build_input_missing_mysink");
      stop_and_unref(pipeline);
      session_build_throw_session_error_simple(error_codes::kPipelineShape,
                                               "Graph::build(input): appsink '" + appsink_name +
                                                   "' not found.\nPipeline:\n" + last_pipeline,
                                               "Add Output() as the last node.", last_pipeline);
    }
    session_build_configure_appsink_for_input_stream(sink, stream_opt);
    session_build_configure_appsink_allocation_preference(sink, nodes);
  }

  const std::string appsrc_name = apply_name_transform(name_transform, "mysrc");
  GstElement* appsrc = gst_bin_get_by_name(GST_BIN(pipeline), appsrc_name.c_str());
  if (!appsrc) {
    if (sink)
      gst_object_unref(sink);
    stop_and_unref(pipeline);
    session_build_throw_session_error_simple(error_codes::kPipelineShape,
                                             "Graph::build(input): appsrc '" + appsrc_name +
                                                 "' not found.\nPipeline:\n" + last_pipeline,
                                             "Add Input() as the first node.", last_pipeline);
  }

  SampleSpec spec = seed_spec;
  InputOptions src_opt = session_build_resolve_appsrc_options(normalized_input_opt, name_transform);
  const std::string first_effective_downstream_kind =
      infer_first_effective_downstream_kind(build_nodes);
  const auto requested = pipeline_internal::legacy_input_memory_target(src_opt);
  const auto planned = stream_opt.input_memory_target;
  const auto memory = pipeline_internal::resolve_input_memory(src_opt, build_nodes, planned);
  stream_opt.input_memory_target = memory.allocation;
  if (src_opt.payload_type == PayloadType::Auto) {
    src_opt.payload_type = input_type_from_media_type(seed_spec.media_type);
  }
  if (sync_mode && src_opt.pool_min_buffers == 1 && src_opt.pool_max_buffers == 2) {
    const int max_buffers = max_num_buffers_in_pipeline_local(last_pipeline);
    src_opt.pool_max_buffers = std::max(1, max_buffers);
  }

  const std::size_t bounded_estimate_bytes =
      static_cast<std::size_t>(session_build_estimate_frame_bytes_limit(src_opt, spec));
  const auto resolved_input_policy = pipeline_internal::resolve_graph_input_policy(
      src_opt, spec, stream_opt.max_input_bytes, bounded_estimate_bytes);
  stream_opt.shape_policy = resolved_input_policy.shape_policy;
  stream_opt.shape_limits = resolved_input_policy.shape_limits;
  stream_opt.max_input_bytes = resolved_input_policy.max_input_bytes_guard;
  stream_opt.byte_guard_origin = resolved_input_policy.byte_guard_origin;
  validate_shape_limits_or_throw(stream_opt.shape_limits, "Graph::build(input)");
  stream_opt.dynamic_capability =
      detect_dynamic_capability(nodes, src_opt, spec, stream_opt.shape_policy);
  stream_opt.allow_ingress_cvu_format_renegotiation = detect_allow_ingress_format_renegotiation(
      nodes, src_opt, spec, stream_opt.shape_policy, stream_opt.dynamic_capability);
  // Dynamic preprocessing accepts each image without waiting for a second size match.
  if (stream_opt.dynamic_capability ==
          InputStreamOptions::DynamicCapability::IngressDynamicCvuOnly ||
      (sync_mode &&
       stream_opt.dynamic_capability != InputStreamOptions::DynamicCapability::StaticOnly)) {
    stream_opt.stability_frames = 1;
  }
  stream_opt.require_device_visible_input = memory.require_device_visible_input;

  BuildAdaptationSummary adaptation;
  adaptation.shape_policy = shape_policy_name(stream_opt.shape_policy);
  adaptation.dynamic_capability = dynamic_capability_name(stream_opt.dynamic_capability);
  adaptation.seed_width = stream_opt.shape_limits.seed_width;
  adaptation.seed_height = stream_opt.shape_limits.seed_height;
  adaptation.seed_depth = stream_opt.shape_limits.seed_depth;
  adaptation.seed_width_origin = limit_origin_name(stream_opt.shape_limits.seed_width_origin);
  adaptation.seed_height_origin = limit_origin_name(stream_opt.shape_limits.seed_height_origin);
  adaptation.seed_depth_origin = limit_origin_name(stream_opt.shape_limits.seed_depth_origin);
  adaptation.max_width = stream_opt.shape_limits.max_width;
  adaptation.max_height = stream_opt.shape_limits.max_height;
  adaptation.max_depth = stream_opt.shape_limits.max_depth;
  adaptation.max_width_origin = limit_origin_name(stream_opt.shape_limits.max_width_origin);
  adaptation.max_height_origin = limit_origin_name(stream_opt.shape_limits.max_height_origin);
  adaptation.max_depth_origin = limit_origin_name(stream_opt.shape_limits.max_depth_origin);
  adaptation.allow_ingress_cvu_format_renegotiation =
      stream_opt.allow_ingress_cvu_format_renegotiation;

  {
    std::ostringstream detail;
    detail << "seed=" << adaptation.seed_width << "x" << adaptation.seed_height << "x"
           << adaptation.seed_depth << " max=" << adaptation.max_width << "x"
           << adaptation.max_height << "x" << adaptation.max_depth;
    add_build_adaptation_action(adaptation, "input_constraints", true, detail.str());
  }

  add_build_adaptation_action(adaptation, "dynamic_capability", true,
                              std::string("shape_policy=") + adaptation.shape_policy +
                                  " capability=" + adaptation.dynamic_capability);

  add_build_adaptation_action(
      adaptation, "format_renegotiation_gate", stream_opt.allow_ingress_cvu_format_renegotiation,
      stream_opt.allow_ingress_cvu_format_renegotiation
          ? "ingress raw format changes allowed for this graph"
          : "ingress format changes are rebuild-only for this graph",
      stream_opt.allow_ingress_cvu_format_renegotiation
          ? std::string()
          : "downstream output contract could not be proven stable for format changes");

  if (inputstream_debug_enabled_for_build()) {
    std::fprintf(stderr,
                 "[DBG] build(input) shape-policy=%d capability=%d allow-fmt-reneg=%d "
                 "seed=%dx%dx%d max=%dx%dx%d\n",
                 static_cast<int>(stream_opt.shape_policy),
                 static_cast<int>(stream_opt.dynamic_capability),
                 stream_opt.allow_ingress_cvu_format_renegotiation ? 1 : 0,
                 stream_opt.shape_limits.seed_width, stream_opt.shape_limits.seed_height,
                 stream_opt.shape_limits.seed_depth, stream_opt.shape_limits.max_width,
                 stream_opt.shape_limits.max_height, stream_opt.shape_limits.max_depth);
  }

  src_opt.max_bytes = resolve_appsrc_max_bytes(src_opt, spec);

  adaptation.max_input_bytes_guard = stream_opt.max_input_bytes;
  adaptation.byte_guard_origin = byte_guard_origin_name(stream_opt.byte_guard_origin);
  add_build_adaptation_action(
      adaptation, "byte_guard", true,
      std::string("max_input_bytes=") + std::to_string(stream_opt.max_input_bytes), std::string());

  add_build_adaptation_action(
      adaptation, "appsrc_caps_seed", src_opt.caps_override.empty(),
      src_opt.caps_override.empty() ? std::string("caps derived from resolved seed input")
                                    : std::string("caps_override=") + src_opt.caps_override,
      src_opt.caps_override.empty() ? std::string()
                                    : std::string("caps_override is authoritative"));

  {
    std::ostringstream detail;
    detail << "requested=" << pipeline_internal::input_memory_target_name(requested)
           << " transport=" << pipeline_internal::input_memory_target_name(memory.allocation)
           << " first_downstream=" << first_effective_downstream_kind;
    using pipeline_internal::InputMemoryTarget;
    const char* source = requested != InputMemoryTarget::Unspecified ? "legacy input override"
                         : planned != InputMemoryTarget::Unspecified ? "planned input target"
                                                                     : "downstream inference";
    add_build_adaptation_action(adaptation, "appsrc_memory_policy", true, detail.str(), source);
  }

  if (br.diag) {
    br.diag->has_build_adaptation = true;
    br.diag->build_adaptation = adaptation;
  }

  GstCaps* caps = nullptr;
  if (!src_opt.caps_override.empty()) {
    caps = gst_caps_from_string(src_opt.caps_override.c_str());
    if (!caps) {
      if (sink)
        gst_object_unref(sink);
      gst_object_unref(appsrc);
      stop_and_unref(pipeline);
      session_build_throw_session_error_simple(
          error_codes::kCaps,
          "Graph::build(input): invalid caps_override: " + src_opt.caps_override,
          "Provide a valid GstCaps string matching the input payload.", last_pipeline);
    }
  } else {
    caps = caps_from_spec(spec);
  }
  gst_app_src_set_caps(GST_APP_SRC(appsrc), caps);
  gst_caps_unref(caps);

  configure_appsrc(appsrc, src_opt);
  maybe_log_appsrc_state(appsrc);
  if (sink)
    maybe_log_appsink_state(sink);

  try {
    trace_step(Traits::trace_set_state_playing());
    set_state_or_throw(pipeline, GST_STATE_PLAYING, "Graph::build(input)", br.diag);
  } catch (...) {
    gst_object_unref(appsrc);
    if (sink)
      gst_object_unref(sink);
    stop_and_unref(pipeline);
    throw;
  }
  trace_step(Traits::trace_playing());
  maybe_log_pipeline_state(pipeline, Traits::pipeline_state_label());

  if (Traits::warn_pipeline_state() && inputstream_warn_or_debug_enabled_for_build()) {
    GstState cur = GST_STATE_VOID_PENDING;
    GstState pend = GST_STATE_VOID_PENDING;
    gst_element_get_state(pipeline, &cur, &pend, 0);
    if (cur < GST_STATE_PAUSED) {
      std::fprintf(stderr,
                   "[WARN] build(input): pipeline state is %s (pending %s); "
                   "streaming may stall until it reaches PAUSED/PLAYING.\n",
                   gst_element_state_get_name(cur), gst_element_state_get_name(pend));
    }
  }

  InputStream stream =
      InputStream::create(pipeline, appsrc, sink, spec, src_opt, stream_opt, br.diag, guard);
  install_input_contract_caps_change_callback(stream, build_nodes, spec);
  const int max_buffers = max_num_buffers_in_pipeline_local(last_pipeline);
  const bool want_preflight = resolve_startup_preflight(opt);
  const std::string pipeline_preflight_unsupported_reason =
      single_sample_preflight_unsupported_reason(pipeline, last_pipeline, stream_opt);
  const bool pipeline_preflight_supported = pipeline_preflight_unsupported_reason.empty();
  const bool input_preflight_supported = supports_single_sample_preflight_input(sample);
  const bool preflight_supported = pipeline_preflight_supported && input_preflight_supported;
  if (want_preflight && sink && preflight_supported) {
    if (sync_mode && max_buffers > 1) {
      if (inputstream_debug_enabled_for_build()) {
        std::fprintf(stderr, "[DBG] %s: skip preflight (sync, num-buffers=%d)\n",
                     Traits::debug_label(), max_buffers);
      }
    } else {
      if (inputstream_debug_enabled_for_build()) {
        std::fprintf(stderr, "[DBG] %s: preflight push/pull\n", Traits::debug_label());
      }
      trace_step(Traits::trace_preflight_start());
      try {
        Traits::run_preflight(stream, sample, opt.timeout_ms);
      } catch (const NeatError&) {
        throw;
      } catch (const std::exception& e) {
        try {
          session_build_throw_if_bus_error_local(pipeline, br.diag,
                                                 "Graph::build(input)_preflight");
        } catch (const NeatError&) {
          throw;
        }
        throw_preflight_failure("Graph::build(input)_preflight", last_pipeline, br.diag, e.what());
      }
      trace_step(Traits::trace_preflight_done());
    }
  } else if (want_preflight && !preflight_supported && inputstream_debug_enabled_for_build()) {
    if (!pipeline_preflight_supported) {
      std::fprintf(stderr, "[DBG] %s: skip preflight (%s)\n", Traits::debug_label(),
                   pipeline_preflight_unsupported_reason.empty()
                       ? "pipeline requires warmup"
                       : pipeline_preflight_unsupported_reason.c_str());
    }
  }

  trace_step(Traits::trace_done());
  return stream;
}

InputStream run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                      const std::shared_ptr<void>& guard, const void* owner,
                                      std::string& last_pipeline, const cv::Mat& sample,
                                      const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                      const NameTransform& name_transform, bool insert_queue2,
                                      int sync_num_buffers_override, bool sync_mode) {
  return run_input_stream_internal_typed(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                         name_transform, insert_queue2, sync_num_buffers_override,
                                         sync_mode);
}

InputStream run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                      const std::shared_ptr<void>& guard, const void* owner,
                                      std::string& last_pipeline,
                                      const simaai::neat::Tensor& sample,
                                      const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                      const NameTransform& name_transform, bool insert_queue2,
                                      int sync_num_buffers_override, bool sync_mode) {
  return run_input_stream_internal_typed(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                         name_transform, insert_queue2, sync_num_buffers_override,
                                         sync_mode);
}

InputStream run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                      const std::shared_ptr<void>& guard, const void* owner,
                                      std::string& last_pipeline, const Sample& sample,
                                      const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                      const NameTransform& name_transform, bool insert_queue2,
                                      int sync_num_buffers_override, bool sync_mode) {
  return run_input_stream_internal_typed(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                         name_transform, insert_queue2, sync_num_buffers_override,
                                         sync_mode);
}

template <typename InputT>
Sample run_sync_once_typed(Run& runner, const InputT& input, int timeout_ms) {
  if constexpr (std::is_same_v<std::decay_t<InputT>, cv::Mat>) {
    return sample_from_tensors(runner.run(std::vector<cv::Mat>{input}, timeout_ms));
  } else if constexpr (std::is_same_v<std::decay_t<InputT>, simaai::neat::Tensor>) {
    return sample_from_tensors(runner.run(TensorList{input}, timeout_ms));
  } else {
    Sample outputs = runner.run(Sample{input}, timeout_ms);
    if (outputs.empty()) {
      throw std::runtime_error("Graph::run(input): Sample run returned no outputs");
    }
    return std::move(outputs.front());
  }
}

bool is_run_timeout_exception(const std::exception& e) {
  const std::string_view msg = e.what();
  return msg.find("status=Timeout") != std::string_view::npos ||
         msg.find("timeout waiting for output") != std::string_view::npos;
}

template <typename CachePtrT, typename InputT>
Sample run_sync_prefill_typed(CachePtrT& run_cache, const InputT& input, int timeout_ms, int count,
                              bool allow_startup_lag) {
  Run& runner = run_cache->runner;
  Sample out;
  bool timed_out = false;
  bool saw_output = false;
  std::string last_timeout;
  int startup_lag_budget = allow_startup_lag ? std::max(1, count * 3) : 0;
  int target_pushes = std::max(1, count);
  for (int i = 0; i < target_pushes; ++i) {
    try {
      out = run_sync_once_typed(runner, input, timeout_ms);
      saw_output = true;
      continue;
    } catch (const std::exception& e) {
      if (!is_run_timeout_exception(e)) {
        throw;
      }
      timed_out = true;
      last_timeout = e.what();
    }

    if (startup_lag_budget > 0) {
      if (inputstream_debug_enabled_for_build()) {
        std::fprintf(stderr,
                     "[DBG] Graph::run(input): prefill startup-lag compensation "
                     "iteration=%d/%d remaining=%d\n",
                     i + 1, target_pushes, startup_lag_budget);
      }
      --startup_lag_budget;
      ++target_pushes;
      continue;
    }
    break;
  }

  if (!saw_output) {
    std::ostringstream oss;
    oss << "Graph::run(input): prefill stage produced no output" << " pushes=" << target_pushes
        << " timeout_ms=" << timeout_ms;
    if (!last_timeout.empty()) {
      oss << ": " << last_timeout;
    }
    const std::string last_err = runner.last_error();
    if (!last_err.empty()) {
      oss << ": " << last_err;
    }
    session_build_throw_session_error_simple(error_codes::kRuntimePull, oss.str(),
                                             "Inspect the attached GraphReport diagnostics.");
  }

  if (timed_out) {
    // Prefill may succeed with other submissions still unresolved.
    run_cache.reset();
  } else {
    run_cache->sync_prefill_warmed = true;
  }
  return out;
}

bool run_options_equal_for_cache_local(const RunOptions& a, const RunOptions& b) {
  const auto rail_options_equal = [](const PowerMonitorOptions& lhs,
                                     const PowerMonitorOptions& rhs) {
    if (lhs.enabled != rhs.enabled || lhs.sample_interval_ms != rhs.sample_interval_ms ||
        lhs.profile != rhs.profile || lhs.rails.size() != rhs.rails.size()) {
      return false;
    }
    for (std::size_t i = 0; i < lhs.rails.size(); ++i) {
      const auto& l = lhs.rails[i];
      const auto& r = rhs.rails[i];
      if (l.name != r.name || l.i2c_bus != r.i2c_bus || l.i2c_addr != r.i2c_addr ||
          l.page != r.page || l.vout_exponent != r.vout_exponent ||
          l.iout_exponent != r.iout_exponent || l.pout_exponent != r.pout_exponent) {
        return false;
      }
    }
    return true;
  };
  return a.preset == b.preset && a.queue_depth == b.queue_depth &&
         a.overflow_policy == b.overflow_policy && a.output_memory == b.output_memory &&
         a.input_timeout_ms == b.input_timeout_ms && a.startup_preflight == b.startup_preflight &&
         a.advanced.copy_input == b.advanced.copy_input &&
         a.advanced.max_input_bytes == b.advanced.max_input_bytes &&
         a.advanced.sync_num_buffers_override == b.advanced.sync_num_buffers_override &&
         rail_options_equal(a.power_monitor, b.power_monitor);
}

template <typename CachePtrT>
bool should_reuse_sync_cache(const CachePtrT& run_cache, RunInputKind kind, uint64_t nodes_version,
                             const RunOptions& run_opt, const CapKey& caps_key) {
  return run_cache && run_cache->input_kind == kind && run_cache->nodes_version == nodes_version &&
         run_options_equal_for_cache_local(run_cache->opt, run_opt) &&
         run_cache->caps_key == caps_key;
}

template <typename CachePtrT, typename FactoryT>
void replace_sync_cache_after_reset(CachePtrT& run_cache, FactoryT&& make_cache) {
  run_cache.reset();
  run_cache = std::forward<FactoryT>(make_cache)();
}

template <typename CachePtrT, typename BuildFn>
void rebuild_sync_cache(CachePtrT& run_cache, BuildFn& build_sync_runner, const CapKey& caps_key,
                        const RunOptions& run_opt, uint64_t nodes_version, RunInputKind kind) {
  replace_sync_cache_after_reset(run_cache, [&]() {
    pipeline_internal::ScopedSyncBuild sync_guard(true);
    using CacheType = typename std::decay_t<CachePtrT>::element_type;
    auto cache = std::make_unique<CacheType>();
    cache->runner = build_sync_runner(run_opt);
    cache->caps_key = caps_key;
    cache->opt = run_opt;
    cache->nodes_version = nodes_version;
    cache->input_kind = kind;
    return cache;
  });
}

template <typename InputT, typename NodesVersionT, typename CachePtrT, typename BuildFn>
Sample run_sync_cached_input(const std::vector<std::shared_ptr<Node>>& nodes,
                             NodesVersionT& nodes_version, std::string& last_pipeline,
                             CachePtrT& run_cache, const InputT& input, const RunOptions& opt,
                             RunInputKind kind, BuildFn&& build_sync_runner,
                             pipeline_internal::InputMemoryTarget planned_allocation =
                                 pipeline_internal::InputMemoryTarget::Unspecified) {
  // The Run comes from Graph::build, which takes the process's backend: on Dataflow, which never
  // starts GStreamer, nothing here needs it.
  if (simaai::neat::backend() != RunBackend::Dataflow) {
    gst_init_once();
  }

  enforce_caps_behavior(nodes, "Graph::run(input)");
  enforce_sink_last(nodes);
  enforce_push_run_mode(nodes, "Graph::run(input)");

  const Input* src_node = nullptr;
  require_input_appsrc(nodes, "Graph::run(input)", &src_node);

  const auto input_options = pipeline_internal::normalize_shape_bounds(src_node->options());
  const SampleSpec spec = [&] {
    if constexpr (std::is_same_v<std::decay_t<InputT>, cv::Mat>) {
      const auto memory =
          pipeline_internal::resolve_input_memory(input_options, nodes, planned_allocation);
      return infer_input_spec(input_options, input, "Graph::run(input)", memory.allocation);
    } else {
      return infer_input_spec(input_options, input, "Graph::run(input)");
    }
  }();
  const uint64_t version = nodes_version.load(std::memory_order_relaxed);
  const RunOptions run_opt = session_build_resolve_build_opt(RunMode::Sync, opt);
  const int timeout_ms = resolved_input_timeout_ms(run_opt);
  const bool reuse_cache =
      should_reuse_sync_cache(run_cache, kind, version, run_opt, spec.caps_key);

  if (session_sync_cache_debug_enabled()) {
    const bool cache_present = static_cast<bool>(run_cache);
    const bool cache_kind_match = cache_present && run_cache->input_kind == kind;
    const bool cache_version_match = cache_present && run_cache->nodes_version == version;
    const bool cache_opt_match =
        cache_present && run_options_equal_for_cache_local(run_cache->opt, run_opt);
    const bool cache_caps_match = cache_present && run_cache->caps_key == spec.caps_key;
    std::fprintf(
        stderr,
        "[sync-cache] pre kind=%s cache_present=%d reuse=%d nodes_version=%llu "
        "cache_nodes_version=%llu kind_match=%d version_match=%d opt_match=%d caps_match=%d "
        "timeout_ms=%d pipeline_len=%zu\n",
        run_input_kind_name(kind), cache_present ? 1 : 0, reuse_cache ? 1 : 0,
        static_cast<unsigned long long>(version),
        cache_present ? static_cast<unsigned long long>(run_cache->nodes_version) : 0ULL,
        cache_kind_match ? 1 : 0, cache_version_match ? 1 : 0, cache_opt_match ? 1 : 0,
        cache_caps_match ? 1 : 0, timeout_ms, last_pipeline.size());
  }

  if (!reuse_cache) {
    rebuild_sync_cache(run_cache, build_sync_runner, spec.caps_key, run_opt, version, kind);
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(stderr,
                   "[sync-cache] build_new kind=%s run_cache=%p runner_obj=%p nodes_version=%llu "
                   "sync_prefill_warmed=%d\n",
                   run_input_kind_name(kind),
                   run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
                   run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr,
                   static_cast<unsigned long long>(version),
                   run_cache && run_cache->sync_prefill_warmed ? 1 : 0);
    }
  } else if (session_sync_cache_debug_enabled()) {
    std::fprintf(
        stderr, "[sync-cache] reuse kind=%s run_cache=%p runner_obj=%p sync_prefill_warmed=%d\n",
        run_input_kind_name(kind), run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
        run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr,
        run_cache && run_cache->sync_prefill_warmed ? 1 : 0);
  }
  auto run_with_current_runner = [&]() -> Sample {
    const int max_buffers = max_num_buffers_in_pipeline_local(last_pipeline);
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(
          stderr,
          "[sync-cache] run kind=%s run_cache=%p runner_obj=%p max_buffers=%d timeout_ms=%d "
          "prefill_warmed=%d\n",
          run_input_kind_name(kind), run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
          run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr, max_buffers,
          timeout_ms, run_cache && run_cache->sync_prefill_warmed ? 1 : 0);
    }
    try {
      if (max_buffers > 1) {
        const bool allow_startup_lag = !run_cache->sync_prefill_warmed;
        return run_sync_prefill_typed(run_cache, input, timeout_ms, max_buffers, allow_startup_lag);
      }
      run_cache->sync_prefill_warmed = true;
      return run_sync_once_typed(run_cache->runner, input, timeout_ms);
    } catch (...) {
      // A failed call may still produce output; it must not satisfy the next call.
      run_cache.reset();
      throw;
    }
  };

  try {
    return run_with_current_runner();
  } catch (const NeatError&) {
    if (!reuse_cache) {
      throw;
    }
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(
          stderr,
          "[sync-cache] rebuild_after_session_error kind=%s old_run_cache=%p old_runner_obj=%p\n",
          run_input_kind_name(kind), run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
          run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr);
    }
    if (inputstream_debug_enabled_for_build()) {
      std::fprintf(stderr,
                   "[DBG] Graph::run(input): cached sync runner failed; rebuilding and retrying\n");
    }
    rebuild_sync_cache(run_cache, build_sync_runner, spec.caps_key, run_opt, version, kind);
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(stderr, "[sync-cache] rebuilt kind=%s new_run_cache=%p new_runner_obj=%p\n",
                   run_input_kind_name(kind),
                   run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
                   run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr);
    }
    return run_with_current_runner();
  } catch (const std::exception&) {
    if (!reuse_cache) {
      throw;
    }
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(
          stderr,
          "[sync-cache] rebuild_after_std_exception kind=%s old_run_cache=%p old_runner_obj=%p\n",
          run_input_kind_name(kind), run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
          run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr);
    }
    if (inputstream_debug_enabled_for_build()) {
      std::fprintf(stderr, "[DBG] Graph::run(input): cached sync runner std::exception; "
                           "rebuilding and retrying\n");
    }
    rebuild_sync_cache(run_cache, build_sync_runner, spec.caps_key, run_opt, version, kind);
    if (session_sync_cache_debug_enabled()) {
      std::fprintf(stderr, "[sync-cache] rebuilt kind=%s new_run_cache=%p new_runner_obj=%p\n",
                   run_input_kind_name(kind),
                   run_cache ? static_cast<void*>(run_cache.get()) : nullptr,
                   run_cache ? static_cast<void*>(std::addressof(run_cache->runner)) : nullptr);
    }
    return run_with_current_runner();
  }
}

} // namespace

namespace session_test {

Sample run_sync_prefill_for_test(Run& runner, const Tensor& input, int timeout_ms, int count,
                                 bool warmed) {
  struct Cache {
    Run runner;
    bool sync_prefill_warmed = false;
  };
  auto cache = std::make_unique<Cache>();
  cache->runner = std::move(runner);
  Sample output = run_sync_prefill_typed(cache, input, timeout_ms, count, !warmed);
  if (cache) {
    runner = std::move(cache->runner);
  }
  return output;
}

std::vector<std::string> sync_cache_rebuild_events_for_test(bool fail_build) {
  struct Probe {
    std::vector<std::string>* events = nullptr;
    std::string label;
    ~Probe() {
      events->push_back(label + "-release");
    }
  };

  std::vector<std::string> events;
  {
    auto cache = std::make_unique<Probe>();
    cache->events = &events;
    cache->label = "old";
    try {
      replace_sync_cache_after_reset(cache, [&]() {
        events.push_back("build");
        if (fail_build) {
          throw std::runtime_error("injected sync cache build failure");
        }
        auto replacement = std::make_unique<Probe>();
        replacement->events = &events;
        replacement->label = "new";
        return replacement;
      });
    } catch (const std::runtime_error&) {
      events.push_back("throw");
    }
  }
  return events;
}

pipeline_internal::InputMemoryResolution
resolve_input_memory_for_test(const InputOptions& options,
                              const std::vector<std::shared_ptr<Node>>& nodes) {
  return pipeline_internal::resolve_input_memory(options, nodes);
}

} // namespace session_test

std::optional<OutputTensorOverride> build_public_terminal_output_override_with_fallback(
    const pipeline_internal::sima::SimaPluginStaticManifest& manifest,
    const pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector& endpoint,
    std::string* error) {
  std::string strict_error;
  pipeline_internal::terminal_output_contract::OutputOverrideFailureReason strict_reason =
      pipeline_internal::terminal_output_contract::OutputOverrideFailureReason::None;
  auto override = pipeline_internal::terminal_output_contract::build_output_override_from_manifest(
      manifest, endpoint, &strict_error, &strict_reason);
  if (override.has_value()) {
    if (error) {
      error->clear();
    }
    return override;
  }
  if (endpoint.terminal_stage_key.empty()) {
    if (error) {
      *error = strict_error;
    }
    return std::nullopt;
  }

  // The upstream node identity may be a container hint (for example a
  // ModelFragment label such as "infer") rather than a rendered StageStaticSpec.
  // Only those explicitly container-like terminals may fall back to an unhinted
  // manifest scan.  Concrete terminal plugins (boxdecode, argmax, CustomNode,
  // etc.) must fail closed so we never publish an upstream MLA contract in place
  // of the actual terminal plugin payload.
  if (strict_reason != pipeline_internal::terminal_output_contract::OutputOverrideFailureReason::
                           UnresolvedTerminalStageKey ||
      !endpoint.allow_unresolved_terminal_stage_fallback) {
    if (error) {
      *error = strict_error;
    }
    return std::nullopt;
  }

  auto fallback_endpoint = endpoint;
  fallback_endpoint.terminal_stage_key.clear();
  fallback_endpoint.terminal_stage_key_required = false;
  fallback_endpoint.allow_unresolved_terminal_stage_fallback = false;
  std::string fallback_error;
  pipeline_internal::terminal_output_contract::OutputOverrideFailureReason fallback_reason =
      pipeline_internal::terminal_output_contract::OutputOverrideFailureReason::None;
  auto fallback = pipeline_internal::terminal_output_contract::build_output_override_from_manifest(
      manifest, fallback_endpoint, &fallback_error, &fallback_reason);
  if (fallback.has_value()) {
    if (error) {
      error->clear();
    }
    return fallback;
  }
  if (error) {
    *error = fallback_error.empty() ? strict_error : fallback_error;
  }
  return std::nullopt;
}

void session_build_apply_input_contract(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const Sample& sample) {
  apply_input_contract_to_nodes(nodes, input_contract_from_input(sample));
}

void session_build_validate_seed(const std::vector<std::shared_ptr<Node>>& nodes,
                                 const InputOptions& input, const Sample& seed) {
  const InputOptions options = pipeline_internal::normalize_shape_bounds(input);
  const SampleSpec spec = infer_input_spec(options, seed, "Graph::build(input)");
  session_build_validate_model_image(
      nodes, pipeline_internal::complete_input_options_from_seed_spec(options, spec));
  validate_inference_only_ingress_or_throw(nodes, spec);
  validate_shape_limits_or_throw(pipeline_internal::resolve_shape_limits(options, spec),
                                 "Graph::build(input)");
}

void session_build_apply_derived_input_contracts(std::vector<std::shared_ptr<Node>>* nodes) {
  if (!nodes || nodes->empty()) {
    return;
  }
  for (std::size_t i = 1; i < nodes->size(); ++i) {
    auto* configurable = dynamic_cast<InputContractConfigurable*>((*nodes)[i].get());
    if (!configurable) {
      continue;
    }

    const std::vector<std::shared_ptr<Node>> upstream_nodes(nodes->begin(), nodes->begin() + i);
    OutputSpec upstream_spec;
    try {
      upstream_spec = derive_output_spec(upstream_nodes, {});
    } catch (...) {
      continue;
    }

    if (upstream_spec.width <= 0 || upstream_spec.height <= 0 || upstream_spec.format.empty()) {
      continue;
    }

    InputContract contract;
    contract.payload_type = upstream_spec.payload_type != PayloadType::Auto
                                ? upstream_spec.payload_type
                                : payload_type_from_media_type(upstream_spec.media_type);
    contract.media_type = upstream_spec.media_type;
    contract.format = upstream_spec.format;
    contract.dtype = upstream_spec.dtype;
    contract.layout = upstream_spec.layout;
    contract.width = upstream_spec.width;
    contract.height = upstream_spec.height;
    contract.depth = upstream_spec.depth;

    std::string err;
    configurable->apply_input_contract(contract, &err);
    if (!err.empty()) {
      throw std::runtime_error(err);
    }
  }

  // Specializers are immutable build-local clones.  Start from an unknown
  // boundary so this legacy materialization path cannot specialize from a
  // transient first sample; explicit source/caps Nodes still propagate facts.
  const bool has_specializer = std::any_of(nodes->begin(), nodes->end(), [](const auto& node) {
    return node && pipeline_internal::node_has_input_spec_specialization(*node);
  });
  if (has_specializer) {
    const auto context = pipeline_internal::discover_input_spec_specialization_context();
    auto specialized = pipeline_internal::specialize_pipeline_nodes_for_input(*nodes, {}, context);
    *nodes = std::move(specialized.nodes);
  }
}

Run Graph::build(const std::vector<cv::Mat>& inputs, const RunOptions& opt) {
  return build_seeded_internal(inputs, RunMode::Async, opt);
}

Run Graph::build(const TensorList& inputs, const RunOptions& opt) {
  if (!pipeline_internal::env_bool("SIMA_ALLOW_CROSS_RUN_GSTSAMPLE_PUSH", false)) {
    Sample sample = sample_from_tensors(inputs);
    if (pipeline_internal::sample_has_device_gstsample_producer_lifetime(
            sample, /*require_expired=*/false)) {
      std::string reason;
      if (!pipeline_internal::sample_has_transferable_zero_copy_loan(sample, &reason)) {
        throw std::runtime_error(
            pipeline_internal::cross_run_zero_copy_sample_error("Graph::build(tensors)") +
            (reason.empty() ? std::string{} : " Reason: " + reason + "."));
      }
    }
  }
  return build_seeded_internal(inputs, RunMode::Async, opt);
}

Run Graph::build(const Sample& inputs, const RunOptions& opt) {
  if (!pipeline_internal::env_bool("SIMA_ALLOW_CROSS_RUN_GSTSAMPLE_PUSH", false) &&
      pipeline_internal::sample_has_device_gstsample_producer_lifetime(inputs,
                                                                       /*require_expired=*/false)) {
    std::string reason;
    if (!pipeline_internal::sample_has_transferable_zero_copy_loan(inputs, &reason)) {
      throw std::runtime_error(
          pipeline_internal::cross_run_zero_copy_sample_error("Graph::build(sample)") +
          (reason.empty() ? std::string{} : " Reason: " + reason + "."));
    }
  }
  return build_seeded_internal(inputs, RunMode::Async, opt);
}

Run Graph::build_seeded_internal(const std::vector<cv::Mat>& inputs, RunMode mode,
                                 const RunOptions& opt) {
  // The process's backend first: a Run on Dataflow never initializes GStreamer.
  if (auto core =
          runtime::DataflowGraphAccess::build(*this, opt, mode, inputs, "Graph::build(inputs)")) {
    return Run(std::move(core));
  }
  const pipeline_internal::ScopedBuildTiming timing(
      "Graph::build", "kind=cv::Mat inputs=" + std::to_string(inputs.size()));
  pipeline_internal::ux::ScopedVerboseContext verbose_ctx(opt_.verbose);
  pipeline_internal::ux::ProgressReporter progress(opt_.verbose, 4);
  progress.step("Initializing runtime...");
  session_build_init_gstreamer();
  require_nonempty_images(inputs, "Graph::build(inputs)");
  if (composition_ && !composition_->is_linear()) {
    progress.step("Building graph...");
    runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, std::nullopt);
    progress.step("Preparing input stream...");
    Sample seed =
        connected_seed_from_images(plan, inputs, input_route_processor_, "Graph::build(inputs)");
    progress.step("Starting pipeline...");
    runtime::RunCoreStartOptions start_opt;
    start_opt.run_options = opt;
    start_opt.mode = mode;
    start_opt.graph_options =
        runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
    start_opt.seed = std::move(seed);
    start_opt.guard = guard_;
    start_opt.input_route_processor = input_route_processor_;
    start_opt.last_pipeline = &last_pipeline_;
    start_opt.owner = this;
    start_opt.allow_startup_preflight = true;
    auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
    progress.done("Graph ready");
    return Run(std::move(core));
  }
  const auto nodes = linear_nodes_snapshot("Graph::build(inputs)");
  const BuildInputContext ctx = session_build_prepare_build_input_context(nodes, opt_, mode, opt);
  progress.step("Preparing input stream...");
  const InputOptions src_opt =
      linear_seed_input_options(composition_view_for_internal_compile(), *ctx.src_node);
  const auto memory = pipeline_internal::resolve_input_memory(
      src_opt, nodes, composition_->vertices.front().input_allocation);
  if (!input_options_expect_tensor_media(src_opt) && inputs.size() != 1U) {
    throw std::runtime_error("Graph::build(inputs): raw-image ingress supports exactly one "
                             "cv::Mat per inference item");
  }
  TensorList tensors =
      tensor_list_from_mats(inputs, src_opt, "Graph::build(inputs)", memory.allocation);
  Sample seed = input_route_processor_
                    ? input_route_processor_->process_tensors(tensors, "Graph::build(inputs)")
                    : pipeline_internal::sample_from_tensors_for_input(tensors, src_opt);
  progress.step("Building graph...");
  runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, seed);
  runtime::RunCoreStartOptions start_opt;
  start_opt.run_options = opt;
  start_opt.mode = mode;
  start_opt.graph_options =
      runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
  start_opt.seed = std::move(seed);
  start_opt.guard = guard_;
  start_opt.input_route_processor = input_route_processor_;
  start_opt.last_pipeline = &last_pipeline_;
  start_opt.owner = this;
  start_opt.allow_startup_preflight = true;
  auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
  progress.done("Graph ready");
  return Run(std::move(core));
}

Run Graph::build_seeded_internal(const TensorList& inputs, RunMode mode, const RunOptions& opt) {
  // The process's backend first: a Run on Dataflow never initializes GStreamer.
  if (auto core =
          runtime::DataflowGraphAccess::build(*this, opt, mode, inputs, "Graph::build(inputs)")) {
    return Run(std::move(core));
  }
  const pipeline_internal::ScopedBuildTiming timing(
      "Graph::build", "kind=TensorList inputs=" + std::to_string(inputs.size()));
  pipeline_internal::ux::ScopedVerboseContext verbose_ctx(opt_.verbose);
  pipeline_internal::ux::ProgressReporter progress(opt_.verbose, 4);
  progress.step("Initializing runtime...");
  session_build_init_gstreamer();
  if (inputs.empty()) {
    throw std::runtime_error("Graph::build(inputs): empty tensor list");
  }
  if (composition_ && !composition_->is_linear()) {
    progress.step("Building graph...");
    runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, std::nullopt);
    progress.step("Preparing input stream...");
    Sample seed =
        connected_seed_from_tensors(plan, inputs, input_route_processor_, "Graph::build(inputs)");
    progress.step("Starting pipeline...");
    runtime::RunCoreStartOptions start_opt;
    start_opt.run_options = opt;
    start_opt.mode = mode;
    start_opt.graph_options =
        runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
    start_opt.seed = std::move(seed);
    start_opt.guard = guard_;
    start_opt.input_route_processor = input_route_processor_;
    start_opt.last_pipeline = &last_pipeline_;
    start_opt.owner = this;
    start_opt.allow_startup_preflight = true;
    auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
    progress.done("Graph ready");
    return Run(std::move(core));
  }
  const auto nodes = linear_nodes_snapshot("Graph::build(inputs)");
  progress.step("Preparing input stream...");
  const Input* explicit_input = first_input_node(nodes);
  InputOptions src_opt;
  if (explicit_input) {
    src_opt = linear_seed_input_options(composition_view_for_internal_compile(), *explicit_input);
  }
  Sample seed = input_route_processor_
                    ? input_route_processor_->seed_tensors(inputs, "Graph::build(inputs)")
                    : pipeline_internal::sample_from_tensors_for_input(inputs, src_opt);
  progress.step("Building graph...");
  runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, seed);
  runtime::RunCoreStartOptions start_opt;
  start_opt.run_options = opt;
  start_opt.mode = mode;
  start_opt.graph_options =
      runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
  start_opt.seed = std::move(seed);
  start_opt.guard = guard_;
  start_opt.input_route_processor = input_route_processor_;
  start_opt.last_pipeline = &last_pipeline_;
  start_opt.owner = this;
  start_opt.allow_startup_preflight = true;
  auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
  progress.done("Graph ready");
  return Run(std::move(core));
}

Run Graph::build_seeded_internal(const Sample& inputs, RunMode mode, const RunOptions& opt) {
  // The process's backend first: a Run on Dataflow never initializes GStreamer.
  if (auto core =
          runtime::DataflowGraphAccess::build(*this, opt, mode, inputs, "Graph::build(inputs)")) {
    return Run(std::move(core));
  }
  const pipeline_internal::ScopedBuildTiming timing(
      "Graph::build", "kind=Sample inputs=" + std::to_string(inputs.size()));
  pipeline_internal::ux::ScopedVerboseContext verbose_ctx(opt_.verbose);
  pipeline_internal::ux::ProgressReporter progress(opt_.verbose, 4);
  progress.step("Initializing runtime...");
  session_build_init_gstreamer();
  if (inputs.empty()) {
    throw std::runtime_error("Graph::build(inputs): empty sample list");
  }
  if (composition_ && !composition_->is_linear()) {
    progress.step("Building graph...");
    runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, std::nullopt);
    progress.step("Preparing input stream...");
    Sample seed =
        connected_seed_from_samples(plan, inputs, input_route_processor_, "Graph::build(inputs)");
    progress.step("Starting pipeline...");
    runtime::RunCoreStartOptions start_opt;
    start_opt.run_options = opt;
    start_opt.mode = mode;
    start_opt.graph_options =
        runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
    start_opt.seed = std::move(seed);
    start_opt.guard = guard_;
    start_opt.input_route_processor = input_route_processor_;
    start_opt.last_pipeline = &last_pipeline_;
    start_opt.owner = this;
    start_opt.allow_startup_preflight = true;
    auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
    progress.done("Graph ready");
    return Run(std::move(core));
  }
  progress.step("Preparing input stream...");
  Sample seed = input_route_processor_
                    ? input_route_processor_->seed_samples(inputs, "Graph::build(inputs)")
                    : inputs.front();
  progress.step("Building graph...");
  runtime::ExecutionGraphPlan plan = runtime::compile_public_graph(*this, opt, seed);
  runtime::RunCoreStartOptions start_opt;
  start_opt.run_options = opt;
  start_opt.mode = mode;
  start_opt.graph_options =
      runtime::graph_runtime_options_from_run_options(opt, opt_.verbose, mode);
  start_opt.seed = std::move(seed);
  start_opt.guard = guard_;
  start_opt.input_route_processor = input_route_processor_;
  start_opt.last_pipeline = &last_pipeline_;
  start_opt.owner = this;
  start_opt.allow_startup_preflight = true;
  auto core = runtime::RunCore::start(std::move(plan), std::move(start_opt));
  progress.done("Graph ready");
  return Run(std::move(core));
}

TensorList Graph::run(const std::vector<cv::Mat>& inputs, const RunOptions& opt) {
  require_nonempty_images(inputs, "Graph::run(inputs)");
  for (const auto& input : inputs)
    validate_public_input(input, InputOptions{}, InputStreamOptions{}, "Graph::run(inputs)");
  if (composition_ && !composition_->is_linear()) {
    Run runner = build(opt);
    return runner.run(inputs, resolved_input_timeout_ms(opt));
  }
  if (inputs.size() == 1U) {
    const auto nodes = linear_nodes_snapshot("Graph::run(inputs)");
    const auto planned_allocation = nodes.empty()
                                        ? pipeline_internal::InputMemoryTarget::Unspecified
                                        : composition_->vertices.front().input_allocation;
    Sample out = run_sync_cached_input(
        nodes, nodes_version_, last_pipeline_, run_cache_, inputs.front(), opt, RunInputKind::Mat,
        [this, &input = inputs.front()](const RunOptions& run_opt) {
          return build_seeded_internal(std::vector<cv::Mat>{input}, RunMode::Sync, run_opt);
        },
        planned_allocation);
    return tensors_from_sample(std::move(out), false);
  }
  Run runner = build_seeded_internal(inputs, RunMode::Sync, opt);
  return runner.run(inputs, resolved_input_timeout_ms(opt));
}

TensorList Graph::run(const TensorList& inputs, const RunOptions& opt) {
  if (inputs.empty()) {
    throw std::runtime_error("Graph::run(inputs): empty tensor list");
  }
  if (composition_ && !composition_->is_linear()) {
    Run runner = build(opt);
    return runner.run(inputs, resolved_input_timeout_ms(opt));
  }
  if (inputs.size() == 1U) {
    const auto nodes = linear_nodes_snapshot("Graph::run(inputs)");
    Sample out = run_sync_cached_input(
        nodes, nodes_version_, last_pipeline_, run_cache_, inputs.front(), opt,
        RunInputKind::Tensor, [this, &input = inputs.front()](const RunOptions& run_opt) {
          return build_seeded_internal(TensorList{input}, RunMode::Sync, run_opt);
        });
    return tensors_from_sample(std::move(out), false);
  }
  Run runner = build_seeded_internal(inputs, RunMode::Sync, opt);
  return runner.run(inputs, resolved_input_timeout_ms(opt));
}

Sample Graph::run(const Sample& inputs, const RunOptions& opt) {
  if (inputs.empty()) {
    throw std::runtime_error("Graph::run(inputs): empty sample list");
  }
  if (composition_ && !composition_->is_linear()) {
    Run runner = build(opt);
    return runner.run(inputs, resolved_input_timeout_ms(opt));
  }
  if (inputs.size() == 1U) {
    const auto nodes = linear_nodes_snapshot("Graph::run(inputs)");
    Sample out = run_sync_cached_input(
        nodes, nodes_version_, last_pipeline_, run_cache_, inputs.front(), opt,
        RunInputKind::Sample, [this, &input = inputs.front()](const RunOptions& run_opt) {
          return build_seeded_internal(Sample{input}, RunMode::Sync, run_opt);
        });
    return Sample{std::move(out)};
  }
  Run runner = build_seeded_internal(inputs, RunMode::Sync, opt);
  return runner.run(inputs, resolved_input_timeout_ms(opt));
}

RunOptions session_build_apply_run_defaults(const RunOptions& opt, const GraphOptions& sess_opt) {
  (void)sess_opt;
  return opt;
}

RunOptions session_build_resolve_build_opt(RunMode mode, const RunOptions& opt) {
  return resolve_build_opt(mode, opt);
}

bool session_build_should_insert_async_queue2(RunMode mode, const RunOptions& opt) {
  return should_insert_async_queue2(mode, opt);
}

InputStreamOptions session_build_make_stream_options(const RunOptions& opt, RunMode mode,
                                                     OutputPlacement placement,
                                                     const std::string& output_name) {
  return make_stream_options(opt, mode, placement, output_name);
}

std::shared_ptr<const pipeline_internal::SegmentBuildPlan>
session_build_segment_plan(const std::function<void()>& build) {
  std::shared_ptr<const pipeline_internal::SegmentBuildPlan> plan;
  std::shared_ptr<const pipeline_internal::SegmentBuildPlan>* const outer = t_segment_plan;
  const SessionBuildWithoutGstreamer without_gstreamer;
  t_segment_plan = &plan;
  try {
    build();
  } catch (...) {
    t_segment_plan = outer;
    if (!plan) {
      throw;
    }
    return plan;
  }
  t_segment_plan = outer;
  return plan;
}

bool session_build_recording_segment_plan() noexcept {
  return t_segment_plan != nullptr;
}

namespace {
thread_local bool t_without_gstreamer = false;
} // namespace

SessionBuildWithoutGstreamer::SessionBuildWithoutGstreamer() noexcept
    : outer_(t_without_gstreamer) {
  t_without_gstreamer = true;
}

SessionBuildWithoutGstreamer::~SessionBuildWithoutGstreamer() {
  t_without_gstreamer = outer_;
}

bool session_build_without_gstreamer() noexcept {
  return t_without_gstreamer;
}

void session_build_init_gstreamer() {
  if (t_without_gstreamer) {
    pipeline_internal::ux::install_device_log_filters();
    return;
  }
  gst_init_once();
}

bool session_build_startup_preflight(const RunOptions& opt, RunMode mode, int* timeout_ms) {
  const InputStreamOptions stream_opt = make_stream_options(opt, mode, OutputPlacement::Auto, {});
  if (timeout_ms) {
    *timeout_ms = stream_opt.timeout_ms;
  }
  return resolve_startup_preflight(stream_opt);
}

void session_build_finalize_public_zero_copy_holder_loan_credits(InputStreamOptions& stream_opt) {
  finalize_public_zero_copy_holder_loan_credits(stream_opt);
}

void session_build_tune_internal_zero_copy_holder_window(InputStreamOptions& stream_opt,
                                                         std::size_t edge_queue,
                                                         bool graph_internal_output) {
  if (!graph_internal_output || !stream_opt.holder_loan_credits_auto ||
      (stream_opt.copy_output && !stream_opt.preserve_framework_output)) {
    return;
  }
  if (edge_queue == 0) {
    edge_queue = 256;
  }
  const int edge_window =
      static_cast<int>(std::min<std::size_t>(edge_queue, static_cast<std::size_t>(INT_MAX)));
  stream_opt.holder_loan_sample_window =
      std::max(stream_opt.holder_loan_sample_window, std::max(1, edge_window));
  stream_opt.holder_loan_credits =
      stream_opt.holder_loan_sample_window * std::max(1, stream_opt.holder_loan_per_sample_arity);
}

void session_build_reserve_kernel_runner_outputs(BuildResult& build,
                                                 const InputStreamOptions& stream_opt) {
  // Source-driven graphs also retain arenas downstream, even without an appsink.
  // Reserve the same bounded frame window without increasing execution slots.
  const auto retained_samples =
      stream_opt.copy_output && !stream_opt.preserve_framework_output
          ? 0U
          : static_cast<std::size_t>(std::max(1, stream_opt.holder_loan_sample_window));
  auto output_budget = pipeline_internal::sima::kernel_runner_output_pool_capacity(
      build.kernel_runner_capacity, retained_samples);
  if (const auto* error = std::get_if<simaai::scheduler::client::Error>(&output_budget))
    throw std::runtime_error("Graph::build: " + error->field + ": " + error->message);
  build.kernel_runner_output_pool_capacity =
      std::max(build.kernel_runner_output_pool_capacity, std::get<std::size_t>(output_budget));
}

void session_build_maybe_enable_rtsp_appsink_drop(InputStreamOptions& stream_opt,
                                                  const std::vector<std::shared_ptr<Node>>& nodes) {
  maybe_enable_rtsp_appsink_drop(stream_opt, nodes);
}

std::vector<DecoderQueueLowering>
session_build_camera_decoder_queue_plan(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const InputStreamOptions& stream_opt, int run_queue_depth,
                                        const GraphOptions* sess_opt) {
  // Decision 70 is about cameras: a file or another paced source keeps today's pipeline (the
  // application paces the decoder and receives every frame).
  if (!has_rtsp_input_nodes(nodes))
    return {};
  return plan_decoder_queue_lowering(nodes, stream_opt, run_queue_depth, sess_opt);
}

void session_build_maybe_enable_rtsp_appsink_drop(
    InputStreamOptions& stream_opt, const std::vector<std::shared_ptr<Node>>& consumer_nodes,
    const std::vector<std::vector<std::shared_ptr<Node>>>& branch_nodes) {
  // A fused RTSP source lives in branch_nodes while its public Output lives in
  // consumer_nodes.  Decide ownership once from the consumer before walking
  // branches, otherwise a branch without Output would overwrite that public
  // terminal contract.
  if (graph_build_internal::explicit_public_terminal_output(stream_opt, consumer_nodes)) {
    return;
  }
  maybe_enable_rtsp_appsink_drop(stream_opt, consumer_nodes);
  for (const auto& nodes : branch_nodes) {
    maybe_enable_rtsp_appsink_drop(stream_opt, nodes);
  }
}

pipeline_internal::terminal_output_contract::PublicOutputEndpointSelector
session_build_public_output_endpoint_selector(const std::vector<std::shared_ptr<Node>>& nodes) {
  // Auto outputs historically selected tensors by label at the public boundary.
  return public_output_endpoint_selector_local(nodes, /*for_delivery=*/true);
}

void session_build_configure_output_storage(BuildResult& build,
                                            const std::vector<std::shared_ptr<Node>>& nodes,
                                            const InputStreamOptions& stream_opt,
                                            std::span<const std::string> compatible_output_names) {
  if (graph_build_internal::explicit_public_terminal_output(stream_opt, nodes) ||
      stream_opt.output_placement == OutputPlacement::DSP)
    build.public_output_endpoint =
        public_output_endpoint_selector_local(nodes, /*for_delivery=*/false);
  build.output_placement = stream_opt.output_placement;
  build.public_output_name = nodes.empty() ? std::string{} : nodes.back()->user_label();
  build.compatible_output_names.assign(compatible_output_names.begin(),
                                       compatible_output_names.end());
}

BuildInputContext
session_build_prepare_build_input_context(const std::vector<std::shared_ptr<Node>>& nodes,
                                          const GraphOptions& sess_opt, RunMode mode,
                                          const RunOptions& opt, bool public_output_contract) {
  return prepare_build_input_context(nodes, sess_opt, mode, opt, public_output_contract);
}

InputStream
session_build_run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const std::shared_ptr<void>& guard, const void* owner,
                                        std::string& last_pipeline, const cv::Mat& sample,
                                        const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                        const NameTransform& name_transform, bool insert_queue2,
                                        int sync_num_buffers_override, bool sync_mode) {
  return run_input_stream_internal(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                   name_transform, insert_queue2, sync_num_buffers_override,
                                   sync_mode);
}

InputStream session_build_run_input_stream_internal(
    const std::vector<std::shared_ptr<Node>>& nodes, const std::shared_ptr<void>& guard,
    const void* owner, std::string& last_pipeline, const simaai::neat::Tensor& sample,
    const GraphOptions& sess_opt, const InputStreamOptions& opt,
    const NameTransform& name_transform, bool insert_queue2, int sync_num_buffers_override,
    bool sync_mode) {
  return run_input_stream_internal(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                   name_transform, insert_queue2, sync_num_buffers_override,
                                   sync_mode);
}

InputStream
session_build_run_input_stream_internal(const std::vector<std::shared_ptr<Node>>& nodes,
                                        const std::shared_ptr<void>& guard, const void* owner,
                                        std::string& last_pipeline, const Sample& sample,
                                        const GraphOptions& sess_opt, const InputStreamOptions& opt,
                                        const NameTransform& name_transform, bool insert_queue2,
                                        int sync_num_buffers_override, bool sync_mode) {
  return run_input_stream_internal(nodes, guard, owner, last_pipeline, sample, sess_opt, opt,
                                   name_transform, insert_queue2, sync_num_buffers_override,
                                   sync_mode);
}

} // namespace simaai::neat
