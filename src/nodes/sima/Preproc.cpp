#include "nodes/sima/Preproc.h"
#include "contracts/ConfigurationError.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "nodes/sima/internal/ResizeInterpolation.h"

#include "builder/InputContractConfigurable.h"
#include "builder/NextCpuPolicy.h"
#include "model/internal/ModelInternal.h"
#include "model/internal/ModelRouteRetarget.h"
#include "model/internal/ModelManagedPreprocEnvelope.h"
#include "model/internal/ModelPack.h"
#include "gst/GstHelpers.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/sima/stagesemantics/ProcessCvuStageSemantics.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {
using pipeline_internal::upper_copy;

using json = nlohmann::json;

struct Preproc::PreprocConfigHolder {
  json config;
  bool has_config = false;
  std::shared_ptr<const internal::ImageTransformPolicy> image_transform;
};

const internal::ImageTransformPolicy* internal::ImageTransformAccess::policy(const Preproc& node) {
  return node.config_holder_ ? node.config_holder_->image_transform.get() : nullptr;
}
void internal::ImageTransformAccess::set_policy(
    Preproc& node, std::shared_ptr<const internal::ImageTransformPolicy> policy) {
  if (!node.config_holder_ || node.config_holder_->has_config ||
      node.config_holder_->image_transform)
    throw std::logic_error("Image transform policy must be installed once before materialization");
  node.config_holder_->image_transform = std::move(policy);
}

namespace {

// A Preproc step with patches publishes a rank-2 table, which has no channel axis to complete.
bool publishes_patch_table(const Preproc& node) {
  const auto* policy = internal::ImageTransformAccess::policy(node);
  return policy && policy->step && policy->step->patches;
}

int channels_from_format(const std::string& fmt, int fallback) {
  if (!fmt.empty()) {
    const std::string up = upper_copy(fmt);
    if (up == "YUYV" || up == "YUY2")
      return 2;
    if (up == "GRAY" || up == "GRAY8")
      return 1;
    if (up == "RGB" || up == "BGR" || up == "NV12" || up == "I420")
      return 3;
  }
  return (fallback > 0) ? fallback : 3;
}

std::string processcvu_image_type_token(const std::string& fmt) {
  const std::string up = upper_copy(fmt);
  return (up == "GRAY8") ? std::string("GRAY") : up;
}

std::string preproc_next_cpu_wire_name(std::string target) {
  target = upper_copy(std::move(target));
  // The backend next_cpu field uses APU and CVU.
  if (target == "CPU")
    return next_cpu_value(NextCpuDomain::CPU).cpu_str;
  if (target == "DSP")
    return next_cpu_value(NextCpuDomain::DSP).cpu_str;
  return target;
}

bool dtype_is_quantized(const std::string& raw) {
  const std::string token = upper_copy(raw);
  return token == "INT8" || token == "EVXX_INT8" || token == "UINT8" || token == "U8";
}

bool tile_geometry_present(const PreprocOptions& opt) {
  return opt.has_slice_shape();
}

bool quant_params_present(const PreprocOptions& opt) {
  return opt.q_scale.has_value() || opt.q_zp.has_value();
}

std::vector<int> compact_shape(std::initializer_list<int> dims) {
  std::vector<int> shape;
  shape.reserve(dims.size());
  for (const int dim : dims) {
    if (dim > 0) {
      shape.push_back(dim);
    }
  }
  return shape;
}

bool model_lineage_preproc_max_width_explicit(const PreprocOptions& opt) {
#ifdef SIMA_NEAT_INTERNAL
  if (opt.model_lineage) {
    // The model lineage stores only capacity bounds in preproc_max_input_shape.
    // Runtime/caps rebinding may change the actual input shape, but it must not
    // silently grow beyond that bound.
    return !opt.model_lineage->preproc_max_input_shape.empty();
  }
#else
  (void)opt;
#endif
  return false;
}

bool model_lineage_preproc_max_height_explicit(const PreprocOptions& opt) {
#ifdef SIMA_NEAT_INTERNAL
  if (opt.model_lineage) {
    return !opt.model_lineage->preproc_max_input_shape.empty();
  }
#else
  (void)opt;
#endif
  return false;
}

bool model_lineage_preproc_max_depth_explicit(const PreprocOptions& opt) {
#ifdef SIMA_NEAT_INTERNAL
  if (opt.model_lineage) {
    return PreprocOptions::shape_channels(opt.model_lineage->preproc_max_input_shape) > 0;
  }
#else
  (void)opt;
#endif
  return false;
}

void require_supported_single_output_handoff(const PreprocOptions& opt) {
  if (opt.single_output_handoff) {
    return;
  }
  contracts::throw_invalid_option(
      "Preproc dual-output contract is currently unsupported; use single_output_handoff=true.");
}

void require_quantized_output_params(const PreprocOptions& opt, const char* where) {
  if (!dtype_is_quantized(opt.output_dtype)) {
    return;
  }
  if (!opt.q_scale.has_value() || !opt.q_zp.has_value()) {
    contracts::throw_invalid_option(std::string("Preproc: ") + (where ? where : "strict contract") +
                                    " requires explicit q_scale and q_zp for quantized output.");
  }
}

void canonicalize_quantized_output_defaults(PreprocOptions* opt) {
  if (!opt || !dtype_is_quantized(opt->output_dtype)) {
    return;
  }
  if (!opt->q_scale.has_value()) {
    if (opt->quantization_step) {
      const float step = *opt->quantization_step;
      if (!std::isfinite(step) || step <= 0)
        throw std::invalid_argument("Preproc quantization_step must be finite and positive");
      // Populate the existing transport metadata from the authored source
      // step, not the other way round. Execution still receives that step.
      opt->q_scale = float(1.0f / step);
    } else {
      opt->q_scale = 1.0;
    }
  }
  if (!opt->q_zp.has_value()) {
    opt->q_zp = 0;
  }
}

void warn_preproc_option(const std::string& msg) {
  std::fprintf(stderr, "[WARN] Preproc: %s\n", msg.c_str());
}

std::vector<float> ensure_three(const std::vector<float>& v, float def_val) {
  if (v.empty())
    return {def_val, def_val, def_val};
  if (v.size() == 1)
    return {v[0], v[0], v[0]};
  if (v.size() >= 3)
    return {v[0], v[1], v[2]};
  std::vector<float> out = v;
  while (out.size() < 3)
    out.push_back(def_val);
  return out;
}

std::vector<std::string> resolved_preproc_runtime_output_names() {
  return {"output_rgb_image", "output_tessellated_image"};
}

std::vector<int> preproc_dense_shape_hwc(int height, int width, int channels) {
  std::vector<int> shape;
  if (height > 0) {
    shape.push_back(height);
  }
  if (width > 0) {
    shape.push_back(width);
  }
  if (channels > 0) {
    shape.push_back(channels);
  }
  return shape;
}

int preproc_shape_channel_or_default(const std::vector<int>& shape, int fallback) {
  if (shape.size() >= 3 && shape.back() > 0) {
    return shape.back();
  }
  return fallback;
}

void preproc_apply_shape_hwc(const std::vector<int>& shape, int* out_height, int* out_width,
                             int* out_channels) {
  if (out_height) {
    *out_height = shape.size() >= 1 ? shape[0] : 0;
  }
  if (out_width) {
    *out_width = shape.size() >= 2 ? shape[1] : 0;
  }
  if (out_channels) {
    *out_channels = preproc_shape_channel_or_default(shape, 0);
  }
}

std::string resolved_preproc_primary_output_name(const PreprocOptions& opt) {
  return pipeline_internal::sima::stagesemantics::resolve_preproc_primary_output_name(
      resolved_preproc_runtime_output_names(), opt.tessellate);
}

std::string layout_from_format(const std::string& fmt, int channels) {
  const int resolved_channels = channels_from_format(fmt, channels);
  return resolved_channels <= 1 ? "HW" : "HWC";
}

std::string canonical_preproc_output_dtype_or_throw(const std::string& raw_token) {
  const std::string token = upper_copy(raw_token);
  if (token.empty()) {
    return "INT16";
  }
  if (token == "INT8" || token == "EVXX_INT8" || token == "U8" || token == "UINT8") {
    return "INT8";
  }
  if (token == "INT16" || token == "EVXX_INT16") {
    return "INT16";
  }
  if (token == "EVXX_BFLOAT16" || token == "BFLOAT16" || token == "BF16") {
    return "EVXX_BFLOAT16";
  }
  if (token == "FP16" || token == "FLOAT16" || token == "EVXX_FLOAT16") {
    return "FP16";
  }
  throw std::runtime_error("Preproc: unsupported output_dtype token '" + raw_token + "'");
}

std::string resolve_preproc_output_dtype_policy(const std::string& requested_token) {
  const std::string canonical = canonical_preproc_output_dtype_or_throw(requested_token);
  return canonical;
}

void enforce_preproc_output_dtype_policy(PreprocOptions* opt, json* cfg) {
  if (!opt) {
    throw std::runtime_error("Preproc: invalid dtype policy input");
  }

  std::string requested = opt->output_dtype;
  if (cfg && cfg->is_object() && cfg->contains("output_dtype")) {
    const json& v = (*cfg)["output_dtype"];
    if (!v.is_string()) {
      throw std::runtime_error("Preproc: output_dtype must be a string");
    }
    requested = v.get<std::string>();
  }

  const std::string effective = resolve_preproc_output_dtype_policy(requested);
  opt->output_dtype = effective;
  if (cfg && cfg->is_object()) {
    (*cfg)["output_dtype"] = effective;
  }
}

std::string read_next_cpu_string(const json& j) {
  auto normalize = [](const json& v) -> std::string {
    if (v.is_number_integer()) {
      const int cpu = v.get<int>();
      if (cpu == 0)
        return "APU";
      if (cpu == 1)
        return "CVU";
      if (cpu == 2)
        return "MLA";
      return {};
    }
    if (v.is_string()) {
      const std::string up = upper_copy(v.get<std::string>());
      if (up == "APU" || up == "A65")
        return "APU";
      if (up == "CVU")
        return "CVU";
      if (up == "MLA")
        return "MLA";
    }
    return {};
  };

  if (j.contains("next_cpu")) {
    const std::string val = normalize(j["next_cpu"]);
    if (!val.empty())
      return val;
  }
  if (j.contains("simaai__params") && j["simaai__params"].is_object()) {
    const auto& params = j["simaai__params"];
    if (params.contains("next_cpu")) {
      return normalize(params["next_cpu"]);
    }
  }
  return {};
}

json build_preproc_json(const PreprocOptions& opt);

} // namespace

PreprocOptions::PreprocOptions(const simaai::neat::Model& model) {
  *this = simaai::neat::internal::ModelAccess::build_preprocess_stage_options(model, false);
}

namespace {

json build_preproc_json(const PreprocOptions& opt) {
  require_supported_single_output_handoff(opt);
  const std::string in_fmt = processcvu_image_type_token(opt.input_img_type);
  const std::string out_fmt = processcvu_image_type_token(opt.output_img_type);
  const std::vector<float> mean3 = ensure_three(opt.channel_mean, 0.0f);
  const std::vector<float> std3 = ensure_three(opt.channel_stddev, 1.0f);
  const int input_channels =
      opt.input_channels() > 0 ? opt.input_channels() : channels_from_format(opt.input_img_type, 0);
  const int output_channels = opt.output_channels() > 0
                                  ? opt.output_channels()
                                  : channels_from_format(opt.output_img_type, input_channels);
  const std::vector<int> input_shape = opt.has_input_shape() ? opt.input_shape : std::vector<int>{};
  const std::vector<int> output_shape =
      opt.has_output_shape() ? opt.output_shape : std::vector<int>{};
  const std::vector<int> slice_shape = opt.tessellate ? opt.slice_shape : std::vector<int>{};

  json j;
  j["graph_name"] = opt.graph_name;
  j["node_name"] = opt.node_name;
  if (!opt.cpu.empty()) {
    j["cpu"] = upper_copy(opt.cpu);
  }
  if (!opt.next_cpu.empty()) {
    j["next_cpu"] = preproc_next_cpu_wire_name(opt.next_cpu);
  }

  j["input_buffers"] = json::array({
      {
          {"name", opt.upstream_name},
          {"memories", json::array({
                           {
                               {"segment_name", "parent"},
                               {"graph_input_name", opt.graph_input_name},
                           },
                       })},
      },
  });

  j["primary_output_name"] = resolved_preproc_primary_output_name(opt);
  std::string debug = opt.debug;
  if (const char* env = std::getenv("SIMA_PREPROC_EVXX_DEBUG"); env && *env) {
    debug = upper_copy(std::string(env));
    if (debug == "0") {
      debug = "EVXX_DBG_DISABLED";
    } else if (debug == "1" || debug == "2" || debug == "3" || debug == "4") {
      debug = "EVXX_DBG_LEVEL_" + debug;
    }
  }
  j["debug"] = debug;

  j["input_shape"] = input_shape;
  j["input_offset"] = opt.input_offset;

  j["output_shapes"] = json::array({output_shape});
  j["scaled_width"] = opt.scaled_width;
  j["scaled_height"] = opt.scaled_height;

  j["batch_size"] = opt.batch_size;
  j["normalize"] = opt.normalize;
  j["aspect_ratio"] = opt.aspect_ratio;
  j["dynamic_input_dims"] = opt.dynamic_input_dims;

  j["tessellate"] = opt.tessellate;
  if (!slice_shape.empty()) {
    j["slice_shape"] = slice_shape;
  }

  j["q_zp"] = opt.q_zp.value_or(0);
  j["q_scale"] = opt.q_scale.value_or(1.0);
  j["channel_mean"] = json::array({mean3[0], mean3[1], mean3[2]});
  j["channel_stddev"] = json::array({std3[0], std3[1], std3[2]});
  if (opt.resize_mode)
    j["resize_mode"] = static_cast<int>(*opt.resize_mode);
  if (opt.shorter_side)
    j["shorter_side"] = *opt.shorter_side;
  if (opt.rescale_factor)
    j["rescale_factor"] = *opt.rescale_factor;
  if (opt.quantization_step)
    j["quantization_step"] = *opt.quantization_step;
  if (opt.color_conversion_placement != PreprocColorConversionPlacement::AfterResize)
    j["color_conversion_placement"] = static_cast<int>(opt.color_conversion_placement);
  if (opt.floating_conversion != PreprocFloatingConversion::Legacy)
    j["floating_conversion"] = static_cast<int>(opt.floating_conversion);

  j["input_img_type"] = in_fmt;
  j["output_img_type"] = out_fmt;
  j["scaling_type"] = opt.scaling_type;
  j["padding_type"] = opt.padding_type;
  j["pad_value"] = opt.pad_value;
  j["input_stride"] = opt.input_stride;
  j["output_stride"] = opt.output_stride;
  j["output_dtype"] = opt.output_dtype;

  json sink_params = json::array({
      {
          {"name", "format"},
          {"type", "string"},
          {"values", "GRAY, RGB, BGR, I420, NV12, NV16, YUY2"},
          {"json_field", "input_img_type"},
      },
  });
  sink_params.push_back({
      {"name", "width"},
      {"type", "int"},
      {"values", "1 - 4096"},
  });
  sink_params.push_back({
      {"name", "height"},
      {"type", "int"},
      {"values", "1 - 4096"},
  });

  j["caps"] = {
      {"sink_pads", json::array({
                        {
                            {"media_type", "video/x-raw"},
                            {"params", std::move(sink_params)},
                        },
                    })},
      {"src_pads", json::array({
                       {
                           {"media_type", "video/x-raw"},
                           {"params", json::array({
                                          {
                                              {"name", "format"},
                                              {"type", "string"},
                                              {"values", "GRAY, RGB, BGR"},
                                              {"json_field", "output_img_type"},
                                          },
                                          {
                                              {"name", "width"},
                                              {"type", "int"},
                                              {"values", "1 - 4096"},
                                          },
                                          {
                                              {"name", "height"},
                                              {"type", "int"},
                                              {"values", "1 - 4096"},
                                          },
                                      })},
                       },
                   })},
  };

  return j;
}

void validate_input_color(const PreprocOptions& opt) {
  if (!opt.input_color)
    return;
  const auto input_format = upper_copy(opt.input_img_type);
  if (input_format != "YUYV" && input_format != "YUY2")
    throw std::invalid_argument("Explicit Preproc input color currently requires YUYV input");
  const auto& color = *opt.input_color;
  if ((color.matrix != ImageColorMatrix::Bt601 && color.matrix != ImageColorMatrix::Bt709) ||
      (color.range != ImageYuvRange::Full && color.range != ImageYuvRange::Limited) ||
      color.input_siting != std::array{ImageChromaSiting::Centered, ImageChromaSiting::Centered})
    throw std::invalid_argument(
        "Preproc input color requires BT.601/709, full/limited range and centered chroma");
}

} // namespace

Preproc::Preproc(PreprocOptions opt) : opt_(std::move(opt)) {
  opt_.input_img_type = normalize_caps_format_for_media("video/x-raw", opt_.input_img_type);
  if (opt_.num_buffers_locked) {
    if (opt_.num_buffers != opt_.num_buffers_model) {
      contracts::throw_invalid_option(
          "Preproc: num_buffers override is not allowed; must match model.");
    }
    if (opt_.num_buffers != 4 && opt_.num_buffers != 1) {
      contracts::throw_invalid_option(
          "Preproc: num_buffers must be 4 (async) or 1 (sync) for model pipelines.");
    }
  }
  if (!opt_.model_managed_contract && !opt_.tessellate && tile_geometry_present(opt_)) {
    warn_preproc_option("tile geometry was provided while tessellate=false; it will be ignored.");
  }
  if (!opt_.model_managed_contract && !dtype_is_quantized(opt_.output_dtype) &&
      quant_params_present(opt_)) {
    warn_preproc_option("quantization parameters were provided while output_dtype is not "
                        "quantized; they will be ignored.");
  }

  auto holder = std::make_shared<PreprocConfigHolder>();
  if (!opt_.model_managed_contract) {
    config_holder_ = std::move(holder);
    validate_input_color(opt_);
    return;
  }

  if (!opt_.has_input_shape() || opt_.input_img_type.empty()) {
    contracts::throw_invalid_option("Preproc: invalid model-managed input contract");
  }
  if (!opt_.has_output_shape() || opt_.scaled_width <= 0 || opt_.scaled_height <= 0) {
    contracts::throw_invalid_option(
        "Preproc: model-managed preproc requires explicit output/scaled geometry.");
  }
  if (opt_.output_dtype.empty()) {
    contracts::throw_invalid_option(
        "Preproc: model-managed preproc requires explicit output_dtype.");
  }
  if (opt_.input_channels() <= 0) {
    opt_.set_input_shape(compact_shape(
        {opt_.input_height(), opt_.input_width(), channels_from_format(opt_.input_img_type, 0)}));
  }
  if (opt_.output_img_type.empty()) {
    opt_.output_img_type = opt_.input_img_type;
  }
  if (opt_.output_channels() <= 0 && !publishes_patch_table(*this)) {
    opt_.set_output_shape(
        compact_shape({opt_.output_height(), opt_.output_width(),
                       channels_from_format(opt_.output_img_type, opt_.input_channels())}));
  }
  if (opt_.tessellate) {
    if (!opt_.has_slice_shape()) {
      contracts::throw_invalid_option("Preproc: tessellate=true requires explicit slice_shape.");
    }
  } else if (tile_geometry_present(opt_)) {
    warn_preproc_option("tile geometry was provided while tessellate=false; it will be ignored.");
    opt_.slice_shape.clear();
  }
  require_quantized_output_params(opt_, "model-managed preproc");
  if (!dtype_is_quantized(opt_.output_dtype) && quant_params_present(opt_)) {
    warn_preproc_option("quantization parameters were provided while output_dtype is not "
                        "quantized; they will be ignored.");
  }

  holder->config = build_preproc_json(opt_);
  enforce_preproc_output_dtype_policy(&opt_, &holder->config);
  holder->has_config = true;
  config_path_.clear();
  config_holder_ = std::move(holder);
  validate_input_color(opt_);
}

void Preproc::materialize_config_from_input_contract(const InputContract& contract) {
  if (contract.width <= 0 || contract.height <= 0 || contract.format.empty()) {
    throw std::runtime_error("Preproc: missing input w/h/format from upstream input contract.");
  }

  const auto max_shape = internal::model_managed_preproc_max_input_shape(opt_);
  if (max_shape.width > 0 && contract.width > max_shape.width &&
      model_lineage_preproc_max_width_explicit(opt_)) {
    std::ostringstream oss;
    oss << "Preproc: input width " << contract.width << " exceeds max_input_width "
        << max_shape.width
        << ". max_input_width is a capacity bound; increase the model preprocess input_max_width "
           "or provide a smaller input.";
    throw std::runtime_error(oss.str());
  }
  if (max_shape.height > 0 && contract.height > max_shape.height &&
      model_lineage_preproc_max_height_explicit(opt_)) {
    std::ostringstream oss;
    oss << "Preproc: input height " << contract.height << " exceeds max_input_height "
        << max_shape.height
        << ". max_input_height is a capacity bound; increase the model preprocess "
           "input_max_height or provide a smaller input.";
    throw std::runtime_error(oss.str());
  }
  if (max_shape.channels > 0 && contract.depth > 0 && contract.depth > max_shape.channels &&
      model_lineage_preproc_max_depth_explicit(opt_)) {
    std::ostringstream oss;
    oss << "Preproc: input depth " << contract.depth << " exceeds max_input_depth "
        << max_shape.channels
        << ". max_input_depth is a capacity bound; increase the model preprocess input_max_depth "
           "or provide a compatible input.";
    throw std::runtime_error(oss.str());
  }

  if (const auto* policy = internal::ImageTransformAccess::policy(*this)) {
    if (contract.media_type != "video/x-raw" ||
        (!contract.dtype.empty() && upper_copy(contract.dtype) != "UINT8"))
      throw std::invalid_argument("Image transforms require UInt8 raw-video input");
    auto format = normalize_caps_format_for_media("video/x-raw", upper_copy(contract.format));
    if (format == "GRAY")
      format = "GRAY8";
    if (format != "RGB" && format != "BGR" && format != "GRAY8" && format != "GRAY" &&
        format != "NV12" && format != "I420" && format != "NV16" && format != "YUY2")
      throw std::invalid_argument("Image transform: unsupported raw-image format");
    if (format == "YUY2" &&
        (policy->mode != internal::ImageTransformMode::ColorConvert || (contract.width & 1) ||
         (opt_.output_img_type != "NV12" && opt_.output_img_type != "RGB" &&
          opt_.output_img_type != "BGR")))
      throw std::invalid_argument("YUYV supports ColorConvert to RGB/BGR/NV12; packed "
                                  "Resize/Normalization/output are unsupported");
    if (format == "YUY2" && policy->color.input_siting != std::array{ImageChromaSiting::Centered,
                                                                     ImageChromaSiting::Centered})
      throw std::invalid_argument("YUYV ColorConvert requires centered input chroma siting");
    if ((policy->max_input_width > 0 && contract.width > policy->max_input_width) ||
        (policy->max_input_height > 0 && contract.height > policy->max_input_height))
      throw std::invalid_argument("Resize input exceeds its authored capacity envelope");
    if (config_holder_->has_config && opt_.input_img_type != format)
      throw std::invalid_argument(
          "Image transform input format is fixed per run; reprepare the graph");
    if (!policy->dynamic_input() && config_holder_->has_config &&
        (opt_.input_width() != contract.width || opt_.input_height() != contract.height ||
         opt_.input_img_type != format))
      throw std::invalid_argument(
          "ColorConvert/Normalization geometry and format are fixed per run; reprepare the graph");
    if (policy->mode == internal::ImageTransformMode::Normalization && format != "RGB" &&
        format != "BGR" && format != "GRAY8" && format != "GRAY")
      throw std::invalid_argument("Normalization requires RGB/BGR/GRAY8; use ColorConvert first");
    if (policy->mode == internal::ImageTransformMode::Step && format != "RGB")
      throw std::invalid_argument("A Preproc step requires RGB input");
    if (policy->mode == internal::ImageTransformMode::Resize ||
        policy->mode == internal::ImageTransformMode::Normalization ||
        policy->mode == internal::ImageTransformMode::Step)
      opt_.output_img_type = format;
    if (policy->step) {
      // The step's canvas, never the input's size; a patch table has no image axes.
      opt_.set_output_shape(internal::preproc_step_output_shape(*policy->step));
      opt_.scaled_width = policy->step->width;
      opt_.scaled_height = policy->step->height;
    } else if (!policy->dynamic_input()) {
      opt_.set_output_shape({contract.height, contract.width, channels_from_format(format, 0)});
      opt_.scaled_width = contract.width;
      opt_.scaled_height = contract.height;
    }
    if (!policy->step || !policy->step->patches)
      opt_.set_output_shape({opt_.output_height(), opt_.output_width(),
                             channels_from_format(opt_.output_img_type, 0)});
    const bool yuv_output = opt_.output_img_type == "NV12" || opt_.output_img_type == "I420" ||
                            opt_.output_img_type == "NV16";
    if (yuv_output && opt_.pad_value != 0)
      throw std::invalid_argument("YUV image padding uses yuv_padding; pad_value must remain zero");
    if (format != "YUY2" && !yuv_output &&
        (policy->color.range != ImageYuvRange::Full ||
         policy->color.input_siting !=
             std::array{ImageChromaSiting::Centered, ImageChromaSiting::Centered} ||
         policy->color.output_siting !=
             std::array{ImageChromaSiting::Centered, ImageChromaSiting::Centered}))
      throw std::invalid_argument(
          "RGB/GRAY output supports only legacy full-range centered YUV interpretation");
    if (policy->surface == ImageSurfaceLayout::EncoderNv12 && opt_.output_img_type != "NV12")
      throw std::invalid_argument("EncoderNv12 surface requires NV12 output");
  }
  opt_.set_input_shape(compact_shape({contract.height, contract.width, 0}));
  std::string contract_format =
      normalize_caps_format_for_media("video/x-raw", upper_copy(contract.format));
  if (internal::ImageTransformAccess::policy(*this) && contract_format == "GRAY")
    contract_format = "GRAY8";
  if (!opt_.model_managed_contract || opt_.input_img_type.empty()) {
    opt_.input_img_type = contract_format;
  }
  if (opt_.input_channels() <= 0) {
    opt_.set_input_shape(compact_shape(
        {opt_.input_height(), opt_.input_width(),
         (contract.depth > 0) ? contract.depth : channels_from_format(opt_.input_img_type, 0)}));
  }
  if (opt_.model_managed_contract) {
    if (!opt_.has_output_shape() || opt_.scaled_width <= 0 || opt_.scaled_height <= 0) {
      throw std::runtime_error(
          "Preproc: model-managed preproc requires explicit output/scaled geometry.");
    }
    if (opt_.output_dtype.empty()) {
      throw std::runtime_error("Preproc: model-managed preproc requires explicit output_dtype.");
    }
  } else {
    if (opt_.output_width() <= 0 || opt_.output_height() <= 0) {
      opt_.set_output_shape(
          compact_shape({opt_.output_height() > 0 ? opt_.output_height() : contract.height,
                         opt_.output_width() > 0 ? opt_.output_width() : contract.width,
                         opt_.output_channels()}));
    }
    if (opt_.scaled_width <= 0) {
      opt_.scaled_width = opt_.output_width();
    }
    if (opt_.scaled_height <= 0) {
      opt_.scaled_height = opt_.output_height();
    }
  }
  if (opt_.output_img_type.empty()) {
    opt_.output_img_type = opt_.input_img_type;
  }
  if (opt_.output_channels() <= 0 && !publishes_patch_table(*this)) {
    opt_.set_output_shape(
        compact_shape({opt_.output_height(), opt_.output_width(),
                       channels_from_format(opt_.output_img_type, opt_.input_channels())}));
  }

  const bool quantize_enabled = dtype_is_quantized(opt_.output_dtype);
  if (opt_.tessellate) {
    if (!opt_.has_slice_shape()) {
      throw std::runtime_error("Preproc: tessellate=true requires explicit slice_shape.");
    }
  } else if (tile_geometry_present(opt_)) {
    warn_preproc_option("tile geometry was provided while tessellate=false; it will be ignored.");
    opt_.slice_shape.clear();
  }
  if (opt_.model_managed_contract) {
    require_quantized_output_params(opt_, "model-managed preproc");
  } else {
    canonicalize_quantized_output_defaults(&opt_);
  }
  if (!quantize_enabled && quant_params_present(opt_)) {
    warn_preproc_option("quantization parameters were provided while output_dtype is not "
                        "quantized; they will be ignored.");
  }

  auto holder = config_holder_ ? config_holder_ : std::make_shared<PreprocConfigHolder>();
  holder->config = build_preproc_json(opt_);
  enforce_preproc_output_dtype_policy(&opt_, &holder->config);
  holder->has_config = true;
  config_path_.clear();
  config_holder_ = std::move(holder);
}

void Preproc::apply_input_contract(const InputContract& contract, std::string* err) {
  try {
    materialize_config_from_input_contract(contract);
    if (err) {
      err->clear();
    }
  } catch (const std::exception& ex) {
    if (err) {
      *err = ex.what();
      return;
    }
    throw;
  }
}

NodeContractDefinition Preproc::contract_definition() const {
  require_supported_single_output_handoff(opt_);
  NodeContractDefinition def;
  def.node_kind = kind();
  def.plugin_kind = "processcvu";

  ContractPortSpec input;
  input.port_id = opt_.graph_input_name.empty() ? "input_image" : opt_.graph_input_name;
  input.media_type = "video/x-raw";
  input.format = upper_copy(opt_.input_img_type);
  input.dtype = "UINT8";
  input.layout = "HWC";
  def.inputs.push_back(std::move(input));

  ContractPortSpec output;
  output.port_id = opt_.single_output_handoff ? resolved_preproc_primary_output_name(opt_)
                                              : std::string("preproc_outputs");
  output.media_type = internal::ImageTransformAccess::policy(*this) &&
                              !internal::ImageTransformAccess::policy(*this)->raw_output()
                          ? "application/vnd.simaai.tensor"
                          : "video/x-raw";
  output.format = output.media_type == "video/x-raw" ? upper_copy(opt_.output_img_type) : "BF16";
  output.dtype = upper_copy(opt_.output_dtype);
  output.layout = layout_from_format(opt_.output_img_type, opt_.output_channels());
  def.outputs.push_back(std::move(output));

  def.fields.push_back(
      {"input_shape", ContractFieldSource::InputOnly, ContractOverridePolicy::Forbidden, true});
  def.fields.push_back(
      {"input_img_type", ContractFieldSource::InputOnly, ContractOverridePolicy::Forbidden, true});
  def.fields.push_back({"output_shapes", ContractFieldSource::BuilderOption,
                        ContractOverridePolicy::BuilderOnly, true});
  def.fields.push_back({"output_img_type", ContractFieldSource::BuilderOption,
                        ContractOverridePolicy::BuilderOnly, true});
  def.fields.push_back({"tessellate", ContractFieldSource::BuilderOption,
                        ContractOverridePolicy::BuilderOnly, true});
  def.fields.push_back({"slice_shape", ContractFieldSource::BuilderOption,
                        ContractOverridePolicy::BuilderOnly, false});
  return def;
}

bool Preproc::compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                                    std::string* err) const {
  const std::string element_name = element_names(input.node_index).empty()
                                       ? std::string("preproc")
                                       : element_names(input.node_index).front();
  try {
    require_supported_single_output_handoff(opt_);
    // Input-contract materialization records the current frame geometry in opt_. Keep that
    // observable state intact, but compile the immutable processcvu envelope from the model's
    // declared source capacity so the first frame cannot shrink later admissible geometry.
    PreprocOptions compile_opt = internal::model_managed_preproc_static_envelope_options(opt_);
    if (config_holder_ && config_holder_->image_transform) {
      const auto& p = *config_holder_->image_transform;
      if (p.dynamic_input()) {
        if (p.max_input_width > 0)
          compile_opt.input_shape[1] = p.max_input_width;
        if (p.max_input_height > 0)
          compile_opt.input_shape[0] = p.max_input_height;
      }
    }
    namespace semantics = pipeline_internal::sima::stagesemantics;
    auto compiled = config_holder_ && config_holder_->image_transform
                        ? semantics::build_image_transform_compiled_contract_from_options(
                              compile_opt, config_holder_->image_transform)
                    : compile_opt.compiled_contract
                        ? *compile_opt.compiled_contract
                        : semantics::build_processcvu_compiled_contract_from_options(compile_opt);
    if (opt_.input_color)
      compiled.payload.input_color = opt_.input_color;
    if (!pipeline_internal::sima::stagesemantics::build_processcvu_node_contract(
            kind(), element_name, element_name, contract_definition(), compiled, out, err)) {
      return false;
    }
    // A model already owns its async/sync window. Preserve that current node
    // policy separately from the reusable numerical contract and graph queues.
    out->native_execution_capacity.reset();
    if (opt_.model_managed_contract && opt_.num_buffers_locked) {
      out->native_execution_capacity = static_cast<std::size_t>(opt_.num_buffers);
    }
    return true;
  } catch (const std::exception& ex) {
    if (err) {
      *err = ex.what();
    }
    return false;
  }
}

void Preproc::apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) {
  if (err) {
    err->clear();
  }
  if (!contract.processcvu.has_value()) {
    return;
  }
  const auto& payload = contract.processcvu->payload;
  if (payload.input_color)
    opt_.input_color = payload.input_color;
  if (payload.image_transform)
    return;
  if (!payload.input_shapes.empty()) {
    opt_.input_shape = payload.input_shapes[0];
  }
  if (payload.tessellate == 1) {
    const int output_height =
        payload.scaled_height > 0 ? payload.scaled_height : opt_.input_height();
    const int output_width = payload.scaled_width > 0 ? payload.scaled_width : opt_.input_width();
    opt_.set_output_shape(compact_shape({output_height, output_width, opt_.output_channels()}));
    if (!payload.output_shapes.empty()) {
      const int output_channels = preproc_shape_channel_or_default(payload.output_shapes[0], 0);
      if (output_channels > 0) {
        opt_.set_output_shape(
            compact_shape({opt_.output_height(), opt_.output_width(), output_channels}));
      }
    }
  } else {
    if (!payload.output_shapes.empty()) {
      opt_.output_shape = payload.output_shapes[0];
    }
  }
  if (!payload.slice_shapes.empty()) {
    opt_.slice_shape = payload.slice_shapes[0];
  } else {
    opt_.slice_shape.clear();
  }
  opt_.scaled_width = payload.scaled_width;
  opt_.scaled_height = payload.scaled_height;
}

std::string Preproc::backend_fragment(int node_index) const {
  std::ostringstream ss;
  require_element("neatkernelrunner", "Preproc::backend_fragment");
  const char* factory = "neatkernelrunner";
  const std::string name = opt_.element_name.empty()
                               ? ("n" + std::to_string(node_index) + "_preproc")
                               : opt_.element_name;
  if ((!config_holder_ || !config_holder_->has_config) && !opt_.model_managed_contract) {
    throw std::runtime_error(
        "Preproc: standalone preproc requires actual input contract before pipeline build. "
        "Build with input so width/height/format can be derived from the upstream input.");
  }
  ss << factory << " name=" << name;
  return ss.str();
}

std::vector<std::string> Preproc::element_names(int node_index) const {
  if (!opt_.element_name.empty())
    return {opt_.element_name};
  return {"n" + std::to_string(node_index) + "_preproc"};
}

OutputSpec Preproc::output_spec(const OutputSpec& input) const {
  if ((!config_holder_ || !config_holder_->has_config) && !opt_.model_managed_contract) {
    InputContract contract;
    contract.media_type = input.media_type;
    contract.format = input.format;
    contract.dtype = input.dtype;
    contract.width = input.width;
    contract.height = input.height;
    contract.depth = input.depth;
    const_cast<Preproc*>(this)->materialize_config_from_input_contract(contract);
  }
  if (opt_.model_managed_contract && (opt_.output_width() <= 0 || opt_.output_height() <= 0)) {
    throw std::runtime_error(
        "Preproc::output_spec: model-managed preproc requires explicit output geometry.");
  }
  OutputSpec out;
  const auto* image_policy = internal::ImageTransformAccess::policy(*this);
  const bool tensor_output = image_policy && !image_policy->raw_output();
  out.media_type = tensor_output ? "application/vnd.simaai.tensor" : "video/x-raw";
  out.format = tensor_output ? "BF16" : upper_copy(opt_.output_img_type);
  out.width = (opt_.output_width() > 0) ? opt_.output_width() : opt_.input_width();
  out.height = (opt_.output_height() > 0) ? opt_.output_height() : opt_.input_height();
  out.depth =
      (opt_.output_channels() > 0) ? opt_.output_channels() : channels_from_format(out.format, 3);
  out.layout = (opt_.output_img_type == "GRAY" || opt_.output_img_type == "GRAY8") ? "HW" : "HWC";
  if (image_policy && image_policy->raw_output() &&
      (out.format == "NV12" || out.format == "NV16" || out.format == "I420")) {
    out.layout = "Planar";
  }
  out.dtype = tensor_output ? "BFloat16" : "UInt8";
  if (image_policy && image_policy->step && image_policy->step->patches) {
    // A patch table: one row per patch, no image axes.
    out.height = opt_.output_shape.at(0);
    out.width = opt_.output_shape.at(1);
    out.depth = 1;
    out.layout = "HW";
  }
  if (image_policy) {
    out.fps_num = input.fps_num;
    out.fps_den = input.fps_den;
    out.memory = "SimaAI";
  } else if (preproc_next_cpu_wire_name(opt_.next_cpu) == "APU") {
    out.memory = "SystemMemory";
  } else if (!input.memory.empty()) {
    out.memory = input.memory;
  } else {
    out.memory = "SimaAI";
  }
  out.certainty = SpecCertainty::Derived;
  out.note = "neatkernelrunner";
  out.byte_size = expected_byte_size(out);
  return out;
}

const nlohmann::json* Preproc::config_json() const {
  if (!config_holder_ || !config_holder_->has_config)
    return nullptr;
  return &config_holder_->config;
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

namespace {
PreprocOptions image_options(const std::string& name) {
  PreprocOptions result;
  result.normalize = false;
  result.tessellate = false;
  result.aspect_ratio = false;
  result.dynamic_input_dims = false;
  result.output_dtype = "UINT8";
  result.output_img_type.clear();
  result.scaling_type = "NO_SCALING";
  result.element_name = name;
  return result;
}
const char* image_format_name(ImageFormat format) {
  switch (format) {
  case ImageFormat::RGB:
    return "RGB";
  case ImageFormat::BGR:
    return "BGR";
  case ImageFormat::GRAY8:
    return "GRAY8";
  case ImageFormat::NV12:
    return "NV12";
  case ImageFormat::I420:
    return "I420";
  case ImageFormat::NV16:
    return "NV16";
  }
  throw std::invalid_argument("ColorConvert: invalid output format");
}
std::shared_ptr<Node> image_node(PreprocOptions options, internal::ImageTransformPolicy policy) {
  if ((policy.color.matrix != ImageColorMatrix::Bt601 &&
       policy.color.matrix != ImageColorMatrix::Bt709) ||
      (policy.color.range != ImageYuvRange::Full && policy.color.range != ImageYuvRange::Limited) ||
      (policy.surface != ImageSurfaceLayout::Native &&
       policy.surface != ImageSurfaceLayout::EncoderNv12))
    throw std::invalid_argument("Image transform: invalid color or surface policy");
  for (const auto siting : {policy.color.input_siting[0], policy.color.input_siting[1],
                            policy.color.output_siting[0], policy.color.output_siting[1]})
    if (siting != ImageChromaSiting::Centered && siting != ImageChromaSiting::Cosited)
      throw std::invalid_argument("Image transform: invalid chroma siting");
  auto node = std::make_shared<simaai::neat::Preproc>(std::move(options));
  internal::ImageTransformAccess::set_policy(
      *node, std::make_shared<const internal::ImageTransformPolicy>(std::move(policy)));
  return node;
}
} // namespace

std::shared_ptr<Node> Resize(ResizeOptions options) {
  if (options.width <= 0 || options.height <= 0 || options.max_input_width < 0 ||
      options.max_input_height < 0 ||
      (options.fit != ResizeFit::Stretch && options.fit != ResizeFit::Contain &&
       options.fit != ResizeFit::Cover) ||
      options.pad_value < 0 || options.pad_value > 255)
    throw std::invalid_argument(
        "Resize requires positive output dimensions and valid bounds/padding");
  if (options.shorter_side && (options.fit != ResizeFit::Cover || *options.shorter_side <= 0 ||
                               *options.shorter_side > 4096))
    throw std::invalid_argument("Resize shorter_side requires Cover and a size in 1..4096");
  auto opt = image_options(options.element_name);
  if (options.fit == ResizeFit::Cover)
    opt.resize_mode = ResizeMode::Crop;
  opt.shorter_side = options.shorter_side;
  opt.output_shape = {options.height, options.width, 3};
  opt.scaled_width = options.width;
  opt.scaled_height = options.height;
  opt.dynamic_input_dims = true;
  opt.aspect_ratio = options.fit == ResizeFit::Contain;
  opt.pad_value = options.pad_value;
  const auto* interpolation = internal::resize_interpolation_token(options.interpolation);
  if (!interpolation)
    throw std::invalid_argument("Resize: invalid interpolation");
  opt.scaling_type = interpolation;
  internal::ImageTransformPolicy policy;
  policy.mode = internal::ImageTransformMode::Resize;
  policy.color = options.color;
  policy.surface = options.surface;
  policy.max_input_width = options.max_input_width;
  policy.max_input_height = options.max_input_height;
  policy.yuv_padding = options.yuv_padding;
  return image_node(std::move(opt), std::move(policy));
}

std::shared_ptr<Node> ColorConvert(ColorConvertOptions options) {
  auto opt = image_options(options.element_name);
  opt.output_img_type = image_format_name(options.output_format);
  internal::ImageTransformPolicy policy;
  policy.mode = internal::ImageTransformMode::ColorConvert;
  policy.color = options.color;
  policy.colorimetry = std::move(options.input_colorimetry);
  policy.surface = options.surface;
  return image_node(std::move(opt), std::move(policy));
}

std::shared_ptr<Node> Normalization(NormalizationOptions options) {
  for (std::size_t i = 0; i < options.mean.size(); ++i)
    if (!std::isfinite(options.mean[i]) || !std::isfinite(options.stddev[i]) ||
        (options.rescale_factor ? options.stddev[i] == 0 : options.stddev[i] <= 0))
      throw std::invalid_argument(
          options.rescale_factor
              ? "Normalization requires finite means and nonzero finite source divisors"
              : "Normalization requires finite means and positive finite standard deviations");
  auto opt = image_options(options.element_name);
  opt.normalize = true;
  opt.output_dtype = "BF16";
  opt.channel_mean.assign(options.mean.begin(), options.mean.end());
  opt.channel_stddev.assign(options.stddev.begin(), options.stddev.end());
  opt.rescale_factor = options.rescale_factor;
  opt.floating_conversion = options.floating_conversion;
  internal::ImageTransformPolicy policy;
  policy.mode = internal::ImageTransformMode::Normalization;
  return image_node(std::move(opt), std::move(policy));
}

std::shared_ptr<simaai::neat::Node> Preproc(PreprocOptions opt) {
  return std::make_shared<simaai::neat::Preproc>(std::move(opt));
}

} // namespace simaai::neat::nodes

namespace simaai::neat::internal {

ImageTransformPolicy step_policy(PreprocStep step) {
  ImageTransformPolicy policy;
  policy.mode = ImageTransformMode::Step;
  policy.step = std::move(step);
  return policy;
}

const char* preproc_step_interpolation(PreprocStep::Sampler sampler) {
  switch (sampler) {
  case PreprocStep::Sampler::Identity:
    return "identity";
  case PreprocStep::Sampler::BilinearFp32:
    return "bilinear_fp32";
  case PreprocStep::Sampler::AreaOpenCv:
    return "area_opencv";
  case PreprocStep::Sampler::BicubicAntialiasedQ15:
    return "bicubic_antialiased_q15";
  case PreprocStep::Sampler::BicubicAntialiasedQ22:
    return "bicubic_antialiased_q22";
  }
  throw std::invalid_argument("Preproc step: invalid sampler");
}

std::vector<int> preproc_step_output_shape(const PreprocStep& step) {
  if (!step.patches)
    return {step.height, step.width, 3};
  const auto& p = *step.patches;
  return {(step.height / p.size) * (step.width / p.size), p.size * p.size * 3 * p.temporal};
}

// Only what Core cannot state as a request or an output is refused here. What the kernel admits
// (sampler limits, patch bands, ROI lists) the kernel decides when the chain is built.
std::optional<std::string> unsupported_preproc_step(const PreprocStep& step, int /*input_height*/,
                                                    int /*input_width*/) {
  if (!step.patches)
    return std::nullopt;
  const auto& p = *step.patches;
  if (step.output == PreprocStep::Output::UInt8)
    return std::string("UInt8 patch-ordered output is not available through Preproc in this Neat "
                       "release");
  if (p.size < 1 || p.temporal < 1 || step.height % p.size != 0 || step.width % p.size != 0)
    return "patches of " + std::to_string(p.size) + " x " + std::to_string(p.size) + " (" +
           std::to_string(p.temporal) + " frames) that do not tile a " +
           std::to_string(step.width) + " x " + std::to_string(step.height) +
           " canvas are not available through Preproc in this Neat release";
  return std::nullopt;
}

std::shared_ptr<Node> preproc_step_node(PreprocStep step, std::string element_name) {
  if (step.height <= 0 || step.width <= 0)
    throw std::invalid_argument("Preproc step: the canvas must have pixels");
  // Only what the step decides is set here: its canvas and output type. Sampling, geometry and
  // arithmetic reach the kernel from the step itself.
  PreprocOptions opt;
  opt.element_name = std::move(element_name);
  opt.output_shape = preproc_step_output_shape(step);
  opt.scaled_width = step.width;
  opt.scaled_height = step.height;
  opt.output_dtype = step.output == PreprocStep::Output::BFloat16 ? "BF16" : "UINT8";
  opt.normalize = false;
  opt.aspect_ratio = false;
  opt.tessellate = false;
  opt.dynamic_input_dims = false;
  auto node = std::make_shared<simaai::neat::Preproc>(std::move(opt));
  ImageTransformAccess::set_policy(
      *node, std::make_shared<const ImageTransformPolicy>(step_policy(std::move(step))));
  return node;
}

} // namespace simaai::neat::internal
