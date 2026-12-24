#include "pipeline/internal/sima/CanonicalKernelLowering.h"
#include <cstring>

namespace simaai::neat::pipeline_internal::sima::kernel_lowering {
using namespace ::simaai::scheduler::client;
using ::simaai::scheduler::client::check_kernel;
namespace {
Error invalid(const char* field, const char* message) {
  return {ErrorCode::InvalidRequest, field, message};
}
} // namespace
rt::Result<rt::KernelInspection> add_kernel_member(KernelStageRecipe& recipe,
                                                   KernelStageRecipe::Request request,
                                                   MemberPorts ports) {
  auto checked = check_kernel(
      {request.operation, recipe.target, request.inputs, request.outputs, request.parameters});
  if (const auto* error = std::get_if<Error>(&checked))
    return *error;
  gs::TensorStageMember member;
  member.executable = std::get<KernelExecutable>(std::move(checked));
  auto inspected = inspect_kernel(member.executable);
  if (std::holds_alternative<Error>(inspected))
    return inspected;
  member.inputs = std::move(ports.inputs);
  member.outputs = std::move(ports.outputs);
  member.dependencies = std::move(ports.dependencies);
  recipe.members.push_back(std::move(member));
  recipe.requests.push_back(std::move(request));
  return inspected;
}
bool visual_family(std::string_view name) {
  return name == "feature_histogram" || name == "grider_fast" || name == "track_descriptor" ||
         name == "track_klt" || name == "simor_depth_map";
}
rt::Result<std::shared_ptr<KernelStageRecipe>> check_visual_stage(const StageStaticSpec& stage) {
  const auto& cfg = stage.processcvu;
  if (cfg.resolved_exec_backend == "A65")
    return Error{ErrorCode::UnsupportedTarget, "target", "visual kernels are EV74-only"};
  if (cfg.resolved_exec_backend != "EV74" && cfg.resolved_exec_backend != "EVXX")
    return invalid("target", "Core must resolve the visual backend");
  if (cfg.width <= 0 || cfg.height <= 0 || cfg.batch_size <= 0 || cfg.batch_size > 64)
    return invalid("image", "invalid prepared image geometry");
  const auto b = std::int64_t(cfg.batch_size);
  const TensorSpec image{std::vector<std::int64_t>{b, cfg.height, cfg.width, 1}, DType::UInt8};
  auto result = std::make_shared<KernelStageRecipe>();
  result->target = Hardware::EV74;
  std::optional<Error> failure;
  // The stage's tensors each kernel reads and writes (SIZE_MAX: the stage's constants).
  const auto append =
      [&](KernelStageRecipe::Request request, const std::vector<std::size_t>& inputs,
          const std::vector<std::size_t>& outputs, std::vector<std::size_t> dependencies = {}) {
        if (failure)
          return;
        MemberPorts ports{.dependencies = std::move(dependencies)};
        for (const auto input : inputs)
          ports.inputs.push_back({input == SIZE_MAX ? 0 : input, 0,
                                  input == SIZE_MAX ? gs::TensorStagePortSource::Constant
                                                    : gs::TensorStagePortSource::Input});
        for (const auto output : outputs)
          ports.outputs.push_back({output, 0, gs::TensorStagePortSource::Output});
        auto added = add_kernel_member(*result, std::move(request), std::move(ports));
        if (const auto* error = std::get_if<Error>(&added))
          failure = *error;
      };
  if (cfg.graph_name == "simor_depth_map") {
    if (cfg.batch_size != 1)
      return invalid("batch_size", "SIMOR requires batch one");
    std::vector<TensorSpec> inputs, outputs;
    const auto convert = [](const auto& descriptors, auto& specs) -> Status {
      for (const auto& descriptor : descriptors) {
        auto converted = tensor_spec_from_model_descriptor(descriptor);
        if (const auto* error = std::get_if<Error>(&converted))
          return *error;
        specs.push_back(std::get<TensorSpec>(std::move(converted)));
      }
      return {};
    };
    if (auto error = convert(cfg.input_tensors, inputs))
      return *error;
    if (auto error = convert(cfg.output_tensors, outputs))
      return *error;
    append({"simor_depth_map", inputs, outputs, {}}, {0, 1, 2, 3, 4, 5}, {0, 1, 2});
  } else if (cfg.graph_name == "feature_histogram") {
    append({"histogram", {image}, {{std::vector<std::int64_t>{b, 256}, DType::Int32}}, {}}, {0},
           {0});
  } else if ((cfg.graph_name == "grider_fast") || (cfg.graph_name == "track_descriptor")) {
    if (cfg.max_features <= 0 || cfg.max_features > 65536)
      return invalid("max_features", "invalid packed feature capacity");
    const TensorSpec features{std::vector<std::int64_t>{b, 1 + 3 * std::int64_t(cfg.max_features)},
                              DType::Int32};
    std::vector<TensorSpec> out{features};
    std::vector<std::size_t> written{0};
    const bool brief = cfg.graph_name == "track_descriptor";
    if (brief) {
      if (cfg.descriptor_words != 8)
        return invalid("descriptor_words", "BRIEF descriptors require exactly eight Int32 words");
      out.push_back({std::vector<std::int64_t>{b, cfg.max_features, 8}, DType::Int32});
      written.push_back(1);
    }
    append({brief ? "fast_brief" : "fast",
            {image},
            out,
            {{"threshold", cfg.threshold},
             {"output_encoding", "packed"},
             {"grid_columns", cfg.grid_x},
             {"grid_rows", cfg.grid_y},
             {"minimum_distance", cfg.min_px_dist}}},
           {0}, written);
  } else if (cfg.graph_name == "track_klt") {
    if (cfg.num_points <= 0 || cfg.num_points > 65536 ||
        (cfg.detect_new_features != 0 && cfg.detect_new_features != 1))
      return invalid("tracker", "invalid point capacity or detection mode");
    // Legacy TrackKLT supplies a fixed configured count, not a count prefix in
    // input_points. Retain this small immutable device input once per stage.
    result->constant_data.resize(std::size_t(cfg.batch_size) * sizeof(std::int32_t));
    const std::int32_t count = cfg.num_points;
    for (std::size_t i = 0; i < std::size_t(cfg.batch_size); ++i)
      std::memcpy(result->constant_data.data() + i * sizeof(count), &count, sizeof(count));
    if (cfg.win_half < 0 || cfg.max_iters < 0 || cfg.max_level < 0)
      return invalid("tracker", "tracker iteration/window/level parameters must be nonnegative");
    const std::vector<TensorSpec> tracker_inputs{
        image, image, TensorSpec{std::vector<std::int64_t>{b, cfg.num_points, 2}, DType::Int32},
        TensorSpec{std::vector<std::int64_t>{b, 1}, DType::Int32}};
    std::vector<TensorSpec> tracker_outputs{
        TensorSpec{std::vector<std::int64_t>{b, cfg.num_points, 2}, DType::Float32},
        TensorSpec{std::vector<std::int64_t>{b, cfg.num_points}, DType::Int32}};
    std::vector<std::size_t> written{0, 1};
    if (cfg.publish_error) {
      tracker_outputs.push_back({std::vector<std::int64_t>{b, cfg.num_points}, DType::Float32});
      written.push_back(cfg.detect_new_features != 0 ? 3U : 2U);
    }
    append({"tracker",
            tracker_inputs,
            tracker_outputs,
            {{"window_half", std::uint32_t(cfg.win_half)},
             {"max_iterations", std::uint32_t(cfg.max_iters)},
             {"pyramid_levels", std::uint32_t(cfg.max_level)},
             {"error_threshold", cfg.error_threshold},
             {"min_eig_threshold", cfg.min_eig_threshold},
             {"require_convergence", cfg.require_convergence}}},
           {0, 1, 2, SIZE_MAX}, written);
    if (cfg.detect_new_features) {
      if (cfg.max_features <= 0 || cfg.max_features > 65536)
        return invalid("max_features", "invalid detection capacity");
      append(
          {"fast",
           {image},
           {{std::vector<std::int64_t>{b, 1 + 3 * std::int64_t(cfg.max_features)}, DType::Int32}},
           {{"threshold", cfg.fast_threshold},
            {"output_encoding", "packed"},
            {"grid_columns", cfg.grid_x},
            {"grid_rows", cfg.grid_y},
            {"minimum_distance", cfg.min_px_dist}}},
          {1}, {2}, {0});
    }
  } else
    return invalid("graph", "unknown or contradictory visual graph identity");
  if (failure)
    return *failure;
  return result;
}
} // namespace simaai::neat::pipeline_internal::sima::kernel_lowering
