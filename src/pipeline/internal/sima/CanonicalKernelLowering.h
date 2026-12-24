#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include <simaai/scheduler/client/kernel.h>

namespace simaai::neat::pipeline_internal::sima::kernel_lowering {
namespace rt = ::simaai::scheduler::client;
namespace gs = ::simaai::scheduler::client;
// These lower Core's own semantic/model contracts. No prepared numerical ABI
// object crosses into Scheduler, and checked executable ownership is retained.
// Has the Kernels package check `request` for the recipe's target, and appends the member that runs
// it on `ports` with the request beside it, from which another backend makes its own kernel. How a
// Node's contract gets its kernel: a member without its request runs on GStreamer alone.
struct MemberPorts {
  std::vector<gs::TensorStagePort> inputs, outputs;
  std::vector<std::size_t> dependencies = {};
};
rt::Result<rt::KernelInspection>
add_kernel_member(KernelStageRecipe& recipe, KernelStageRecipe::Request request, MemberPorts ports);
rt::Result<rt::TensorSpec> tensor_spec_from_model_descriptor(const sima_ev_tensor_desc&,
                                                             std::string_view meaning);
rt::Result<rt::TensorSpec> tensor_spec_from_model_descriptor(const AuthoredTensorDescriptor&);
rt::Result<std::shared_ptr<KernelStageRecipe>> check_transform_stage(const StageStaticSpec&);
rt::Result<std::shared_ptr<KernelStageRecipe>> check_visual_stage(const StageStaticSpec&);
bool visual_family(std::string_view);
} // namespace simaai::neat::pipeline_internal::sima::kernel_lowering
