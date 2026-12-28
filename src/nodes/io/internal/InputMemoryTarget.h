#pragma once

namespace simaai::neat {

struct InputOptions;
enum class InputMemoryPolicy;

namespace pipeline_internal {

enum class InputMemoryTarget { Unspecified, Cma, Dms0, SystemMemory };

constexpr bool is_device_input_memory(InputMemoryTarget target) {
  return target == InputMemoryTarget::Cma || target == InputMemoryTarget::Dms0;
}

InputMemoryTarget legacy_input_memory_target(const InputOptions& options);
InputMemoryPolicy legacy_input_memory_policy(InputMemoryTarget target);
const char* input_memory_target_name(InputMemoryTarget target);

} // namespace pipeline_internal
} // namespace simaai::neat
