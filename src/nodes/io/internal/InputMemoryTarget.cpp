#include "nodes/io/internal/InputMemoryTarget.h"

#include "nodes/io/Input.h"

namespace simaai::neat::pipeline_internal {

// Compatibility conversion for the deprecated input API.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
InputMemoryTarget legacy_input_memory_target(const InputOptions& options) {
  switch (options.memory_policy) {
  case InputMemoryPolicy::Ev74:
    return InputMemoryTarget::Cma;
  case InputMemoryPolicy::Dms0:
    return InputMemoryTarget::Dms0;
  case InputMemoryPolicy::SystemMemory:
    return InputMemoryTarget::SystemMemory;
  case InputMemoryPolicy::Auto:
    return options.use_simaai_pool ? InputMemoryTarget::Unspecified
                                   : InputMemoryTarget::SystemMemory;
  }
  return InputMemoryTarget::Unspecified;
}

InputMemoryPolicy legacy_input_memory_policy(InputMemoryTarget target) {
  switch (target) {
  case InputMemoryTarget::Cma:
    return InputMemoryPolicy::Ev74;
  case InputMemoryTarget::Dms0:
    return InputMemoryPolicy::Dms0;
  case InputMemoryTarget::SystemMemory:
    return InputMemoryPolicy::SystemMemory;
  case InputMemoryTarget::Unspecified:
    return InputMemoryPolicy::Auto;
  }
  return InputMemoryPolicy::Auto;
}
#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif

const char* input_memory_target_name(InputMemoryTarget target) {
  switch (target) {
  case InputMemoryTarget::Cma:
    return "cma";
  case InputMemoryTarget::Dms0:
    return "dms0";
  case InputMemoryTarget::SystemMemory:
    return "system";
  case InputMemoryTarget::Unspecified:
    return "auto";
  }
  return "auto";
}

} // namespace simaai::neat::pipeline_internal
