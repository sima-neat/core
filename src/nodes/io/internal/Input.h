#pragma once

#include "nodes/io/Input.h"

#include <utility>

namespace simaai::neat::internal {

struct InputAccess {
  static void warn_on_override(InputMemoryPolicy policy);

  // Core supplies resolved or saved options. PyNeat reports deprecation at assignment.
  static std::shared_ptr<Input> create(InputOptions options, std::string name = {}) {
    return std::shared_ptr<Input>(new Input(std::move(name), std::move(options), false));
  }
};

} // namespace simaai::neat::internal
