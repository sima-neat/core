#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/internal/contract/ContractFacts.h"

#include <simaai/scheduler/client/error.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace simaai::neat::internal {

/// A kernel that Scheduler refused while a node contract was compiled. The text is
/// what the node reports; error() keeps the category, phase, field and rule.
class KernelPreparationError final : public std::invalid_argument {
public:
  KernelPreparationError(const std::string& message, ::simaai::scheduler::client::Error error)
      : std::invalid_argument(message),
        error_(std::make_shared<const ::simaai::scheduler::client::Error>(std::move(error))) {}
  const ::simaai::scheduler::client::Error& error() const noexcept {
    return *error_;
  }

private:
  std::shared_ptr<const ::simaai::scheduler::client::Error> error_;
};

/// For a provider that returns the text of an exception: keeps the first structured
/// error for the build that compiles the contract.
inline void keep_kernel_preparation_error(const std::exception& exception,
                                          const ContractCompileInput& input) {
  const auto* typed = dynamic_cast<const KernelPreparationError*>(&exception);
  if (typed && input.preparation_error && !*input.preparation_error)
    *input.preparation_error = typed->error();
}

/// Throws the NeatError for a device or firmware failure. Returns if the request
/// itself is wrong, so that the caller reports it in its own words.
void throw_if_device_preparation_error(const ::simaai::scheduler::client::Error& failure,
                                       const char* where, const std::string& pipeline_string);

} // namespace simaai::neat::internal
