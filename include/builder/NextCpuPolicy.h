/**
 * @file
 * @ingroup builder
 * @brief Helpers for the legacy `next_cpu` downstream-processor hint.
 *
 * @deprecated Since 0.7, planned for removal in 1.0, together with
 * `PreprocOptions::next_cpu`. Core plans where a Node's output memory lives from
 * the connected consumers; no runtime plugin reads the `next_cpu` tags these
 * helpers convert.
 */
#pragma once

#include "builder/Deprecated.h"

#include <nlohmann/json.hpp>

#include <string>

namespace simaai::neat {

/**
 * @brief Processor domain a Node's downstream stage runs on.
 * @ingroup builder
 */
enum class NextCpuDomain {
  CPU,     ///< Application processor (general-purpose CPU).
  DSP,     ///< DSP (EV74).
  MLA,     ///< Machine-Learning Accelerator.
  Unknown, ///< Domain could not be determined.
  APU [[deprecated("Use NextCpuDomain::CPU. This name will be removed in a future release.")]] =
      CPU,
  CVU [[deprecated("Use NextCpuDomain::DSP. This name will be removed in a future release.")]] =
      DSP,
};

/**
 * @brief Encoded `next_cpu` value pair: the legacy integer and string forms.
 *
 * @ingroup builder
 */
struct NextCpuValue {
  int cpu_int = 0;             ///< Integer domain code.
  const char* cpu_str = "APU"; ///< String domain label.
};

/// @brief Convert a `NextCpuDomain` to its integer/string `NextCpuValue` pair.
SIMA_DEPRECATED("next_cpu is deprecated and planned for removal in 1.0")
NextCpuValue next_cpu_value(NextCpuDomain domain);

/// @brief Canonical string label for a `NextCpuDomain`.
SIMA_DEPRECATED("next_cpu is deprecated and planned for removal in 1.0")
const char* next_cpu_domain_name(NextCpuDomain domain);

/// @brief Parse a `NextCpuDomain` from its string label; unknown labels return `Unknown`.
SIMA_DEPRECATED("next_cpu is deprecated and planned for removal in 1.0")
NextCpuDomain next_cpu_domain_from_string(const std::string& value);

/// @brief Infer `NextCpuDomain` from a backend plugin id (e.g., `"sima_mla"` -> `MLA`).
SIMA_DEPRECATED("next_cpu is deprecated and planned for removal in 1.0")
NextCpuDomain next_cpu_domain_from_plugin_id(const std::string& plugin_id);

/**
 * @brief Stamp `next_cpu` fields into a Node's JSON config for the given domain.
 *
 * Updates the conventional locations (`root`, `params`, optionally `memory`)
 * with consistent values. Each `force_*` flag controls whether to overwrite a
 * pre-existing value at that location.
 *
 * @param j             JSON config to mutate in place.
 * @param domain        Target processor domain.
 * @param force_root    Overwrite root-level `next_cpu` if present.
 * @param force_params  Overwrite `params.next_cpu` if present.
 * @param force_memory  Overwrite `memory.next_cpu` if present (default false).
 * @return True if any field was changed.
 */
SIMA_DEPRECATED("next_cpu is deprecated and planned for removal in 1.0")
bool apply_next_cpu_json(nlohmann::json& j, NextCpuDomain domain, bool force_root = true,
                         bool force_params = true, bool force_memory = false);

} // namespace simaai::neat
