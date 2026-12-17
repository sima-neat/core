#pragma once

#include "nodes/io/Input.h"

namespace sima_test::legacy_input_policy {

// Fixtures that require a specific allocation still exercise the legacy values.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
inline constexpr auto Cma = simaai::neat::InputMemoryPolicy::Ev74;
inline constexpr auto Dms0 = simaai::neat::InputMemoryPolicy::Dms0;
inline constexpr auto SystemMemory = simaai::neat::InputMemoryPolicy::SystemMemory;
#if defined(_MSC_VER)
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif

} // namespace sima_test::legacy_input_policy
