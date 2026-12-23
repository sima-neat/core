#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// Matching by capture time (OutputOptions::match_within, reuse_last): the application's mistakes,
// and their texts. The graph compiler (DataflowGraphCompiler.cpp, qualify) collects the branches of
// each matching Output and asks here; DataflowBackendSelect.cpp asks for the refusal on GStreamer.
// What runs a match is DataflowMatchRun.h. Core types only: compiled in every build.

#include "nodes/common/Output.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

// A mistake in how a match is set up, as the build throws it: "<where>: <text>", then the hint.
struct MatchMistake {
  const char* code = nullptr; ///< an error_codes:: family
  std::string text;
  std::string hint; ///< empty: the text says it all
};

// One branch of a matching Output: what one connection into it brings.
struct MatchBranch {
  std::string name; ///< of the last named Output or Input it passes before the matching Output
  std::string from; ///< the node it comes from, for messages
};

inline bool sets_match(const OutputOptions& options) noexcept {
  return options.match_within.has_value() || !options.reuse_last.empty();
}

// The options alone, of the Output named `output`; `of_model`: RouteOptions::output of a Model.
std::optional<MatchMistake> match_options_mistake(const std::string& output,
                                                  const OutputOptions& options, bool of_model);
// The options against the Output's branches, in the order they were connected.
std::optional<MatchMistake> match_branches_mistake(const std::string& output,
                                                   const OutputOptions& options,
                                                   std::span<const MatchBranch> branches);
// The same Output on the GStreamer backend.
MatchMistake match_on_gstreamer(const std::string& output, const OutputOptions& options);

[[noreturn]] void throw_match_mistake(std::string_view where, const MatchMistake& mistake);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
