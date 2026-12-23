#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// Matching by capture time (match_within and reuse_last, of an OutputOptions or of a
// Model::RouteOptions): the application's mistakes, and their texts. The graph compiler
// (DataflowGraphCompiler.cpp, qualify) collects the branches of each matching Output, and of each
// Model that matches its inputs, and asks here; DataflowBackendSelect.cpp asks for the refusal on
// GStreamer.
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

// What matches: an Output, or a Model of several inputs, whose options are then its RouteOptions'
// match_within and reuse_last in an OutputOptions.
struct MatchSubject {
  std::string name;
  bool model = false;
  std::string text() const {
    return (model ? "model \"" : "Output \"") + name + "\"";
  }
};

// One branch of a match: what one connection into it brings.
struct MatchBranch {
  /// Of the last named Output or Input it passes before the matching Output; the Model's input.
  std::string name;
  std::string from;       ///< the node it comes from, for messages
  std::size_t vertex = 0; ///< that node
};

inline bool sets_match(const OutputOptions& options) noexcept {
  return options.match_within.has_value() || !options.reuse_last.empty();
}

// The options alone; `of_model`: RouteOptions::output of a Model.
std::optional<MatchMistake> match_options_mistake(const MatchSubject& subject,
                                                  const OutputOptions& options, bool of_model);
// The options against the branches, in the order they were connected.
std::optional<MatchMistake> match_branches_mistake(const MatchSubject& subject,
                                                   const OutputOptions& options,
                                                   std::span<const MatchBranch> branches);
// A Model's Graph (Model::graph()) among others: its options, its `inputs`, and those of them that
// a connection reaches.
std::optional<MatchMistake> model_inputs_mistake(const MatchSubject& model,
                                                 const OutputOptions& options,
                                                 std::span<const std::string> inputs,
                                                 std::span<const std::string> connected);
// A matched Model whose inputs do not meet in one stage in front of the MLA, and one whose results
// go into another match, `into`.
MatchMistake model_without_common_stage(const MatchSubject& model);
MatchMistake matched_results_matched(const MatchSubject& model, const MatchSubject& into);
// The same in a build of the Model alone, whose push brings all inputs together.
std::optional<MatchMistake> model_build_mistake(const MatchSubject& model,
                                                const OutputOptions& options);
// The same on the GStreamer backend.
MatchMistake match_on_gstreamer(const MatchSubject& subject, const OutputOptions& options);

[[noreturn]] void throw_match_mistake(std::string_view where, const MatchMistake& mistake);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
