// The mistakes an application can make in setting up a match by capture time (DataflowMatch.h).

#include "pipeline/runtime/DataflowMatch.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"

#include <algorithm>
#include <chrono>

namespace simaai::neat::runtime {

namespace {

constexpr std::size_t kMaxBranches = 8; // dataflow::TimeMatch::kMaxInputs

std::string quoted(const std::string& name) {
  return "\"" + name + "\"";
}

const char* policy_name(CombinePolicy policy) {
  switch (policy) {
  case CombinePolicy::None:
    return "None";
  case CombinePolicy::ByFrame:
    return "ByFrame";
  case CombinePolicy::ByPts:
    return "ByPts";
  case CombinePolicy::RoundRobin:
    return "RoundRobin";
  }
  return "?";
}

MatchMistake shape(std::string text, std::string hint = {}) {
  return {error_codes::kPipelineShape, std::move(text), std::move(hint)};
}

MatchMistake option(std::string text, std::string hint = {}) {
  return {error_codes::kOptionOutOfRange, std::move(text), std::move(hint)};
}

} // namespace

std::optional<MatchMistake> match_options_mistake(const std::string& output,
                                                  const OutputOptions& options, bool of_model) {
  if (!sets_match(options)) {
    return std::nullopt;
  }
  if (of_model) {
    return option(std::string("RouteOptions::output.") +
                  (options.match_within ? "match_within" : "reuse_last") +
                  ": a Model's Output has one branch");
  }
  const std::string subject = "Output " + quoted(output);
  if (!options.match_within) {
    return option(subject + " sets reuse_last without match_within");
  }
  if (options.combine_policy != CombinePolicy::None) {
    const std::string policy = policy_name(options.combine_policy);
    return option(subject + " sets match_within and CombinePolicy::" + policy,
                  "keep one: match_within matches by capture time, " + policy +
                      (options.combine_policy == CombinePolicy::ByFrame ? " by equal frame_id"
                       : options.combine_policy == CombinePolicy::ByPts
                           ? " by equal pts_ns"
                           : " forwards the items in turn"));
  }
  const auto negative = [&subject](const std::string& field, std::chrono::milliseconds value) {
    return option(subject + ": " + field + " is " + std::to_string(value.count()) + " ms",
                  "give 0 or more");
  };
  if (options.match_within->count() < 0) {
    return negative("match_within", *options.match_within);
  }
  for (const auto& [branch, age] : options.reuse_last) {
    if (age.count() < 0) {
      return negative("reuse_last of " + quoted(branch), age);
    }
  }
  return std::nullopt;
}

std::optional<MatchMistake> match_branches_mistake(const std::string& output,
                                                   const OutputOptions& options,
                                                   std::span<const MatchBranch> branches) {
  const std::string subject = "Output " + quoted(output);
  std::string names;
  for (std::size_t i = 0; i < branches.size(); ++i) {
    const MatchBranch& branch = branches[i];
    if (branch.name.empty()) {
      return shape("a branch of " + subject + " has no name (node " + branch.from + ")",
                   "put nodes::Output(\"name\") behind it");
    }
    if (std::any_of(branches.begin(), branches.begin() + static_cast<std::ptrdiff_t>(i),
                    [&](const MatchBranch& other) { return other.name == branch.name; })) {
      return shape("two branches of " + subject + " are named " + quoted(branch.name),
                   "give each its own nodes::Output(\"name\")");
    }
    names += (i == 0 ? "" : ", ") + quoted(branch.name);
  }
  if (branches.size() < 2U) {
    return shape(subject + " sets match_within, but " +
                     (branches.empty() ? "nothing" : "only " + names) + " reaches it",
                 "connect a second branch to " + quoted(output) + ", or remove match_within");
  }
  if (branches.size() > kMaxBranches) {
    return shape(subject + " matches " + std::to_string(branches.size()) +
                 " branches, and a match takes at most " + std::to_string(kMaxBranches));
  }
  for (const auto& [reused, age] : options.reuse_last) {
    if (std::none_of(branches.begin(), branches.end(),
                     [&](const MatchBranch& branch) { return branch.name == reused; })) {
      return option("reuse_last of " + subject + " names " + quoted(reused) +
                    "; its branches are " + names);
    }
  }
  if (options.reuse_last.size() == branches.size()) {
    return option("every branch of " + subject + " is in reuse_last, so nothing starts a result",
                  "remove one");
  }
  return std::nullopt;
}

MatchMistake match_on_gstreamer(const std::string& output, const OutputOptions& options) {
  if (!options.match_within) {
    return option("Output " + quoted(output) + " sets reuse_last without match_within");
  }
  return shape("Output " + quoted(output) +
                   " sets match_within, and matching by capture time runs on the Dataflow backend",
               "remove set_backend(RunBackend::GStreamer) (Python: pyneat.set_backend)");
}

void throw_match_mistake(std::string_view where, const MatchMistake& mistake) {
  pipeline_internal::error_util::throw_session_error(
      mistake.code, std::string(where) + ": " + mistake.text + ".", {}, mistake.hint);
}

} // namespace simaai::neat::runtime
