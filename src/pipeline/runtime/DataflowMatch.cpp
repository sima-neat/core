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

std::string quoted_list(std::span<const std::string> names) {
  std::string out;
  for (const std::string& name : names) {
    out += (out.empty() ? "" : ", ") + quoted(name);
  }
  return out;
}

MatchMistake shape(std::string text, std::string hint = {}) {
  return {error_codes::kPipelineShape, std::move(text), std::move(hint)};
}

MatchMistake option(std::string text, std::string hint = {}) {
  return {error_codes::kOptionOutOfRange, std::move(text), std::move(hint)};
}

} // namespace

std::optional<MatchMistake> match_options_mistake(const MatchSubject& of,
                                                  const OutputOptions& options, bool of_model) {
  if (!sets_match(options)) {
    return std::nullopt;
  }
  if (of_model) {
    return option(std::string("RouteOptions::output.") +
                      (options.match_within ? "match_within" : "reuse_last") +
                      ": a Model's Output has one branch",
                  "set RouteOptions::match_within to match the Model's inputs");
  }
  const std::string subject = of.text();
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

std::optional<MatchMistake> match_branches_mistake(const MatchSubject& of,
                                                   const OutputOptions& options,
                                                   std::span<const MatchBranch> branches) {
  const std::string subject = of.text();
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
                 "connect a second branch to " + quoted(of.name) + ", or remove match_within");
  }
  if (of.model && std::all_of(branches.begin(), branches.end(), [&](const MatchBranch& branch) {
        return branch.vertex == branches.front().vertex;
      })) {
    return shape(subject + " sets match_within, but all its inputs come from node " +
                     branches.front().from,
                 "connect a second branch, or remove match_within");
  }
  if (branches.size() > kMaxBranches) {
    return shape(subject + " matches " + std::to_string(branches.size()) +
                 " branches, and a match takes at most " + std::to_string(kMaxBranches));
  }
  for (const auto& [reused, age] : options.reuse_last) {
    if (std::none_of(branches.begin(), branches.end(),
                     [&](const MatchBranch& branch) { return branch.name == reused; })) {
      return option("reuse_last of " + subject + " names " + quoted(reused) +
                    (of.model ? "; its inputs are " : "; its branches are ") + names);
    }
  }
  if (options.reuse_last.size() == branches.size()) {
    return option("every branch of " + subject + " is in reuse_last, so nothing starts a result",
                  "remove one");
  }
  return std::nullopt;
}

std::optional<MatchMistake> model_inputs_mistake(const MatchSubject& model,
                                                 const OutputOptions& options,
                                                 std::span<const std::string> inputs,
                                                 std::span<const std::string> connected) {
  if (const std::optional<MatchMistake> mistake = match_options_mistake(model, options, false)) {
    return mistake;
  }
  if (inputs.size() < 2U && options.match_within) {
    return shape(model.text() + " sets match_within and has one input", "remove match_within");
  }
  if (inputs.size() < 2U || (connected.empty() && !options.match_within)) {
    return std::nullopt;
  }
  for (const std::string& input : inputs) {
    if (std::find(connected.begin(), connected.end(), input) == connected.end()) {
      return shape("nothing reaches input " + quoted(input) + " of " + model.text() +
                       "; its inputs are " + quoted_list(inputs),
                   "connect a branch to every input");
    }
  }
  if (!options.match_within) {
    return shape("inputs " + quoted(connected[0]) + " and " + quoted(connected[1]) + " of " +
                     model.text() +
                     " come from different branches, and nothing says which of "
                     "their items belong together",
                 "set RouteOptions::match_within to match them by capture time, or push all inputs "
                 "together with Model::build");
  }
  return std::nullopt;
}

MatchMistake model_without_common_stage(const MatchSubject& model) {
  return shape(model.text() + " cannot match its inputs: they go to the MLA without a common stage "
                              "in front of it",
               "match at an Output and push the matched tensors");
}

MatchMistake matched_results_matched(const MatchSubject& model, const MatchSubject& into) {
  return shape("the results of " + model.text() + ", which matches its inputs, go on into " +
                   into.text() + " (another match)",
               "pull them, and push them with their stamp");
}

std::optional<MatchMistake> model_build_mistake(const MatchSubject& model,
                                                const OutputOptions& options) {
  if (options.match_within) {
    return shape(model.text() + " sets match_within, but Model::build pushes all its inputs "
                                "together",
                 "connect a branch to each input of Model::graph(route), or remove match_within");
  }
  return match_options_mistake(model, options, false);
}

MatchMistake match_on_gstreamer(const MatchSubject& of, const OutputOptions& options) {
  if (!options.match_within) {
    return option(of.text() + " sets reuse_last without match_within");
  }
  return shape(of.text() +
                   " sets match_within, and matching by capture time runs on the Dataflow backend",
               "remove set_backend(RunBackend::GStreamer) (Python: pyneat.set_backend)");
}

void throw_match_mistake(std::string_view where, const MatchMistake& mistake) {
  pipeline_internal::error_util::throw_session_error(
      mistake.code, std::string(where) + ": " + mistake.text + ".", {}, mistake.hint);
}

} // namespace simaai::neat::runtime
