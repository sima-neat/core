// The Session of a graph's matches by capture time (DataflowMatchRun.h): its Net, what a push into
// it checks, and why a pull of it found nothing.

#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowMatchRun.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/ErrorUtil.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <utility>

namespace simaai::neat::runtime {

namespace {

// A branch whose last item is used again keeps more items when they are small (the slots are its
// producer's own pool's): a position pushed at 100 Hz beside a slow model needs them.
constexpr std::uint32_t kHeldReused = 256;
constexpr std::size_t kSmallItem = 4096;

std::chrono::nanoseconds to_ns(std::chrono::milliseconds ms) {
  constexpr auto kMax = std::chrono::nanoseconds::max();
  return ms > std::chrono::duration_cast<std::chrono::milliseconds>(kMax)
             ? kMax
             : std::chrono::nanoseconds(ms);
}

// The match `match` behind `sources` (per branch) into `net`: its TimeMatch, whose index it gives,
// and a Fetch per Output, added to `fetched`.
std::uint32_t add_match(df::Net& net, const DataflowRunConfig& config,
                        const DataflowMatchConfig& match, std::size_t index,
                        std::span<const DataflowMatchSource> sources,
                        std::vector<DataflowMatchRun::Fetched>& fetched, df::Status& status) {
  df::TimeMatch::Options options;
  options.limit = to_ns(match.within);
  for (std::size_t k = 0; k < sources.size(); ++k) {
    const auto& reuse = match.branches[k].reuse;
    options.inputs.push_back({.spec = *sources[k].spec,
                              .hold = reuse && df::slot_bytes(*sources[k].spec) <= kSmallItem
                                          ? kHeldReused
                                          : sources[k].hold,
                              .reuse_age = reuse ? std::optional(to_ns(*reuse)) : std::nullopt});
  }
  const df::OperatorRef<df::TimeMatch> op = net.add<df::TimeMatch>(
      "match " + std::to_string(index) + " (" + match.name + ")", std::move(options));
  for (std::uint32_t k = 0; !status && k < sources.size(); ++k) {
    status = net.connect(sources[k].from, op.in(k), sources[k].link);
  }
  for (const std::size_t o : match.outputs) {
    const DataflowOutputConfig& output = config.outputs[o];
    const df::OperatorRef<df::Fetch> fetch =
        net.add<df::Fetch>("output " + std::to_string(o), df::TimeMatch::set_spec(),
                           df::Fetch::Options{.retained = 1});
    fetched.push_back({.output = o, .match = index, .fetch = fetch});
    if (!status) {
      status =
          net.connect(op.out(), fetch.in(),
                      df::LinkPolicy{.depth = output.terminal_depth,
                                     .overflow = output.terminal_drop ? df::Overflow::DropOldest
                                                                      : df::Overflow::Block,
                                     .stale_after = {}});
    }
  }
  return op.index;
}

void check(const df::Status& status, const char* where) {
  if (status) {
    pipeline_internal::throw_dataflow_error(*status, where, {},
                                            pipeline_internal::DataflowErrorSite::Build);
  }
}

std::string quoted(const std::string& name) {
  return "\"" + name + "\"";
}

std::string duration_text(std::int64_t ns) {
  char text[32];
  if (ns >= 1'000'000'000) {
    std::snprintf(text, sizeof text, "%.1f s", static_cast<double>(ns) / 1e9);
  } else {
    std::snprintf(text, sizeof text, "%.0f ms", static_cast<double>(ns) / 1e6);
  }
  return text;
}

const char* clock_name(ClockId clock) {
  switch (clock) {
  case ClockId::None:
    return "ClockId::None";
  case ClockId::Monotonic:
    return "ClockId::Monotonic";
  case ClockId::Tai:
    return "ClockId::Tai";
  case ClockId::SensorLocal:
    return "ClockId::SensorLocal";
  }
  return "ClockId::?";
}

// The rows of `match` in the Session's report, in its branches' order.
std::vector<df::MatchInputReport> rows_of(const df::Session& session,
                                          const DataflowMatchRun::Match& match) {
  std::vector<df::MatchInputReport> rows = session.report().matches;
  std::erase_if(rows, [&match](const auto& row) { return row.op != match.op; });
  return rows;
}

} // namespace

std::unique_ptr<DataflowMatchRun> add_dataflow_matches(
    df::Net& net, const DataflowRunConfig& config, const DataflowMatchedConfig& matched,
    std::span<const std::unique_ptr<DataflowInputPort>> ports,
    const std::function<DataflowMatchSource(const DataflowMatchConfig::Branch&)>& camera) {
  const char* const where = config.where.c_str();
  const auto feed_link = [&config](std::uint32_t depth, bool drop) {
    df::Overflow overflow = df::Overflow::Block;
    if (drop || config.link_policy == OverflowPolicy::KeepLatest) {
      overflow = df::Overflow::DropOldest;
    } else if (config.link_policy == OverflowPolicy::DropIncoming) {
      overflow = df::Overflow::DropIncoming;
    }
    return df::LinkPolicy{.depth = depth, .overflow = overflow, .stale_after = {}};
  };
  auto run = std::make_unique<DataflowMatchRun>();
  if (!matched.cameras.empty()) {
    run->clock = ClockId::Monotonic; // every camera's capture times are
  }
  df::Status status;
  for (const std::size_t i : matched.inputs) {
    const DataflowInputConfig& in = config.inputs[i];
    std::string why;
    // The build has checked that the declaration binds (DataflowGraphCompiler.cpp, derive_config).
    DataflowMatchRun::Fed& fed = run->feds[i];
    fed.port = ports[i].get();
    fed.binding =
        bind_dataflow_input(in.input, nullptr, &why, {where, error_codes::kInputShape}).value();
    const df::OperatorRef<df::Feed> feed = net.add<df::Feed>(
        "input " + (in.names.empty() ? std::to_string(i) : in.names.front()), fed.binding.spec,
        df::Feed::Options{
            .stream = df::StreamId{ports[i]->stream()}, .loans = in.feed_loans, .max_links = 0});
    fed.feed = feed.index;
    for (const std::size_t o : in.outputs) {
      const DataflowOutputConfig& output = config.outputs[o];
      const df::OperatorRef<df::Fetch> fetch = net.add<df::Fetch>(
          "output " + std::to_string(o), fed.binding.spec, df::Fetch::Options{.retained = 1});
      check(net.connect(feed.out(), fetch.in(), feed_link(output.link_depth, output.terminal_drop)),
            where);
      fed.fetches.push_back(fetch.index);
    }
  }
  for (const DataflowMatchConfig& match : matched.matches) {
    std::vector<DataflowMatchSource> sources;
    auto names = std::make_shared<std::vector<std::string>>();
    for (const DataflowMatchConfig::Branch& branch : match.branches) {
      if (branch.from == DataflowMatchConfig::From::Input) {
        const DataflowMatchRun::Fed& fed = run->feds.at(branch.source);
        sources.push_back(
            {.from = df::OperatorRef<df::Feed>{fed.feed}.out(),
             .spec = &fed.binding.spec,
             .link = feed_link(static_cast<std::uint32_t>(config.run.queue_depth), false),
             .hold = kDataflowMatchHeld});
      } else {
        sources.push_back(camera(branch));
      }
      names->push_back(branch.name);
    }
    const std::uint32_t op =
        add_match(net, config, match, run->matches.size(), sources, run->outputs, status);
    check(status, where);
    run->matches.push_back({.config = &match, .op = op, .names = std::move(names), .bound = {}});
  }
  return run;
}

void DataflowMatchRun::bind(df::Session& running) {
  session = &running;
  std::map<std::size_t, const DataflowInputPort::Bound*> bound;
  for (auto& [i, fed] : feds) {
    bound[i] = &fed.port->bind_shared(*this, std::move(fed.binding), fed.feed, fed.fetches);
  }
  feds.clear();
  for (Match& match : matches) {
    for (const DataflowMatchConfig::Branch& branch : match.config->branches) {
      match.bound.push_back(
          branch.from == DataflowMatchConfig::From::Input ? bound.at(branch.source) : nullptr);
    }
  }
}

std::unique_ptr<DataflowMatchRun>
start_dataflow_match(const DataflowRunConfig& config, const DataflowMatchedConfig& matched,
                     std::span<const std::unique_ptr<DataflowInputPort>> ports) {
  const char* const where = config.where.c_str();
  df::Net net;
  std::unique_ptr<DataflowMatchRun> run = add_dataflow_matches(net, config, matched, ports, {});
  df::PlanReport failure;
  df::CompileOptions options{
      .force_fine_clock = false, .retention_limit_bytes = 0, .failure_report = &failure};
#if defined(SIMANEAT_WITH_DATAFLOW_DEVICE_MEMORY)
  options.blocks = &df::runner::block_source(); // as an Input's own Session (DataflowInputPort.cpp)
#endif
  df::Result<df::Plan> plan = std::move(net).compile(options);
  if (const df::Error* error = df::failure(plan)) {
    pipeline_internal::throw_dataflow_error(*error, where, failure.mismatch,
                                            pipeline_internal::DataflowErrorSite::Build);
  }
  run->plan = std::get<df::Plan>(plan).report();
  df::Result<df::Session> session =
      std::get<df::Plan>(std::move(plan)).instantiate(df::SessionOptions{});
  if (const df::Error* error = df::failure(session)) {
    check(*error, where);
  }
  run->own.emplace(std::get<df::Session>(std::move(session)));
  run->bind(*run->own);
  check(run->own->start(), where);
  return run;
}

void DataflowMatchRun::check_capture_time(const Stamp& stamp, std::size_t input,
                                          const std::vector<std::string>& input_names,
                                          const char* where) {
  const ClockId item = stamp.source_time.clock;
  ClockId expected = clock.load(std::memory_order_relaxed);
  if (item != ClockId::None &&
      (expected == item ||
       (expected == ClockId::None &&
        (clock.compare_exchange_strong(expected, item, std::memory_order_relaxed) ||
         expected == item)))) {
    return;
  }
  std::string output;
  for (const Match& match : matches) {
    for (const DataflowMatchConfig::Branch& branch : match.config->branches) {
      if (output.empty() && branch.from == DataflowMatchConfig::From::Input &&
          branch.source == input) {
        output = "Output " + quoted(match.config->name);
      }
    }
  }
  const std::string verb = where; // "Run::push", also as "Run::push(name)"
  const std::string call = verb.substr(0, verb.find('(')) +
                           (input_names.empty() ? "" : "(" + quoted(input_names.front()) + ")") +
                           ": ";
  if (item == ClockId::None) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        call + output + " matches this input by capture time, and this item has none.", {},
        "tensor.with_stamp(stamp) with source_time set");
  }
  pipeline_internal::error_util::throw_session_error(
      error_codes::kInputShape,
      call + "this item's time is on " + clock_name(item) + ", and " + output + " matches on " +
          clock_name(expected) + ".",
      {}, "convert it before the push (a Sample names no clock: push Tensors)");
}

std::string DataflowMatchRun::timeout_reason(const Match& match, int waited_ms) const {
  const std::vector<df::MatchInputReport> rows = rows_of(*session, match);
  const auto name = [&match](const df::MatchInputReport& row) {
    return quoted((*match.names)[row.input]);
  };
  const df::MatchInputReport* oldest = nullptr; // of the branches whose items are used once
  const df::MatchInputReport* newest = nullptr;
  for (const df::MatchInputReport& row : rows) {
    if (!row.last.valid()) {
      return name(row) + " has given no item yet";
    }
    if (!row.reused) {
      oldest = !oldest || row.last.ns < oldest->last.ns ? &row : oldest;
      newest = !newest || row.last.ns > newest->last.ns ? &row : newest;
    }
  }
  if (!oldest) {
    return {}; // the Session is gone
  }
  const bool monotonic = oldest->last.clock == df::ClockId::Monotonic;
  const auto last_item = [&](const df::MatchInputReport& row) {
    return name(row) + " gave its last item " +
           (monotonic ? duration_text(dataflow_now_ns() - row.last.ns) + " ago"
                      : duration_text(newest->last.ns - row.last.ns) + " before " + name(*newest));
  };
  for (const df::MatchInputReport& row : rows) {
    if (!row.reused || row.missed == 0U) {
      continue;
    }
    const std::string given_up = row.missed == 1U
                                     ? "1 result was given up"
                                     : std::to_string(row.missed) + " results were given up";
    const std::chrono::milliseconds may_be = *match.config->branches[row.input].reuse;
    const std::chrono::nanoseconds age = to_ns(may_be);
    if (row.last.ns > newest->last.ns) {
      return name(row) + " has no item captured " +
             (may_be == std::chrono::milliseconds::max()
                  ? std::string()
                  : "at most " + duration_text(age.count()) + " ") +
             "before the others': " + given_up;
    }
    if (newest->last.ns - row.last.ns > age.count()) {
      return last_item(row) + " and may be " + duration_text(age.count()) + " old: " + given_up;
    }
  }
  const std::int64_t apart = newest->last.ns - oldest->last.ns;
  const std::int64_t within = to_ns(match.config->within).count();
  if (monotonic ? dataflow_now_ns() - oldest->last.ns > std::int64_t{waited_ms} * 1'000'000
                : apart > within) {
    std::string text = last_item(*oldest);
    const df::MatchInputReport* alone = nullptr; // the other branch that lost the most items
    for (const df::MatchInputReport& row : rows) {
      const std::uint64_t lost = row.unmatched + row.full;
      if (&row != oldest && lost > (alone ? alone->unmatched + alone->full : 0U)) {
        alone = &row;
      }
    }
    if (alone) {
      const std::uint64_t lost = alone->unmatched + alone->full;
      text += "; " + std::to_string(lost) + (lost == 1U ? " item of " : " items of ") +
              name(*alone) + " found no partner since the build";
    }
    return text;
  }
  if (apart > within) {
    return "every branch gives items, but the last ones of " + name(*newest) + " and " +
           name(*oldest) + " are " + duration_text(apart) + " apart and match_within is " +
           std::to_string(match.config->within.count()) + " ms";
  }
  return "no branch has given a newer item";
}

const DataflowMatchConfig::Branch* DataflowMatchRun::ended_branch(const Match& match) const {
  for (const df::MatchInputReport& row : rows_of(*session, match)) {
    if (row.ended && !row.reused) {
      return &match.config->branches[row.input];
    }
  }
  return nullptr;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
