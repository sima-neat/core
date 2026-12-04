/**
 * @file
 * @ingroup diagnostics
 * @brief Export a built NEAT Run's graph topology and runtime metrics as JSON.
 */
#pragma once

#include "pipeline/Run.h"

#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {

/**
 * @brief Options for exporting a built `Run` as graph JSON.
 *
 * The export is intentionally a snapshot: it does not stop or mutate the Run.
 * Export after the workload has drained but before `run.close()`; `close()` releases
 * the underlying Run core. If you need to stop the live pipeline before exporting,
 * call `run.stop()` instead so the Run handle remains exportable.
 */
struct RunExportOptions {
  /// Human-readable graph/run label in the JSON. Empty means "run".
  std::string label;
  /// Include runtime counters, latency, power, and per-segment pipeline strings.
  bool include_metrics = true;
  /// Include board power summary when enabled on the Run.
  /// @deprecated Use `TelemetryMonitor` for board telemetry.
  bool include_power = true;
  /// Include node-level latency metrics.
  bool include_node_metrics = true;
  /// Include per-plugin/kernel latency metrics when a MeasureReport is supplied.
  bool include_plugin_metrics = true;
  /// Include node metric rows that carry attribution metadata but no samples yet.
  bool include_empty_node_metrics = true;
  /// Pretty-print indentation, at most 1024; a negative value emits one-line JSON.
  int indent = 2;
  /// Free-form string metadata copied to the top-level "metadata" object.
  std::vector<std::pair<std::string, std::string>> metadata;
};

/// Backward-compatible name for callers that still use the old graph-run terminology.
using GraphRunExportOptions = RunExportOptions;

/// Serialize a built `Run` to `sima.neat.graph_run` JSON. Returns empty string on error.
std::string run_to_json(const Run& run, const RunExportOptions& opt = {},
                        std::string* err = nullptr);

/// Serialize a built `Run` plus a measurement-window report to graph JSON.
std::string run_to_json(const Run& run, const MeasureReport& report,
                        const RunExportOptions& opt = {}, std::string* err = nullptr);

/// Atomically write `run_to_json(run, opt)` to `path` using `path + ".tmp"` then rename.
bool save_run_json(const Run& run, const std::string& path, const RunExportOptions& opt = {},
                   std::string* err = nullptr);

/// Atomically write `run_to_json(run, report, opt)` to `path`.
bool save_run_json(const Run& run, const MeasureReport& report, const std::string& path,
                   const RunExportOptions& opt = {}, std::string* err = nullptr);

/// Compatibility wrapper for existing graph-run JSON call sites.
inline std::string graph_run_to_json(const Run& run, const GraphRunExportOptions& opt = {},
                                     std::string* err = nullptr) {
  return run_to_json(run, opt, err);
}

/// Compatibility wrapper for measured graph-run JSON call sites.
inline std::string graph_run_to_json(const Run& run, const MeasureReport& report,
                                     const GraphRunExportOptions& opt = {},
                                     std::string* err = nullptr) {
  return run_to_json(run, report, opt, err);
}

/// Compatibility wrapper for existing graph-run JSON call sites.
inline bool save_graph_run_json(const Run& run, const std::string& path,
                                const GraphRunExportOptions& opt = {}, std::string* err = nullptr) {
  return save_run_json(run, path, opt, err);
}

/// Compatibility wrapper for measured graph-run JSON call sites.
inline bool save_graph_run_json(const Run& run, const MeasureReport& report,
                                const std::string& path, const GraphRunExportOptions& opt = {},
                                std::string* err = nullptr) {
  return save_run_json(run, report, path, opt, err);
}

} // namespace simaai::neat
