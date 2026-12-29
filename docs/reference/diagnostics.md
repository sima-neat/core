---
title: Diagnostics and debugging
description: Collect GraphReport diagnostics, runtime error codes, and graph metrics artifacts
sidebar_position: 9
---

# Diagnostics and debugging

## GraphReport

`GraphReport` captures structured diagnostics:
- pipeline string (for reproduction)
- canonical `error_code` (machine triage)
- `repro_note` (human summary + hint)
- node reports and owned element names
- bus messages and error details
- optional flow/timing counters

When an error occurs, `NeatError` carries a `GraphReport` you can log or
serialize.

## Error taxonomy

Framework errors use stable code families:

| Error code | Meaning | Typical fix |
| --- | --- | --- |
| `misconfig.pipeline_shape` | Invalid graph topology, ingress, stage selection, or option combination | Use an available input or stage and check Node connections and options |
| `misconfig.caps` | Framework caps-override, Node contract, or source frame-rate mismatch | Align the declared caps and frame rates |
| `misconfig.input_shape` | Missing input, wrong count, or incompatible shape, layout, or data type | Provide the expected inputs or configure model preprocessing |
| `misconfig.runtime_abi_mismatch` | Neat and a runtime plugin use incompatible ABIs | Install a version-matched Neat Library and runtime |
| `misconfig.graph_element_name` | A custom element cannot be assigned a stable Node name | Give custom elements stable, unique names |
| `misconfig.input_capacity` | Source image exceeds preprocessing input capacity | Increase `input_max_width` / `input_max_height`, or scale before the model stage |
| `misconfig.media_caps` | Adjacent GStreamer stages require incompatible media caps | Align format, resolution, and frame rate or insert conversion |
| `misconfig.media_format` | A stage received an unsupported media format | Configure a supported format or insert format conversion |
| `misconfig.tensor_dtype_missing` | Tensor contract has no dtype/format | Declare a supported tensor dtype in the upstream contract |
| `misconfig.option_out_of_range` | A model, preprocessing, or Node option has an unsupported value | Use a supported value or range shown by the diagnostic |
| `misconfig.kernel_request` | The kernel request violates the operation contract. | Correct the reported tensor specification or parameter before preparing the stage. |
| `misconfig.kernel_unsupported` | The kernel implementation or execution target does not support the request, or the EV74 firmware does not match the Neat Library. | Choose a supported implementation, target, and format with matching runtime and firmware. If the firmware does not match, see [Troubleshooting](/reference/troubleshooting#firmware-mismatch). |
| `build.parse_launch` | A `gst_parse_launch` failure has no more specific classification | Inspect the attached report for the parser context |
| `build.pipeline_syntax` | Custom GStreamer fragment syntax is invalid | Correct and validate the fragment with `gst-launch-1.0` |
| `build.plugin_missing` | A required GStreamer element or codec plugin is not installed | Install/replace it and check with `gst-inspect-1.0` |
| `build.property_invalid` | An element property is unknown or invalid | Check the property name and value with `gst-inspect-1.0` |
| `runtime.pull` | A pull failed without a more specific root cause | Inspect the attached report and first upstream error |
| `runtime.push` | Input submission is refused with no more specific cause | Check that the run and its input are open, call `Run::run` for sync mode, or supply a transferable frame |
| `runtime.element_failed` | A stage failed without a more specific mapping | Correct the reported stage and its upstream input |
| `runtime.output_timeout` | A kernel did not complete within its observation timeout | Retain affected buffers until completion or verified device recovery |
| `runtime.unexpected_eos` | The pipeline reached EOS before a required output | Check for premature source EOS and supply enough input |
| `runtime.kernel_binding` | A kernel buffer binding violates the prepared contract. | Check its span, alignment, access rights, retained ownership, and accessibility to the selected device. |
| `runtime.kernel_dependency` | An upstream dependency failed before the kernel could run. | Correct the upstream failure. Do not consume the affected dependent outputs. |
| `io.parse` | JSON or stage-configuration parse/schema failure | Validate configuration syntax and required fields |
| `io.open` | Graph save/load file open/read/write failure | Check path existence, permissions, and storage health |
| `io.file_not_found` | Input file does not exist | Correct the path and confirm the file exists on the DevKit |
| `io.permission_denied` | File or device is not readable | Correct ownership/permissions |
| `io.rtsp_connection_failed` | RTSP source cannot be contacted | Verify URL, reachability, server, and credentials |
| `io.camera_not_found` | Requested camera is unavailable | Select a reported camera or use the default |
| `io.model_not_found` | Requested model archive does not exist | Correct the model path and confirm it is installed |
| `io.source_ended` | Input source reached its normal end | Stop consuming it or provide more input |
| `codec.invalid_h264_stream` | Input has no valid H.264 frames | Supply a complete H.264 stream or correct the codec |
| `codec.decode_failed` | Decoder failed after accepting the stream | Verify the codec and input integrity |
| `codec.encode_failed` | Encoder could not encode the supplied frames | Verify input format, resolution, and encoder settings |
| `resource.memory_allocation_failed` | A required memory allocation failed | Reduce workload memory use and free memory used by other applications or pipelines |
| `resource.device_memory_exhausted` | Device DMA/CMA allocation failed | Reduce concurrent streams, resolution, or buffering |
| `resource.output_pool_exhausted` | Output buffers are in use, or too few zero-copy output loans are free to return a queued output | Release zero-copy outputs and their mappings, or use owned copies |
| `resource.buffer_too_small` | A buffer is smaller than its declared payload | Correct dimensions/stride or allocate the required bytes |
| `resource.disk_full` | A write failed because storage is full | Free space or choose another destination |
| `infra.dispatcher_unavailable` | Accelerator runtime cannot be acquired | Stop competing workloads and verify DevKit compatibility |
| `infra.accelerator_execution_failed` | Accelerator could not execute a model stage | Restart the pipeline and reduce concurrent accelerator work |
| `DispatcherUnavailable` | Legacy spelling of `infra.dispatcher_unavailable` | Migrate handlers to the canonical infrastructure code |
| `internal.plugin_failure` | A plugin failed without a user-actionable classification | Capture the report and contact support |

`PullError.code` uses the same taxonomy (not only exception paths).
See the [Error code catalog](/reference/error-codes) for the C++ and Python constant names and
migration guidance for applications that matched the previous coarse codes.

For exceptions from submission and option validation, catch `NeatError` and use its code
rather than matching the message prefix. A false return from `push` or `try_push`
still signals ordinary refusal, such as backpressure or input-side closure, not an exception.
A refused `Run::run` or `Model::Runner::run` submission throws `NeatError` with the code of the
terminal error when there is one, otherwise `runtime.push`. Waiting for output is unchanged: a
timeout or a closed stream throws `std::runtime_error` (`RuntimeError` in Python), and a terminal
error while waiting keeps its own report. When earlier zero-copy outputs keep a queued output from
being returned, the text of the timeout and `PullError.code` carry
`resource.output_pool_exhausted`.

Production messages intentionally omit GStreamer internals. Plugin debug
verbosity adds the raw GError domain/code, element factory, message, and
structured plugin details. Recognized credentials and URL secret parameters—including URI
userinfo, `auth`, `playback-token`, `hdnts`, `stream-key`, and `tkn`—are redacted before either
form is stored. Report-facing pipeline strings, Node fragments, reproducer commands, and
serialized JSON are redacted without changing the executable pipeline held internally.

## Programmatic handling

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);
  simaai::neat::Sample out;
  simaai::neat::PullError perr;
  const auto st = run.pull(500, out, &perr);
  if (st == simaai::neat::PullStatus::Error) {
    if (perr.code == simaai::neat::error_codes::kMediaCaps) {
      // Fix the incompatible upstream/downstream media contract.
    } else {
      // Handle another specific code, including future codes, or report it.
    }
  }
} catch (const simaai::neat::NeatError& e) {
  if (e.report().error_code == simaai::neat::error_codes::kPluginMissing) {
    // Install or replace the missing GStreamer component.
  }
}
```

## Debug knobs (environment)

Key environment variables (see [Architecture](/develop-apps/contribute/architecture) for detail):
- `SIMA_GST_DOT_DIR`: write DOT graphs for failures
- `SIMA_GST_BOUNDARY_PROBES`: boundary flow counters
- `SIMA_GST_ELEMENT_TIMINGS`: per-element timings
- `SIMA_GST_FLOW_DEBUG`: per-element flow counters
- `SIMA_GST_ENFORCE_NAMES`: enforce naming contract

To append redacted raw GStreamer context to `NeatError::what()` and
`GraphReport.repro_note`, set both variables for the failing command:

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` is not a Neat Library setting. Keep verbose output disabled in normal
operation; it is intended for short diagnostic runs and may contain deployment-specific paths or
media addresses even though recognized credential fields are redacted.

## Debug workflow

1) Capture `GraphReport.error_code` and bucket the failure by taxonomy first.
2) Capture `GraphReport.repro_note` for concrete context and built-in hint.
3) Capture pipeline text: `Graph::describe_backend()` or `last_pipeline()`.
4) Capture structured diagnostics: `MeasureReport::to_text()` or `NeatError::report()`.
5) Inspect `GraphReport.bus` for first terminal `ERROR` source + detail.
6) If runtime stalls/timeouts, enable boundary/element probes to localize flow stop.

Recommended support bundle:
- `error_code`
- `repro_note`
- full `pipeline_string`
- first 3-5 terminal bus errors (`GraphReport.bus`)
- environment overrides used in run/validate

## Customer graph performance artifact

For throughput/latency/power reporting, prefer the graph-run JSON export:

```cpp
Run run = graph.build(RunOptions{});

TelemetryMonitor telemetry_monitor; // board power, temperatures, CPU usage, and memory
telemetry_monitor.start();
auto scope = run.start_measurement();
// run your normal push/pull loop here, then:
auto report = scope.stop();
Telemetry telemetry = telemetry_monitor.stop();
std::cout << report.to_text() << telemetry;
```

The export keeps scopes explicit:

- `run.graph_metrics.throughput_fps` is the graph-level headline. `run.graph_metrics.power` is
  filled only by the deprecated `RunOptions::enable_board_power()`; use `TelemetryMonitor` instead.
- `run.node_metrics[]` contains node/plugin latency only; node/plugin power is intentionally absent.
- `latency_semantics` and `aggregation` tell you whether values are run-lifetime or measured-window deltas.
- `plugin_metrics_unattributed[]` preserves kernel/plugin rows that could not be mapped to exactly one node.

For a measured window, use `Run::start_measurement()` and pass the returned `MeasureReport` to
`run_to_json(run, report, ...)` / `save_run_json(run, report, ...)`. Measured-window node
`min_ms`/`max_ms` are marked unavailable because cumulative min/max counters cannot be subtracted
exactly without window-local counters.

Starting a new scope on the same run supersedes the earlier scope. When you stop the earlier scope,
it returns no latency samples or optional diagnostics, but still reports counter deltas, elapsed time,
and throughput from its own start to stop. These deltas can include operations also counted by the
newer scope. Stopping the earlier scope does not affect the newer scope's measurements.

Trace setup happens before measurement starts. If tracing is optional (`Auto`), the new scope
releases this run's previous collector first. If another run owns the collector, measurement
continues without tracing. If a required `Lttng` trace cannot start, the previous scope stays active.

With `MeasureOptions.include_edge_latency`, queue residence runs from insertion to committed dequeue
on one physical queue. Both must occur in the same window. Restoring an item while waiting for a
zero-copy loan keeps its original insertion time. A successful retry counts once, including the wait.
Evicted items contribute no sample. These samples count handoffs, not unique frames.
Percentiles are exact for up to 4,096 samples per queue. Above that,
the report warns that percentiles are unavailable and sets `reliable=false` for the row. The count,
total, average, minimum, and maximum still cover the full window and remain exact. Pad transport
rows have only a count, total, and average. Boundary flow rows have only a count.

For graph-backed runs, `input.push_count` counts accepted messages. `input.avg_push_us` covers
admission, including waits for capacity, not graph execution or the underlying stream's push cost.
`outputs_ready` counts publications to terminal queues, while `outputs_pulled` counts successful
pulls. `outputs_dropped` includes items evicted on terminal queue overflow and incoming items
dropped when all slots are reserved. Replacements count as publications; refused items do not.

Graph gaps are between successive successful pulls across all outputs and streams. Two pulls for
the same input also contribute a gap. Correlation misses do not interrupt gap timing. Linear runs
measure gaps between output arrivals instead.

Power note: the current DVT board can validate option plumbing and JSON shape, but its wattage
readings are not treated as numerically reliable. SOM hardware is the intended platform for
power-number validation.

## Common failures → fixes

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `missing ... plugin` | GStreamer plugin not found | Check `GST_PLUGIN_PATH`, run `gst-inspect-1.0 <plugin>` |
| `appsink 'mysink' not found` | Missing terminal `Output()` | Ensure `Output` is the last node in run/build pipelines |
| `caps_override is set; renegotiation disabled` | caps pinned | Remove `caps_override` or keep input caps fixed |
| `tensor caps change not supported` | Tensor shape/dtype change at runtime | Keep tensor shape/dtype stable (no renegotiation) |

For structured plugin errors and actionable hints, see
[Troubleshooting](/reference/troubleshooting).

## Platform runtime recovery

On Platform 3.0.0, an unavailable dispatcher is an error to investigate, not a
request to start legacy services. Core does not initialize MLA memory or reset
remote processors in response to a dispatcher error. The legacy recovery code
and script have been removed; use the platform-approved recovery procedure.

If a driver reports unknown completion, keep its DMA buffers and original pool
loans retained. Closing a file descriptor, stopping the application, or restarting
a service does not prove that hardware stopped accessing memory. Collect the
failure report and use the platform-approved recovery procedure before retrying.

### Keep Core and Scheduler packages matched {#keep-core-and-scheduler-packages-matched}

Install Core with the Scheduler package set selected for that Core release. Scheduler owns the matching Runner, Kernels, Codecs, and firmware dependencies. A matching public C++ ABI alone does not establish runtime compatibility.

Use the published dependencies selected by `build.sh`, or supply a complete matching Scheduler DEB set with `--scheduler PATH`. See [Local dependencies](/develop-apps/contribute/build-test/local-dependencies/).

For board updates, install the complete Core bundle using [Install or Update Neat Library](/getting-started/neat-library/install-or-update/). The selected Scheduler installer validates the package set and manages firmware activation. If validation fails, obtain the matching Core/Scheduler bundle; do not replace receipts or force individual incompatible runtime or firmware packages.
