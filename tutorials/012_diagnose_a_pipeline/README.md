# 012 Diagnose and Profile a Pipeline

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Intermediate |
| Estimated Read Time | <10 minutes |
| Model | None |
| Labels | diagnostics, debugging, observability |

## Concept

Triage a pipeline in three steps: check the graph with a representative input, run one measured frame, and inspect the `MeasureReport` diagnostics.

## Walkthrough

Before debugging individual elements, check the same minimal Input → Output graph you built in chapter 004. Can the graph accept its input? Does one run succeed? What do the measurement counters show?

### Check the graph with an input {#step-validate-graph}

This linear graph starts with an application-fed `Input()` node, so the check needs a representative frame. Use validation without an input for a source that can preroll while paused. For a live source, call `build()` and check for a frame with a bounded `pull()` instead.

**C++:** Before building the run, call `graph.validate(ValidateOptions{}, rgb)`. Validation with a frame checks caps and preroll only for a non-live input, so the example sets `is_live = false`. With the default live input it times out with `runtime.pull`, even for a working graph. An empty `error_code` means validation succeeded. If the code is nonempty, the example prints the report's `repro_note` and exits before building or measuring the run.

**Python:** `graph.build([tensor], ropt)` uses the frame to check the graph: the build pushes it once and drops the output. A failure raises an error before measurement; the example prints no separate validation line.

### Run one measured frame {#step-run-with-measurement}

Once the run is built, pass one deterministic frame to `run.run()` inside a `start_measurement()` window. `output_memory = Owned` asks for owned output buffers so the result stays valid after the call. The build stays outside the measurement window. If a `NeatError` occurs, inspect its structured diagnostics before profiling further.

### Read the runtime diagnostics {#step-read-diagnostics}

The example prints two `MeasureReport` counters (`inputs_enqueued` and `outputs_pulled`) and the length of the text report. For further diagnosis, capture the full report from `measured.to_text()` before escalating to the probes and DOT graphs described in [In Practice](#in-practice).

## Run

Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**. This chapter needs no model archive.

**Python:**
```bash
python3 share/sima-neat/tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_012_diagnose_a_pipeline
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_012_diagnose_a_pipeline
./build/tutorials-standalone/tutorial_012_diagnose_a_pipeline
```

Expected **C++** output (the report length varies by run):

```text
validate.error_code=
measure.inputs_enqueued=1 outputs_pulled=1
measure.text_size=...
[OK] 012_diagnose_a_pipeline
```

Expected **Python** output:

```text
inputs_enqueued=1 outputs_pulled=1
measure_text_size=...
```

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## In Practice

Structured diagnostics, the error taxonomy, debug knobs, and the plugin-failure workflow you reach for when `validate()` / `start_measurement()` / `MeasureReport` point at a problem.

### GraphReport

`GraphReport` captures structured diagnostics:
- pipeline string (for reproduction)
- canonical `error_code` (machine triage)
- `repro_note` (human summary + hint)
- node reports and owned element names
- bus messages and error details
- optional flow/timing counters

When an error occurs, `NeatError` carries a `GraphReport` you can log or serialize.

### Error taxonomy

Framework errors use stable code families:

| Error code | Meaning | Typical fix |
| --- | --- | --- |
| `misconfig.pipeline_shape` | Graph structure or entry point does not match the pipeline | Check node order (`Input()` first for push pipelines, `Output()` last for pull pipelines). For a linear push graph, use input-taking validation with `is_live = false` in C++, or a seeded build in Python. |
| `misconfig.caps` | Framework caps-override or adjacent Node contract mismatch | Align `caps_override` and declared Node contracts |
| `misconfig.media_caps` | Runtime GStreamer media negotiation mismatch | Align format, resolution, and frame rate or insert conversion |
| `misconfig.input_shape` | Input tensor/frame/sample shape/layout mismatch | Validate width/height/depth, layout, dtype, storage |
| `build.plugin_missing` | A required GStreamer element or codec is unavailable | Install/replace it and verify it with `gst-inspect-1.0` |
| `build.property_invalid` | A GStreamer property name or value is invalid | Check it with `gst-inspect-1.0 <element>` |
| `build.pipeline_syntax` | A custom GStreamer fragment has invalid syntax | Correct it and validate it with `gst-launch-1.0` |
| `runtime.pull` | A pull failed without a more specific cause | Inspect the attached report and first upstream error |
| `io.parse` | Saved-graph JSON parse/schema failure | Validate JSON and required node fields |
| `io.open` | Graph save/load file open/read/write failure | Check path existence, permissions, and storage health |

`PullError.code` uses the same taxonomy (not only exception paths).
This is a short triage list. See the [complete error code catalog](/reference/error-codes), including
the migration from the previous coarse runtime and build codes.

### Programmatic handling

```cpp
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

try {
  auto run = graph.build(input);  // may check the graph with input; keeps no output
  if (!run.push(input)) {
    // Not accepted: report run.last_error() and stop.
    return;
  }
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

### Debug knobs (environment)

Key environment variables (see [Architecture](/develop-apps/contribute/architecture) for detail):
- `SIMA_GST_DOT_DIR`: write DOT graphs for failures
- `SIMA_GST_BOUNDARY_PROBES`: boundary flow counters
- `SIMA_GST_ELEMENT_TIMINGS`: per-element timings
- `SIMA_GST_FLOW_DEBUG`: per-element flow counters
- `SIMA_GST_ENFORCE_NAMES`: enforce naming contract

For a short run with redacted raw GStreamer context appended to the error, use:

```bash
SIMA_NEAT_VERBOSE_LEVEL=2 \
SIMA_NEAT_VERBOSE_TOPICS=gstreamer \
./your-neat-application
```

`NEAT_LOG_LEVEL=debug` is not a Neat Library setting.

### Debug workflow

1. Capture `GraphReport.error_code` and bucket the failure by taxonomy first.
2. Capture `GraphReport.repro_note` for concrete context and built-in hint.
3. Capture pipeline text: `Graph::describe_backend()` or `last_pipeline()`.
4. Capture structured diagnostics: `MeasureReport::to_text()` or `NeatError::report()`.
5. Inspect `GraphReport.bus` for first terminal `ERROR` source + detail.
6. If runtime stalls/timeouts, enable boundary/element probes to localize flow stop.

Recommended support bundle:
- `error_code`
- `repro_note`
- full `pipeline_string`
- first 3-5 terminal bus errors (`GraphReport.bus`)
- environment overrides used in run/validate

### Common failures → fixes

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `missing ... plugin` | GStreamer plugin not found | Check `GST_PLUGIN_PATH`, run `gst-inspect-1.0 <plugin>` |
| `appsink 'mysink' not found` | Missing terminal `Output()` | Ensure `Output` is the last node in run/build pipelines |
| `caps_override is set; renegotiation disabled` | caps pinned | Remove `caps_override` or keep input caps fixed |
| `tensor caps change not supported` | Tensor shape/dtype change at runtime | Keep tensor shape/dtype stable (no renegotiation) |

### Debugging plugin failures

When a plugin fails, NEAT raises a `NeatError` whose message contains the GStreamer error and a structured debug string. Use the fields to locate the root cause quickly.

1. **Read the structured fields.** Look for the `debug` key/value fields in the error text:
   - `node`: the failing element name in the pipeline
   - `config_path`: JSON config file (if applicable)
   - `model_path`: model/pack path (if applicable)
   - `hint`: actionable fix guidance
   - `detail`: extra context such as missing keys or allocator state

   See the [Error Format Reference](/reference/error_format) for the full list.
2. **Confirm the pipeline context.** Use the pipeline string from `Graph::last_pipeline()` or from the error report:
   - Verify the `node` name appears in the pipeline.
   - Confirm the `config_path` exists and is readable.
   - For caps errors, check upstream elements that negotiate into the failing node.
3. **Apply common fixes.**
   - **Config errors**: verify JSON syntax, required keys, and any model paths.
   - **Caps errors**: add or fix parser elements (e.g., `h264parse`), ensure caps include required fields like `parsed=true`, `stream-format=byte-stream`, `alignment=au`.
   - **Allocator errors**: ensure upstream elements use the required allocator type (system vs. simaai memory/segment).
4. **Capture more diagnostics** with the debug knobs above (`SIMA_GST_DOT_DIR`, `SIMA_GST_FLOW_DEBUG`, `SIMA_GST_ELEMENT_TIMINGS`).

## Source Files
- C++: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.cpp`
- Python: `tutorials/012_diagnose_a_pipeline/diagnose_a_pipeline.py`
