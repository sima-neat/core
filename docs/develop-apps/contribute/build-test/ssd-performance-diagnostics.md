---
title: Diagnose BoxDecode component latency
description: Retain performance evidence without changing the acceptance contract
---

# Diagnose BoxDecode component latency

Use this procedure when `yolov8s_boxdecode` fails its component-latency
budget. A passing FPS result does not override a failing component p99.

## Keep the measurement boundaries explicit

The current graph prepares numerical BoxDecode and its wire-publication adapter
as separate A65 members. Core owns the output wire format; Kernels owns the
numerical operation. Scheduler submits the checked members through Runner.

| Component | Begins | Ends | Included work |
|---|---|---|---|
| `boxdecode_backend_wall_v2.execution_envelope_wall` | Numerical decode invocation | Dependent wire-publication invocation completes | Decode, intervening scheduling and access work, wire encoding |
| `boxdecode_stage_wall_v2` | Complete-frame admission, before output acquisition | Retirement, finish and input release complete | Pool acquisition, binding, all member execution and finalization |

Neither stage timing nor backend timing includes that frame's own downstream
push. The backend span excludes any preceding conversion members. The stage
span includes them.

These are wall-time envelopes, not CPU utilization or pure kernel time. They
are deliberately different identities from the old `boxdecode_backend` and
`boxdecode_plugin_exclusive` spans. Do not compare unlike spans as proof of a
numerical-kernel regression, or remove queue time to make a result pass.

The checked-in weekly baseline requires 1,000 stage samples and an absolute stage
p99 limit. Backend p99 is reported for diagnosis and has no limit. The general
throughput tolerance does not widen the component limit. Keep that limit, fixtures,
warmups, iterations and deadlines unchanged during diagnosis.

## Check the workload and memory limits

`yolov8s_boxdecode` decodes the installed Core test extras image
`tests/images/people.jpg` (640x427 BGR). The scenario fails, and never skips,
when that image or the `SIMA_YOLO_TAR` model archive is missing, empty or
unreadable. It downloads nothing. Earlier weekly results used an image
downloaded at run time, normally 1280x720; do not compare them with results for
the installed image.

Only the performance matrix compares results with the checked-in baseline.
General metrics receive the baseline's 10% regression tolerance, so the
270,000 KB peak RSS value fails only above 297,000 KB. The 0.85 ms stage p99
limit is absolute. The CTest entry `yolov8s_boxdecode_perf_smoke` checks
execution, output and component completeness but compares no limits.

`rss_peak_kb` is the process lifetime peak (`ru_maxrss`), read after the
measured loop. It includes archive loading, image decoding, graph construction,
warmup, measurement and latency collection, and mapped libraries. It does not
identify which allocation owns the memory, and it does not include accelerator
memory that is not mapped into the process.

The scenario runs in the weekly long suite, after every standard scenario, as
the last matrix scenario selected by `--include-long`. CI runs it only through
the performance matrix. The CTest entry has the `long` label, which the CI
performance CTest step excludes, so run that entry yourself for local or
installed checks. Compare results only when they come from the same entry
point, Platform build, model archive, image, Core runtime and headers, and
`SIMA_MPK_EXTRACT_ROOT` and `SIMA_GST_REGISTRY_DIR` settings. The test
executable compiles default options such as `RunOptions{}` from the headers it
was built with, so do not run it against another Core runtime. The CI matrix
step leaves `SIMA_MPK_EXTRACT_ROOT` and `SIMA_GST_REGISTRY_DIR` unset, so model
extraction uses the default storage and the GStreamer registry uses `/tmp`. Its
job log lists the default extraction directories and the `/tmp` registry caches
before and after the matrix, and the SHA-256 of the installed image. The CI
performance CTest step sets both variables to directories under `RUNNER_TEMP`.
The commands below run the executable directly, as the matrix does: unset both
variables to match the matrix, or export both to new, empty directories to match
the CTest step's storage.

With `--include-long`, the matrix runs these scenarios in this order:

1. `runtime_session_sync_rgb`
2. `runtime_session_async_rgb`
3. `runtime_graph_realtime_gate`
4. `runtime_graph_fanout`
5. `runtime_graph_join_bundle`
6. `runtime_codec_mjpeg_decode`
7. `runtime_codec_h264_decode`
8. `runtime_codec_h265_decode`
9. `runtime_model_archive_load`
10. `yolox_seg_pose_payload_decode_representative`
11. `yolox_seg_pose_payload_decode_heavy`
12. `yolov8s_boxdecode`

The scenario stays weekly because it failed the rules for running on every pull
request. Those rules come from the unchanged limits, not from measurements. One
Modalix DevKit (Platform 3.0.0 B2372, Model Browser yolov8s w8a8 archive, image
SHA-256 `2f1bfa7634a64f7999ba5488ec904ad1f85bbc63d0fe4b9fe35f52abbf8c5f4f`) ran
10 qualification and 10 held-out matrix runs:

| Rule | Limit | Measured | Result |
|---|---|---|---|
| Peak RSS, every run | 282,150 KB (95% of 297,000) | 246,316-247,304 KB | Pass |
| Stage p99, every held-out run | 0.765 ms (90% of 0.85) | 0.704-0.859 ms; 0.794 and 0.859 ms over | Fail |
| Maximum/minimum over the 20 runs | 1.10 | RSS 1.004; stage p99 1.22 | Fail |
| Added performance-lane time | 27.6 s | 21.6 s, partial: CTest step and matrix only, without the encoder matrix or the matrix contract preflight | Pass |

Running it on every pull request needs no extra fixture preparation: the image
comes with the Core test extras, and every performance run already prepares the
YOLOv8s archive. Separately from those rules, the 0.859 ms held-out run also
exceeded the absolute 0.85 ms stage p99 limit, so that run failed the baseline.

To record how memory use changes during a run, run the installed executable on
the DevKit and sample it from outside the process:

```bash
: "${CORE_TESTS:?set the installed target test directory}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
"$CORE_TESTS/perf_yolov8s_boxdecode_test" > boxdecode-metrics.json &
pid=$!
while kill -0 "$pid" 2> /dev/null; do
  date +%s.%N
  grep -E '^(VmRSS|VmHWM|RssAnon|RssFile|RssShmem):' "/proc/$pid/status"
  cat "/proc/$pid/smaps_rollup"
  sleep 0.5
done > boxdecode-memory.log 2> /dev/null
wait "$pid"
```

The log is a time series without phase markers. Sampling can miss a short peak
and does not identify allocation owners; use an allocation profiler for that.
`SIMA_PERF_ITERS` and `SIMA_YOLOV8S_PERF_WARMUP` change the iteration and warmup
counts for diagnosis only. Results with those changes do not qualify the
baseline.

## Retain the existing evidence

The performance matrix now saves complete captured stdout and stderr for every
scenario attempt, including successful runs, failed runs, malformed output and
supervisor failures. Current scenarios either pass or fail; the result schema
still reads `SKIP` results saved by older matrix runs. Each result's
`run_meta.artifacts` points to a unique `scenario-logs/` directory containing:

- `stdout.log` and `stderr.log`: complete captured streams, not only their tails.
- `invocation.json`: command, working directory, iterations, deadline and the two
  trace-control environment values. It does not dump the whole environment.
- `outcome.json`: comparison result and available process/supervisor outcome.

Logs contain whatever the executable emits; review them before sharing. A
supervisor refusal may supply no process output. Empty logs are not proof that
a process ran, finished or released device resources. Preserve its failure
record and follow the normal recovery procedure.

For a separate diagnostic run, use the existing controls:

- `SIMA_NEAT_METRICS_RETAIN_TRACE=1` retains LTTng Common Trace Format (CTF) files.
- `SIMA_NEAT_METRICS_TRACE_DIR` selects their parent directory; the collector
  creates a unique child directory for each session.

Run the matrix **on the DevKit**, inside a fresh admitted hardware-test scope
with the correct installed providers and firmware. Configure these environment
values before admission; do not modify a live pinned qualification scope. This
guarded diagnostic procedure opts into the persistent supervisor through
`SIMA_HARDWARE_SUPERVISOR_SOCKET`; standard CI does not require it. The matrix
does not obtain board ownership or authorize firmware changes itself.

For example, from the target Core checkout, after selecting the installed test
directory and admitting the diagnostic environment:

```bash
: "${CORE_ROOT:?set the target Core checkout path}"
: "${CORE_TESTS:?set the installed target test directory}"
: "${SIMA_HARDWARE_SUPERVISOR_SOCKET:?use an admitted hardware-test scope}"
export SIMA_YOLO_TAR="${SIMA_YOLO_TAR:?set to the Model Browser yolov8s_w8a8_mpk.tar.gz}"
cd "$CORE_ROOT"
export SIMA_NEAT_METRICS_RETAIN_TRACE=1
export SIMA_NEAT_METRICS_TRACE_DIR="$CORE_ROOT/boxdecode-diagnostic-traces"
python3 tests/perf/tools/run_perf_matrix.py \
  --repo-root "$CORE_ROOT" \
  --prebuilt-tests-dir "$CORE_TESTS" \
  --include-long \
  --results-dir "$CORE_ROOT/boxdecode-diagnostic-results"
```

This runs the full weekly performance matrix, including `yolov8s_boxdecode`.
It does not rebuild providers. Use SDK cross-compilation and the DevKit launcher
for target programs; never execute AArch64 tests on an x86 host.

With trace retention, a nonempty trace-directory override, or an iteration
override, the result records `run_meta.execution_purpose: diagnostic`. Comparisons
and failure codes remain unchanged; the label is not permission to relax the
gate. Without those overrides it records `baseline_comparison`, which by itself
is not proof of a complete canonical CI run.

The requested trace parent is not the actual session identity. Read
`run_meta.measure_report.plugin_latency.trace_dir` and its collection status,
then archive that exact directory together with the result and scenario logs.
Preserve plugin instance, run, graph, frame and request identities from the CTF
records. Report missing events or trace loss rather than inventing correlations.
Reusing a results directory replaces top-level result JSON but preserves earlier
attempt-log directories; use fresh result and trace roots for separate campaigns.

## Attribute the cost before optimizing

Retained wall-span CTF can expose outliers and event identity, but cannot by
itself separate numerical time from the decode-to-publication scheduling gap.
Do not subtract independently calculated percentiles. Correlate the same frames
and collect these boundaries in a separately instrumented build if needed:

1. Output acquisition and binding/access preparation.
2. Member enqueue, worker start, execution begin and execution end.
3. Numerical decode end to publication execution begin.
4. Publication execution, access retirement, finish and input release.
5. Allocation, import, copied-byte and queue/wakeup counts in the warmed window.

Runner and Scheduler have private `SIMA_RUNTIME_TEST_TRACE` test seams, but
production builds disable them. Using those seams requires separately built,
matching providers and verified cross-thread/member correlation; enabling an
environment variable alone does not create those events. Keep instrumented
measurements separate from the final canonical performance result.

If dispatch dominates, first evaluate a generic bounded ready-work continuation
that preserves each admitted job and its current memory loans. Existing
`PreparedSequence` accepts persistent `BoundOperation` objects; it is not a
drop-in replacement for Scheduler's invocation-only DMA loans. Never pretend
those loans are persistent, run dependent work recursively inside completion
callbacks, or remove access epochs to save time.

If decode dominates, optimize the numerical implementation in Kernels with
output-parity checks. If acquisition or publication dominates, optimize that
measured path without adding hidden payload copies or weakening ownership.
Require fairness, bounded stack/capacity, failure propagation, rebinding,
retirement and accurate metric-boundary tests for any scheduling change.

Finally rerun the unchanged canonical matrix without diagnostic overrides.
Retain the original failed result; a diagnostic pass does not replace it.
