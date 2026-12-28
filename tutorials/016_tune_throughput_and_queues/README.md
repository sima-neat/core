# 016 Tune Throughput and Queue Depth

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 15-20 minutes |
| Model | None |
| Labels | performance, tuning, async, queues |

## Concept

Tune the async pipeline knobs that control behavior under load — queue depth and overflow policy — then measure what actually happened.

## Walkthrough

Use this example once your pipeline is producing correct results. Submit a fixed number of frames with nonblocking push attempts, pull the results, and check how the input queue depth and overflow policy affect the counts, latency, and push cost. Use the guidelines in [In Practice](#in-practice) to choose settings for your pipeline.

### Configure the run options {#step-configure-run-options}

Set `queue_depth` for each runtime queue and `overflow_policy` for `try_push(...)` when the input queue is full. The explicit `Output` node has its own bounded queue that does not drop frames. With `output_memory = Owned`, pulled tensors own their data. Call `build()` to start the asynchronous run.

**C++:** The overflow policy is parsed from `--drop` into `simaai::neat::OverflowPolicy::{Block,KeepLatest,DropIncoming}`; `graph.build(inputs, opt)` returns the run handle.

**Python:** The policy is resolved with `getattr(pyneat.OverflowPolicy, ...)`; `graph.build(inputs, opt)` returns the run handle.

### Push the workload and drain {#step-push-workload}

Reuse the same input container for each `try_push(...)` attempt. Under `Block`, if an attempt is refused, use `pull(...)` with a 10000 ms timeout to make room downstream, then retry the same frame. If the pull returns no output, fail rather than skip the frame. This works here because the graph produces one output per retained input; a graph that needs several inputs before producing output may need a different strategy.

After the burst, call `close_input()` and keep pulling with the same 10000 ms timeout until the pull reports `Closed`: in C++ with `pull(timeout_ms, sample, &error)`, in Python with `pull_status(...)`. A timeout or an error fails the run instead of waiting forever. Then the program stops the measurement and checks the totals; the next step reads the results.

### Read the measurement report {#step-read-measurement}

After draining, stop the measurement. Read `inputs_enqueued` and `inputs_dropped` from the report's `counters`. The example counts `outputs_pulled` itself, both during submission and during the drain. Every requested frame must be accounted for as either a pulled output or a policy drop. The report also shows average latency; `input` provides push cost and input renegotiation counts.

## Run

This chapter needs no model archive. Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**.

**Python:**
```bash
python3 share/sima-neat/tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py \
  --iters 32 --queue 4 --drop block
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_016_tune_throughput_and_queues
./build/tutorials-standalone/tutorial_016_tune_throughput_and_queues \
  --iters 32 --queue 4 --drop block
```

A successful `block` run with these arguments must enqueue and pull all 32 frames with no drops. Timings can vary, as can counts for the lossy policies. Example output:

```text
inputs_enqueued=32
inputs_dropped=0
outputs_pulled=32
avg_latency_ms=0.42
avg_push_us=18.0
renegotiations=0
[OK] 016_tune_throughput_and_queues
```

(The Python build prints the same keys without the trailing `[OK]` line.)

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## In Practice

Practical guidance for queue sizing, drop policies, presets, and output-lifetime safety.

### Queue sizing (`queue_depth`)

Heuristics:
- Start with `queue_depth = 4–16` for low‑latency pipelines.
- Increase queues if your producer is bursty or if downstream elements have variable latency (decode/MLA/postproc).
- Keep queues small if you need **freshest** frames (e.g., live camera preview).

### Overflow policy (`RunOptions::overflow_policy`)

- `Block`: on a full input queue, `try_push(...)` returns `false` without counting either an enqueue or a drop. Retry to preserve the frame.
- `DropIncoming`: a full input queue keeps its queued frames. The incoming frame counts as a drop, not an enqueue; do not retry it.
- `KeepLatest`: a new frame replaces the oldest frame in a full input queue. The new frame counts as an enqueue and the replaced frame counts as a drop.

For live feeds, `KeepLatest` usually yields the lowest end-to-end latency.

### Presets and renegotiation

Use `RunOptions::preset` to control latency/safety tradeoffs:
- `Realtime`: lowest latency, aggressive freshness behavior.
- `Balanced`: starts zero-copy when possible, runs startup probe checks, and falls back to copy mode if reliability trips.
- `Reliable`: conservative behavior and stable output ownership.

Input shape renegotiation is automatic for dynamic inputs (the `renegotiations` counter above reports how often it happened).

### Output lifetimes (`output_memory`)

- `output_memory = Owned`: returned `Tensor` owns its data.
- `output_memory = ZeroCopy`: tensor may reference runtime buffers reused after pull.
- `output_memory = Auto`: runtime chooses zero-copy first and falls back to owned where reliability requires it.

If you need to keep tensor data beyond the current step, call `clone()` or `cpu().contiguous()`.

### Buffer pool safety

- `RunAdvancedOptions::max_input_bytes` sets a hard upper bound on input buffer allocation.
- If a larger buffer is required, the runtime fails fast with an explicit error.

Use these to protect long‑running processes from unbounded allocations when inputs change size.

## Source Files
- C++: `tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.cpp`
- Python: `tutorials/016_tune_throughput_and_queues/tune_throughput_and_queues.py`
