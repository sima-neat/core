# 015 Run Multiple Streams in One Graph

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Advanced |
| Estimated Read Time | 20-25 minutes |
| Model | None |
| Labels | graph, multistream, scheduler, join |

## Concept

Run multiple logical streams through one public `Graph` and combine two named inputs into one deterministic bundle output — the pattern behind multi-camera or multi-source systems where related inputs must be aligned before downstream processing.

## Walkthrough

Earlier chapters pushed one input and pulled one output. Real multi-camera and parallel-branch systems are messier: several streams advance independently, and their results must be *rejoined* correctly before anything downstream can use them. This chapter shows the join primitive that makes that deterministic — a combine graph with two named inputs and one named output that emits a bundle only when both sides have produced the matching frame.

Every sample you push carries a `stream_id` and a `frame_id`. The combine policy `ByFrame` waits until both named inputs (`left` and `right`) have delivered a sample with the same `frame_id`, then emits a combined bundle. For each pair, the example checks that the bundle contains two fields and that the bundle and both fields carry the IDs that were pushed.

### Build the combine graph {#step-build-combine-graph}

`graphs::Combine` (C++) / `graphs.combine` (Python) returns a public `Graph` fragment. Pass `["left", "right"]` as the input names, `"combined"` as the output name, and `CombinePolicy.ByFrame` to select frame-ID matching. The C++ example prints the topology using `describe()`. Both call `build()` to create a runnable handle.

The output queue is bounded. Instead of allocating enough queue space for the full workload, this example pulls each joined bundle before pushing the next pair. Producer and consumer advance together, so memory use stays bounded as the frame count grows.

`CombinePolicy.ByFrame` matches on `Sample.frame_id`; `CombinePolicy.ByPts` is the alternative that matches on presentation timestamps (`Sample.pts_ns`) when frames don't share a clean frame index.

### Push the streams {#step-push-streams}

For each stream and frame, push a synthetic RGB sample into each named input with the same `stream_id` and `frame_id`. The formula `frame * streams + sid` gives each pair a frame ID unique across the entire workload. This matters because `ByFrame` matches on frame ID, not stream ID. Drain that pair's output before pushing the next pair.

**C++:** Each sample is constructed explicitly as a `Sample` wrapping a `Tensor` (HWC, UInt8, RGB) with `frame_id` and `stream_id` set. Check the bool returned by `run.push("left", sample)`. If it returns false, inspect `run.last_error()` for details.

**Python:** `make_rgb_sample(...)` builds the `Sample` from a NumPy array via `Tensor.from_numpy(...)`; `run.push("left", [sample])` takes a list of samples.

### Pull each joined bundle {#step-pull-bundles}

After pushing a pair, pull once from `"combined"` with a two-second timeout. Require a bundle with two fields, then compare its `stream_id` and `frame_id` and both fields' IDs against the pair just pushed. The bundle header takes its IDs from one input, so checking the header alone would miss a mismatch in the other field. Count the bundle only after these checks pass. This one-pair-at-a-time check does not assume outputs arrive in push order when several pairs are in flight.

**C++:** `run.pull("combined", timeout_ms)` returns an optional sample. The example stops if there is no output, the sample is not a two-field bundle, or any ID differs from the expected value.

**Python:** `run.pull("combined", 2000)` returns a sample or `None`. Apply the same checks and call `run.close()` in `finally` so the run also closes if a check fails.

## Run

This chapter needs no model archive. Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**.

Both `--streams` and `--frames` must be positive.

**Python:**
```bash
python3 share/sima-neat/tutorials/015_run_multiple_streams/run_multiple_streams.py \
  --streams 8 --frames 4
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_015_run_multiple_streams
./build/tutorials-standalone/tutorial_015_run_multiple_streams \
  --streams 8 --frames 4
```

The summary count is `streams * frames` when every pair passes its checks. The count alone does not verify pairing. With eight streams and four frames, expect the following summary after the first few bundle previews (C++ also prints the graph description):

```text
received=32 fields=2
[OK] 015_run_multiple_streams
```

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## Source Files
- C++: `tutorials/015_run_multiple_streams/run_multiple_streams.cpp`
- Python: `tutorials/015_run_multiple_streams/run_multiple_streams.py`
