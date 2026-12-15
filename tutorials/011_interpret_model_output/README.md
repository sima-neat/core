# 010 Read and Interpret Model Output

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 10-15 minutes |
| Model | None |
| Labels | output, patterns, sink |

## Concept

Run a graph on one frame and inspect the result before reading its payload. The one-shot calls in this example return a `TensorList` in C++ and a `Sample` in Python.

## Walkthrough

Check what the API returns before accessing the payload. In Python, a `Sample` can hold an individual tensor, a tensor set, or a bundle of named fields (as in chapter 009). The sample kind tells you which member to inspect.

Both examples run a minimal graph on one RGB frame and inspect the result. C++ checks the tensor list and prints the first tensor's rank. Python also reports the sample kind, whether its `.tensor` member is present, and how many fields it has.

### Configure the input {#step-configure-input}

Declare the input contract — pixel `format`, `width`, `height`, `depth` — matching the frame we will push. This is the same boundary contract used throughout these chapters.

### Compose the graph {#step-compose-graph}

Add an input node and an output node. With no model between them, the output carries the input frame, so you can focus on how each language presents the result.

### Run one frame {#step-run-frame}

Call `graph.run(...)` to process one frame synchronously. Neither example calls `build()` separately.

**C++:** Pass a vector containing the RGB frame to `graph.run(...)`. It returns a `TensorList` with one entry here.

**Python:** Pass `[input_sample]` to `graph.run(...)`. This overload returns a `Sample`.

### Inspect the result {#step-inspect-sample}

Check that a tensor is present and its `shape` is nonempty before reading its dimensions.

**C++:** Report `out.size()` and tensor presence, throw if empty or if `out.front().shape` is empty, then print `rank` from `shape.size()`. (The `fields=0` line is a placeholder — `TensorList` does not carry the bundle field structure that the Python `Sample` does.)

**Python:** The example receives a `SampleKind.TensorSet` with one tensor. It checks the list before accessing the first tensor and computing its rank. `has_tensor=False` means `.tensor` is unset, not that the result contains no tensors.

## Run

Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**. This chapter needs no model archive.

**Python:**
```bash
python3 share/sima-neat/tutorials/011_interpret_model_output/interpret_model_output.py
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_011_interpret_model_output
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_011_interpret_model_output
./build/tutorials-standalone/tutorial_011_interpret_model_output
```

Expected output (C++):

```text
outputs=1 has_tensor=yes fields=0
rank=3
[OK] 011_interpret_model_output
```

Expected Python output:

```text
sample_kind=SampleKind.TensorSet
has_tensor=False
num_fields=0
output_rank=3
```

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## In Practice

A checklist for reading a Python `Sample`.

### Classify before you read

- Check `.kind` first. The number of tensors alone does not determine the kind.
- For `SampleKind.Tensor`, check `.tensor` before using it.
- For `SampleKind.TensorSet`, read `.tensors` and check that it is nonempty before indexing. A tensor set can contain just one tensor.
- For `SampleKind.Bundle`, read `.fields`; do not assume `.tensor` is set.

### Validate the contract

- Confirm a tensor is present before dereferencing it.
- Confirm `shape` is non-empty before computing rank or indexing dimensions.
- Inspect `tensor.dtype` when the consumer expects a specific element type.

## Source Files
- C++: `tutorials/011_interpret_model_output/interpret_model_output.cpp`
- Python: `tutorials/011_interpret_model_output/interpret_model_output.py`
