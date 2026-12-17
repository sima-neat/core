# 010 Send Multiple Inputs in One Sample

## Metadata
| Field | Value |
| --- | --- |
| Category | Models & Inference |
| Difficulty | Intermediate |
| Estimated Read Time | 15 minutes |
| Model | None |
| Labels | multi-input, samples, sync |

## Concept

Bundle several named tensors into one `Sample` and push it as a single inference event — the pattern for models that take more than one input, such as stereo frames, image + metadata, or sensor fusion.

## Walkthrough

Many real applications carry more than one input per inference event. Neat represents this as a **bundle sample**: a single `Sample` whose `fields` list holds multiple tensor payloads, each labeled with a `port_name`. The runtime keeps the fields together as one logical event, so `left` and `right` (or image and metadata) stay aligned through the pipeline. A model takes the fields in order, not by name; see [In Practice](#in-practice).

This chapter builds a tensor-in/tensor-out graph, bundles two named float tensors, pushes the bundle through, and reads the named fields back out. By the end you will have constructed a multi-field sample and confirmed both fields survived the round trip with their port names intact.

### Configure a tensor input {#step-configure-tensor-input}

This graph consumes raw tensors, not decoded images, so the input contract is declared as a tensor payload (`FP32`, with `width`/`height`/`depth`) rather than a pixel format. That tells the input node to accept tensor buffers directly.

**C++:** Set `in.payload_type = PayloadType::Tensor`.

**Python:** Set `inp.payload_type = pyneat.PayloadType.Tensor` and `inp.format = pyneat.Format.FP32`.

### Build the graph and a seed run {#step-build-seed-run}

We compose the same minimal `Input -> Output` topology from chapter 004 and `build()` it into a `Run`. `build()` needs a representative sample to lock in negotiated shapes, so we pass a single seed tensor (all zeros) of the same shape the real fields will use. By default, `build()` also pushes the seed through once as a startup check and discards that result, so the program reads only the bundle's result.

### Build the bundle {#step-make-bundle}

Now assemble the multi-input event. Each input gets a name via `make_tensor_sample(port_name, tensor)`. Here `left` is filled with `1.0` and `right` with `2.0` so you can tell them apart on the way out.

**C++:** `make_bundle_sample({...})` wraps the named fields into one `Sample` whose `kind` is `Bundle`.

**Python:** Create a `pyneat.Sample()` and call `append(...)` once for each named field.

### Push the bundle and read it back {#step-push-and-read}

Send a batch with one item: the bundle. A batch of the two fields would send them as separate events.

Iterate `out.fields`. Expect two fields named `left` and `right` in `field.port_name`. Both are `TensorSet` fields: read their tensor payload from `field.tensors`.

**C++:** Add the bundle to an empty batch with `batch.push_back(std::move(bundle))`. Call `run.run(batch, timeout_ms)` and check `out.kind == SampleKind::Bundle`.

**Python:** Call `run.push([bundle])`, then `run.pull(timeout_ms=...)` to read the result. Check that its kind is `pyneat.SampleKind.Bundle`.

## Run

Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**. This chapter needs no model archive.

**Python:**
```bash
python3 share/sima-neat/tutorials/010_feed_multi_input_model/feed_multi_input_model.py \
  --width 64 --height 48
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_010_feed_multi_input_model
./build/tutorials-standalone/tutorial_010_feed_multi_input_model \
  --width 64 --height 48
```

Expected output (C++):

```text
bundle_fields=2
  field=left has_tensor=yes
  field=right has_tensor=yes
[OK] 010_feed_multi_input_model
```

Expected output (Python):

```text
bundle_fields=2
  port=left has_tensor=True
  port=right has_tensor=True
```

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## In Practice

How to apply the bundle pattern beyond this two-field demo.

### Naming and routing

- A model matches bundle fields to its inputs by position, not by `port_name`. Put the fields in the order of `model.input_specs()`. If two inputs have the same shape, swapped fields are not detected.
- In this pass-through example, the output bundle keeps each field's `port_name`, so you can match the results to the inputs by name.

### Inspecting output bundles

- Always branch on `kind` first: a multi-field result is `SampleKind.Bundle`, and reading it as a single tensor will not work.
- A field may carry metadata rather than a tensor. Check its kind and payload: `TensorSet` stores tensors in `field.tensors`; `Tensor` stores one in `field.tensor`.

## Source Files
- C++: `tutorials/010_feed_multi_input_model/feed_multi_input_model.cpp`
- Python: `tutorials/010_feed_multi_input_model/feed_multi_input_model.py`
