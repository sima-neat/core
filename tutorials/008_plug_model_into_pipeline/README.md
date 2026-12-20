# 008 Plug a Model Into Your Pipeline

## Metadata
| Field | Value |
| --- | --- |
| Category | Graphs & Pipelines |
| Difficulty | Intermediate |
| Estimated Read Time | 15 minutes |
| Model | yolo_v8s |
| Labels | graph, composition, patterns |

## Concept

Drop a model into a `Graph` with `model.graph()` and `model.graph(options)` — two composition patterns that differ in how much wiring control you take, so you know which fits a quick run versus a multi-camera deployment.

## Walkthrough

Chapter 004 built a graph node-by-node. That is the most explicit path, but once you have a `Model`, you rarely want to hand-wire its internals. `model.graph(...)` hands you the model's pipeline as a group you drop into a `Graph` with one `add(...)`. The interesting question is *how much* of the boundary that group brings with it — and that is what `ModelRouteOptions` controls.

Both examples compose two routes for the same model: a runnable graph with its own public input and output, and an attached graph that expects a named upstream source, such as a camera. Both print the runnable route's GStreamer description. Only C++ prints the attached route's description too.

### Compose a runnable model graph {#step-model-graph}

The first pattern asks the model for a fully runnable graph. Setting `include_input = true` and `include_output = true` on the route options tells `model.graph(opts)` to inject explicit public input and output boundaries around the model group, so the resulting `Graph` can be built and run on its own with nothing else attached. `graph.add(model.graph(opts))` is the whole composition — that single `add` is what every pattern reduces to underneath. Printing `describe_backend()` shows the generated GStreamer pipeline string.

**C++:** Route options are `Model::RouteOptions`; the graph is `simaai::neat::Graph`.

**Python:** Route options are `pyneat.ModelRouteOptions`; the graph is `pyneat.Graph`.

### Configure attach-time route options {#step-route-options}

The second pattern attaches the model under an upstream source rather than giving it its own input. Here `include_input = false` drops the public input boundary (the frames will come from elsewhere), `include_output = true` keeps the output, and `upstream_name`, `name_suffix`, and `buffer_name` make the wiring and element names explicit. Consistent naming like this is what keeps backend graphs readable and diagnosable in multi-camera or multi-model deployments.

### Attach the model group {#step-attached-graph}

With those options set, `graph.add(model.graph(opts))` injects the same model group, now wired to attach to the named upstream instead of carrying its own source. It is the identical `add` call as the first pattern — only the route options changed — which is the point: composition is one operation, and `ModelRouteOptions` is the dial that decides what boundary the group brings with it.

**C++:** With a valid model archive, the example prints `describe_backend()` for both model routes. It then runs a separate `Input -> Output` graph and prints `direct_rank=3`.

**Python:** The example runs the separate `Input -> Output` graph first. After adding the attached model group with `add(...)`, it prints `attached_graph_built=True`. Despite the label, this confirms composition only: the example does not call `build()` on the attached graph or print its backend description.

## Run

Run the **Python** and **C++ (prebuilt)** commands from the **Neat install root** (the directory that contains `share/` and `lib/`); run the **build from source** commands from the **repo root**.

**Python:**
```bash
python3 share/sima-neat/tutorials/008_plug_model_into_pipeline/plug_model_into_pipeline.py \
  --model /tmp/yolo_v8s.tar.gz
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_008_plug_model_into_pipeline \
  --model /tmp/yolo_v8s.tar.gz
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_008_plug_model_into_pipeline
./build/tutorials-standalone/tutorial_008_plug_model_into_pipeline \
  --model /tmp/yolo_v8s.tar.gz
```

Expected C++ output with a valid model archive:

```text
model_graph_backend=
...
attached_graph_backend=
...
direct_rank=3
[OK] 008_plug_model_into_pipeline
```

Expected Python output:

```text
direct_rank=3
direct_graph_backend=
...
attached_graph_built=True
```

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## Source Files
- C++: `tutorials/008_plug_model_into_pipeline/plug_model_into_pipeline.cpp`
- Python: `tutorials/008_plug_model_into_pipeline/plug_model_into_pipeline.py`
