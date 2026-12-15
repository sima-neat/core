# Recipes

## 1) Sync request/response pipeline

- For a single ordinary tensor request, use `graph.run(inputs)`.
- For a reusable runner or a bundle, build with a representative `TensorList`, then call `run.run(inputs, timeout_ms)` for each request. Pass a bundle to `run.run` as a one-item batch, not to `graph.build`. See the [sync starter](../templates/graph_sync_main.cpp).

## 2) Async streaming pipeline

- Build once with a representative `TensorList` or `Sample`; for a model, one tensor per input in `Model::input_specs()` order.
- Check `run.push(inputs)` in the producer (a bundle goes in a one-item batch) and call `run.pull(timeout_ms, sample, &error)` in the consumer. See the [async starter](../templates/graph_async_main.cpp).
- Call `run.close_input()` when done pushing and drain remaining output until `PullStatus::Closed`. Use bounded pulls and handle timeouts and errors explicitly.

## 3) Model pipeline via `Model`

- Construct a `simaai::neat::Model` from a compiled archive.
- Use `graph.add(model)` between the graph's own input and output nodes. See the [model template](../templates/model_runner_main.cpp).
- If no custom nodes are needed, consider `Model::run(...)` instead.

## 4) Source pipeline (no pushed input)

- In the `simaai::neat` scope, add the source with `graph.add(nodes::groups::RtspDecodedInput({.url = "rtsp://camera/stream"}))`, then add the terminal node with `graph.add(nodes::Output())`.
- Call `graph.build()` (or pass `RunOptions`), then pull from the returned `Run` with a timeout. Do not push into a source graph.

## 5) Validation-first flow

- Call `Graph::validate(...)` before execution.
- Inspect the returned `GraphReport` for contract errors. Inspect `NeatError::report()` for structured build errors, including plugin or caps issues.

## 6) RTSP serving flow

Use when you need to expose a Graph output over RTSP.

- Build a source-driven Graph whose output is an H.264 encoded stream.
- Call `Graph::run_rtsp(const RtspServerOptions&)`.
- Keep `RtspServerHandle` alive for serving lifetime.

## 7) Input caps and dynamic dimensions

- Use `InputOptions` to describe the input format and dimensions.
- Set `caps_override` only when you need to supply the full GStreamer caps string instead of deriving it from the input.
- Use `max_width`, `max_height`, and `max_depth` to bound pushed input and size pools. These bounds do not set the negotiated caps.

## 8) Model stage composition flow

Use when you need explicit model stages rather than a single opaque pipeline.

- Compose with:
  - `model.preprocess()`
  - `model.inference()`
  - `model.postprocess()`
- Or use `graph.add(model)` for the full model route without its own endpoints.
- For custom wiring, use public nodes such as `nodes::SimaBoxDecode(...)`.

## 9) Connected graphs

- Use named endpoints and `Graph::connect(...)` for explicit wiring.
- In the Core repository, see `tutorials/013_build_a_custom_data_graph/` and `tutorials/015_run_multiple_streams/`.

## 10) PCIe flow

Use for host/SoC send-receive and model execution via PCIe plugins.

- Verify plugin availability (`element_exists(...)` from `gst/GstHelpers.h`) before run.
- Configure explicit buffer sizing and sink/source options.
- Report missing required plugins rather than silently continuing.
