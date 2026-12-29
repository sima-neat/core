# Graph Pattern

1. Construct a `simaai::neat::Graph`.
2. For application-supplied inputs, add `nodes::Input(options)` with `InputOptions` matching
   the payload. For a pipeline that produces its own input, add a source node or group instead.
3. Add the model or other processing nodes, if needed, and end with `nodes::Output()` to
   read results in the application.
4. Build the graph, then drive the returned `Run`:

   - For application-supplied input, prefer `graph.build(inputs)` with a representative
     `TensorList` or `Sample`. Even one tensor goes in a list. For a multi-input model, seed
     with one tensor per input in `Model::input_specs()` order, not with a bundle.
   - For a source graph, call `graph.build()` (or pass `RunOptions`) and pull outputs
     without pushing input.

Use `run.run(inputs, timeout_ms)` for synchronous request/response on the built runner.
For separate submission and retrieval, check `run.push(inputs)` and use a bounded
`run.pull(...)`. For a single ordinary tensor request, `graph.run(inputs)` works without
keeping a `Run`. Send a bundle through a built `Run` as a one-item batch; see
[Tensor and Sample Contracts](tensor_sample_contracts.md).

See the [sync starter](../templates/graph_sync_main.cpp) and
[async starter](../templates/graph_async_main.cpp) for runnable examples.
