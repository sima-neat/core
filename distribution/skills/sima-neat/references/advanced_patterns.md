# Advanced Patterns

## Plugin availability checks

Include `gst/GstHelpers.h` to check for required element factories before using
hardware-specific flows. For example, use
`simaai::neat::element_exists("neatkernelrunner")` for kernel-runner nodes or
check for `neatpciesrc` and `neatpciesink` for PCIe. Report a missing required
factory rather than silently continuing.

## `InputOptions` for application-supplied data

- Set the payload type, format, and dimensions to match the data you push.
- Use `caps_override` only to supply a full caps string, for example for multi-tensor caps.
- For variable dimensions, `max_width`, `max_height`, and `max_depth` bound pushed input
  and help size pools; they do not set caps.
- A model takes bundle fields by position: order them as in `Model::input_specs()`. A
  `port_name` does not reorder them, and swapped fields of equal shape are not detected.
  Named graph endpoints (`nodes::Input("name")`) are different: address them by name with
  `run.push(name, ...)`. Omit `buffer_name` unless you need a GStreamer buffer metadata name
  override.

## Sync vs async selection

Prefer synchronous execution for simple request/response paths and separate
push/pull for decoupled producer and consumer loops. In async code, use a
bounded pull and handle `PullStatus::Timeout`, `PullStatus::Closed`, and
`PullStatus::Error` separately. See the [async starter](../templates/graph_async_main.cpp).

## Output policy tuning

- Use `OutputOptions` with `nodes::Output(...)` to control buffering and clock synchronization.
  Choose a preset such as `OutputOptions::Latest()` or `OutputOptions::EveryFrame()`.
- Use `OutputTensorOptions` with `Graph::add_output_tensor(...)` to request a video format or
  size for an `UInt8` tensor. This helper adds the sink; its options do not configure sink buffering.

## Graph multistream orchestration

For multiple sources, use named endpoints and explicit connections where
needed. See `tutorials/015_run_multiple_streams/` in the Core repository for
an example with distinct per-stream results.
