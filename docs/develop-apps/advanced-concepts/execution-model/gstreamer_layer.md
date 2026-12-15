---
title: GStreamer underneath
description: What the framework abstracts over GStreamer, what bleeds through, and when to reach for raw GStreamer.
sidebar_position: 3
slug: /develop-apps/advanced-concepts/gstreamer_layer
---

# GStreamer underneath

The Neat framework's pipelines run on GStreamer. Almost all of what's visible to the application — `Graph`, `Run`, `Node` — is a typed wrapper over GStreamer concepts. This page explains the layering: what gets hidden, what doesn't, and when raw GStreamer is the right answer.

## What the framework abstracts

| GStreamer concept | Framework abstraction |
|---|---|
| `gst-launch` text fragment | `Node::backend_fragment(int node_index)` |
| Element name (`name=…`) | `Node::element_names()`; many Nodes use `n<idx>_<role>` by default |
| Linear pipeline text | `Graph::describe_backend()` (when available) |
| Caps negotiation | `Graph::build()` validates caps via `NodeCapsBehavior` |
| `gst_element_set_state()` | `Graph::build(...)` and `Graph::run(...)` manage startup. |
| Bus messages | `GraphReport::bus` |
| `appsrc` push API | `Run::push()` (only on Nodes with `InputRole::Push`) |
| `appsink` pull API | `Run::pull()` |
| Per-element timing | `Run::start_measurement()` returns a `MeasureScope`; `scope.stop()` returns the `MeasureReport`. |

The `Run` returned by `Graph::build(...)` is live; there is no separate start call.

In normal application code, use Nodes rather than writing a launch string or calling the GStreamer C API directly.

## What bleeds through

A few GStreamer concepts the framework doesn't (and shouldn't) hide:

- **Caps semantics** — what fields a video / audio cap carries. Application code can read [`FormatTag`](/reference/cppapi/files/include-pipeline-formatspec-h) and inspect `Sample` metadata, which mirrors the relevant cap fields.
- **Buffer flags** — discontinuity, EOS, gap. The framework propagates these on `Sample` so application code can react to stream boundaries.
- **Event ordering** — GStreamer guarantees that events (caps, segment, EOS) flow in-order with buffers. The framework preserves this on the pull side.

Use `Graph::describe()` to inspect the public graph and its nodes. For supported linear graphs, `Graph::describe_backend()` shows the generated GStreamer pipeline text. For non-linear connected graphs, it shows an execution plan, not a single `gst-launch-1.0` command.

## When to reach for raw GStreamer

You don't need to in normal application code. The cases where it's appropriate:

- **Custom GStreamer plugins** — if you want a GStreamer element the framework doesn't ship as a Node, write a Node subclass that wraps your plugin and emits the right `backend_fragment()`.
- **Diagnostic tooling** — when a `GraphReport` provides a nonempty `report.repro_gst_launch`, use it as a starting point. The text can be redacted, and reproducing the failure may still need the same plugins, application-supplied inputs, and framework setup.
- **Plugin authoring** — SiMa's own GStreamer plugins (the `sima*` family) are documented in the plugin manifest ABI (see [`gst/SimaPluginStaticManifestAbi.h`](/reference/cppapi/files/include-gst-simapluginstaticmanifestabi-h)) and are loaded by the framework automatically.

## Element names

Many Nodes use `n<node_index>_<role>` by default, where `role` is a short identifier the Node author picks. Stable names help match diagnostics and timing to specific elements; they do not guarantee identical launch text or standalone reproduction. See the [Node API group](/reference/cppapi/groups/nodes) for the public Node wrappers.

## Further reading

- [Node APIs](/reference/cppapi/groups/nodes) — public Node wrappers and their backend fragments.
- [`Graph::describe()` and `Graph::describe_backend()`](/reference/cppapi/classes/simaai-neat-graph) — inspect the public graph or the backend description.
