---
title: Per-frame attributes
description: Capturing selected multipart HTTP headers and reading them back from the decoded frame they arrived with
sidebar_position: 4
slug: /develop-apps/advanced-concepts/frame_attributes
---

# Per-frame attributes

Some cameras describe each frame in the transport that delivers it: a sequence number, a
capture timestamp, a channel name. Neat can carry a selected set of those values through
decode and hand them back on the `Sample` for the frame they belong to.

`Sample::attributes` is a plain string-to-string map. Neat copies it, keeps it associated
with its frame, and clears it when a destination buffer is reused. It never parses, merges,
or reinterprets a value. Keys and values must be valid UTF-8 and cannot contain an embedded
NUL byte because the GStreamer string representation cannot preserve them.

## What is guaranteed

> Selected multipart part headers remain associated with their decoded frame through the
> default `HttpMjpegDecodedInput` path, Queue/Branch, and Core Sample-to-GStreamer
> materialized boundaries.

That is the whole promise for a camera's frames in this release. For the frames that your program
pushes, see [Attributes of a frame you push](#pushed-frames). Anything outside it is listed under
[Unsupported paths](#unsupported-paths), and Neat fails graph construction rather than
silently dropping attributes.

## Attributes of a frame you push {#pushed-frames}

Set `attributes` on a `Sample` before you push it. The `Sample` that you pull for that frame
has them again, on both backends, through every `Output` that the frame reaches:

```cpp
simaai::neat::Sample frame = simaai::neat::make_tensor_sample("frame", tensor);
frame.attributes = {{"recording", "7"}, {"operator-note", "gate 3"}};
run.push("image", frame);

simaai::neat::Sample out;
if (run.pull("result", 1000, out) == simaai::neat::PullStatus::Ok) {
  const std::string recording = out.attributes["recording"]; // "7": this frame's own
}
```

- Each frame has its own. A frame pushed without attributes gives none, whatever came before it.
- When one push gives several frames (a Bundle), each field's attributes belong to its frame. The
  Bundle's own attributes are not used.
- A key or a value with a NUL byte or invalid UTF-8 throws `NeatError` with the code
  `misconfig.sample_attributes`. Nothing of that push is queued, and the next push works.
- A pull that gives a `TensorList` gives no attributes.
- The preprocess facts of a pushed `Tensor` (`Tensor::semantic.preprocess`) travel the same way, to
  the tensors of that frame's results. An image `Preproc` on the way gives its own instead.
- What a pushed `Tensor` says of itself (its layout, quantization, colour space or detection format)
  comes back with that frame, also when the Run was built with a tensor that says something else.
  Behind a stage, the result says what that stage made.
- In Python, `run.run([sample])` returns the `Sample` of the frame. `Run.pull`, which is
  deprecated, returns it on the GStreamer backend only.

On the Dataflow backend:

- The attributes also come out with the results of a model that has one input. In a
  [match by capture time](/develop-apps/development-workflow/match-by-capture-time), each field of
  the result has the attributes of its own frame, and the Bundle has none.
- An `Input` keeps the attributes of at most 16,384 frames that are still on their way. When an
  `Output` holds a frame while more than that pass by, a pull of the old frame returns
  `PullStatus::Error` with the code `runtime.pull` instead of a frame without its attributes. The
  next pull goes on. Pull every `Output` to avoid it. A frame pushed with a `duration_ns` or a
  `dts_ns` counts as one with attributes: a pulled `Sample` gives these back in the same way.

## Enabling capture

`HttpMjpegDecodedInput` captures attributes; no other source does. It runs on the GStreamer
backend. The Dataflow backend refuses it at `Graph::build` (`misconfig.pipeline_shape`): call
`set_backend(RunBackend::GStreamer)` before the program builds its first `Graph`.

Capture is off by default. Naming the headers you want turns it on.

```cpp
#include "nodes/groups/HttpMjpegDecodedInput.h"

simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions opt;
opt.url = "http://camera.local/stream";
opt.header_capture.headers = {"Image-Index", "Image-Time"};

auto source = simaai::neat::nodes::groups::HttpMjpegDecodedInput(opt);
```

Reading them back:

```cpp
simaai::neat::Sample sample;
if (run.pull(1000, sample) == simaai::neat::PullStatus::Ok) {
  const auto it = sample.attributes.find("image-index");
  if (it != sample.attributes.end()) {
    // it->second is the value this frame was sent with.
  }
}
```

The same surface in Python, where `attributes` is a live mapping — item assignment reaches
the underlying `Sample`, and assigning a dict replaces the contents:

```python
import pyneat

opt = pyneat.HttpMjpegDecodedInputOptions()
opt.url = "http://camera.local/stream"
opt.header_capture.headers = ["Image-Index", "Image-Time"]
source = pyneat.groups.http_mjpeg_decoded_input(opt)

# ... later, on a pulled sample:
index = sample.attributes["image-index"] if "image-index" in sample.attributes else None

sample.attributes["image-index"] = "42"     # reaches the Sample
sample.attributes = {"image-time": "..."}   # replaces the whole map
```

Python has no non-deprecated per-item metadata path yet: such a `sample` comes from `Run.pull`, which is deprecated, and its replacement `Run.pull_result` returns Tensors without `attributes`.

## Header rules

The configured list is an **allowlist**. An empty list disables capture entirely and leaves
the existing topology and behavior untouched.

| Rule | Behavior |
| --- | --- |
| Case | Configured names and emitted keys are normalized to ASCII lowercase; matching is case-insensitive. Read attributes back with lowercase keys. |
| Duplicates in the allowlist | Collapse after normalization. |
| Header repeated within one part | Last value wins. |
| Header absent from a part | Key is omitted. It is never inherited from a previous frame. |
| Header present but empty | Preserved as an empty string. |
| Whitespace | Only surrounding SP/HTAB is trimmed. Values are not otherwise reinterpreted. |
| MIME type | A present `Content-Type` must be `image/jpeg` (parameters are allowed). If absent, the JPEG payload check determines the part type. |
| JPEG payload | A part must contain exactly one complete JPEG from SOI through EOI. Truncated, empty, or concatenated images fail the stream. |
| Invalid input | Invalid header names, folded header lines, and CR/LF/NUL injection are rejected — the stream errors rather than being normalized into something safe-looking. |

Check for the key with `in` in Python or `count()` in C++. A present key can have an empty string as its value.

### Limits

Parsing fails rather than truncating when any of these is exceeded:

| Limit | Value |
| --- | --- |
| `kMultipartHeaderCaptureMaxHeaders` | 64 selected header names |
| `kMultipartHeaderCaptureMaxNameBytes` | 128 bytes per name |
| `kMultipartHeaderCaptureMaxLineBytes` | 8 KiB per header line |
| `kMultipartHeaderCaptureMaxBlockBytes` | 64 KiB per part header block |
| Multipart JPEG body | 64 MiB per MIME part |

A malformed allowlist is rejected at construction with `std::invalid_argument`.

## Unsupported paths {#unsupported-paths}

While capture is enabled, `HttpMjpegDecodedInput` refuses to build a graph containing
`use_videoconvert`, `use_videoscale`, `use_videorate`, or `extra_fragment`. Preservation
through those elements has not been proven, and a clear construction error is better than
metadata that quietly disappears mid-stream.

Attributes are also not defined for nodes that create a new logical Sample from several
inputs — models, joins, aggregators. Those nodes do not merge attributes.

## How it stays associated

Capture-enabled graphs use a private in-process element that parses part boundaries **and**
part headers in one state machine, so a part's headers are attached to the very buffer
carrying its bytes; there is no side channel that can drift. That element emits complete,
parsed JPEG frames, so `jpegparse` is not inserted on the capture-enabled path.
If attaching the selected attributes fails, the frame is not delivered and the stream
reports an error.

Through decode, the plugin snapshots the attributes of each accepted encoded picture and
restores them onto the decoded output the decoder correlates back to it — not onto whichever
output happens to arrive next. Every accepted picture reaches exactly one terminal result,
so reordering, drops, and output-pool reuse cannot shift a value onto a different frame.
The mechanism is codec- and transport-independent, which is what lets it extend to other
encoded sources later without redesign.

## Compatibility

`Sample` and the source option structs gained appended fields. Source code that uses them by
field name or aggregate initialization keeps compiling.

The binary layout of those public structs changed, so **already-built consumers must be
rebuilt**. The current Neat ABI/SOVERSION is **6**; the package version is
**%%release.core%%**. Install matching headers, runtime libraries and Python bindings.

## Adding another source later

The decoder path is generic. A new encoded source only needs to attach the nested attribute
structure to the buffer it hands the decoder; nothing in the decoder or in the Sample
boundaries is transport-specific. What each new source still owns is its own extraction rule
and its own explicit statement of which graph shapes it guarantees.
