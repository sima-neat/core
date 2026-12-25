# Resize, color conversion, and normalization

Use the typed image frontends when you need one preprocessing operation rather
than a model's fused `Preproc`. They execute on EV74; they do not insert a CPU
fallback, repack, or payload copy.

```cpp
#include <neat.h>

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 480;
size.max_input_width = 1920;
size.max_input_height = 1080;
auto resize = simaai::neat::nodes::Resize(size);

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::NV12;
color.surface = simaai::neat::ImageSurfaceLayout::EncoderNv12;
auto convert = simaai::neat::nodes::ColorConvert(color);
```

Python exposes the same option types and `pyneat.nodes.resize`,
`pyneat.nodes.color_convert`, and `pyneat.nodes.normalization` factories.

## Input and output contracts

- **Resize** changes geometry and preserves the raw image format. Output dimensions
  are fixed. Input dimensions may vary within the prepared capacity; an omitted
  maximum uses the initial input dimension. Use `ResizeFit::Contain` for letterboxing
  or `Stretch` for independent axis scaling. The input format stays fixed.
- **ColorConvert** preserves dimensions and produces RGB, BGR, GRAY8, NV12, I420, or
  NV16. Packed YUYV input (`YUY2`) converts to RGB, BGR, or NV12 only; it requires
  even width and centered input chroma, and Resize and Normalization reject it.
  Input geometry and format are fixed when the node is first materialized.
  Construct a fresh node and graph to change them; rebuilding the same graph
  does not reset the node.
- **Normalization** accepts UInt8 RGB, BGR, or GRAY8 and produces a dense BF16
  tensor, not raw video. It preserves dimensions and channel order. As with
  ColorConvert, use a fresh node and graph to change materialized input geometry
  or format. Coefficients
  use semantic RGB order, including for BGR storage. The operation is
  `(x - float(mean * 255)) * float(1 / (stddev * 255))`, followed by the existing
  Preproc BF16 truncation. Standard deviations must be positive and finite.

GRAY8 output requires RGB, BGR, or GRAY8 input. To get GRAY8 from YUV, use two
nodes: YUV to RGB, then RGB to GRAY8. Convert YUV to RGB or BGR before
normalization. NV12 and I420 require even
width and height; NV16 requires even width and has full-height chroma. YUV
letterbox placement must meet the same chroma grid. Explicit source colorimetry
and chroma siting must agree with the authored policy. Interlaced and DV/alternate-line chroma are rejected. These
frontends process one frame per invocation, not ROI lists or frame batches.
Upstream scalar ROI results with complete affine provenance are not a new crop
request. A scalar ROI request without that provenance is rejected. Chaining
composes output-to-original coordinates.

EV74 bounds each source and output dimension to 4096 pixels. `BoxAverage` admits
at most eight touched component cells per axis, including chroma phase and
siting; a nonaligned eight-to-one reduction can therefore be rejected. Unsupported
geometry fails preparation rather than changing the interpolation or using A65.

## On the Dataflow backend {#dataflow-backend}

These nodes run on both backends: alone, one behind the other, and in front of a model or
another processing node. The image you pull has the same planes, strides, color and caps.
Behind a camera they read the camera's own frames. On the Dataflow backend, the default,
two things differ:

- `ColorConvert` and `Normalization` refuse a frame of another size or color at the push,
  with `misconfig.input_shape`, and the `Run` goes on. On GStreamer the push is accepted
  and the `Run` ends with `shape_change_requires_rebuild`. For frames of several sizes,
  put a `Resize` in front.
- A pushed NV16 frame is refused. Push it as NV12, without every second row of its chroma
  plane.

Between an `Input` and a `VideoSender` they prepare the frames that you push: see
[Send frames that your program pushes](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames).

On both backends, a model behind a `Resize` gives its boxes in the pixels of the resized
image, not of the frame you pushed.

### Behind a camera {#behind-a-camera}

Put the nodes behind `RtspDecodedInput`, `CameraInput`, or a decoder of your own:

```cpp
simaai::neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

simaai::neat::ResizeOptions size;
size.width = 640;
size.height = 360;

simaai::neat::ColorConvertOptions color;
color.output_format = simaai::neat::ImageFormat::RGB;

simaai::neat::Graph graph;
graph.add(simaai::neat::nodes::groups::RtspDecodedInput(camera));
graph.add(simaai::neat::nodes::Resize(size));
graph.add(simaai::neat::nodes::ColorConvert(color));
graph.add(simaai::neat::nodes::Output());
```

The first node reads the frame where the decoder or the camera wrote it, without a copy.
It takes these frames:

| Camera frames | First node |
| --- | --- |
| `NV12` or `NV16` | `Resize` with `Stretch` or `Contain`; `ColorConvert` to RGB, BGR, NV12, I420, or NV16 |
| `YUYV` (USB) | `ColorConvert` to RGB, BGR, or NV12 |

The Dataflow backend refuses the following. The first five rows are limits of the nodes
themselves, on both backends.

| Refused | Use instead |
| --- | --- |
| `ColorConvert` from a camera's frames to GRAY8 | Two nodes: to RGB, then to GRAY8. |
| `Normalization`, or `Resize` with `Cover`, on `NV12` or `NV16` frames; `Resize` or `Normalization` on `YUYV` frames | A `ColorConvert` to RGB or BGR in front. |
| `Contain` when a bar beside the picture has an odd size, such as 1920x1080 into 224x224 | A `ColorConvert` to RGB in front, or a size with the camera's aspect ratio. |
| `BoxAverage` to less than an eighth of the camera's width or height | Two `Resize` nodes, or another interpolation. |
| A frame larger than `max_input_width` or `max_input_height` | A larger maximum, or none. |
| A `Queue` that drops frames between two nodes | A `Queue` that blocks, or the dropping `Queue` right behind the decoder. |
| An encoder or a `VideoSender` behind these nodes | Pull the images and push them into an `Input` that feeds a `VideoSender`, or use the GStreamer backend. |

A camera whose size your options state is checked by `Graph::validate` and `Graph::build`
before it is opened. An `RtspDecodedInput` without `dec_width` and `dec_height` is checked
when the camera answers: the error then names the camera's frame, the node, and what to
change. The GStreamer backend needs both sizes for these nodes.

The caps of an image behind one camera state a frame rate only when the camera's options
state it, such as `dec_fps` or `CameraInputOptions::framerate_num`.

- **Several builds.** Each build sets the nodes to the camera's frames again, so you can
  build the same graph a second time for another camera size. Only a node that pushed
  frames have already fixed keeps its size.
- **Several cameras.** Cameras of different sizes can be merged in front of a `Resize`; all
  results have its size. In front of a `ColorConvert` all cameras need one size. A camera
  that comes back with another frame size ends, and the others go on.
- **A model behind the nodes.** Set its `preprocess.color_convert.input_format` to what the
  last node gives: `NV12` behind a `Resize` of `NV12` frames; `RGB` or unset behind a
  `ColorConvert` to RGB. The boxes are in the pixels of the image that the model reads, not
  of the camera's frame.

### The color of a camera's picture {#camera-color}

On both backends, the nodes take the color from their own options, not from the camera. The
default is BT.601, full range. Most IP cameras send limited range, where black is 16 and
white is 235. Converted to RGB with the default, such a picture has less contrast: black
becomes dark gray, and white becomes light gray.

From `NV12` and `NV16` to RGB or BGR, only full range exists today;
`ImageYuvRange::Limited` is refused. You can do this instead:

- Set the camera to full range, if it has that setting.
- If a model needs normalized RGB, correct the range in the `Normalization` behind the
  `ColorConvert`: a `mean` of 16/255 and a `stddev` of 219/255 for every channel turn black
  into 0 and white into 1.
- For a USB camera, capture `YUYV` and pass `camera_info(options).color` to
  `ColorConvertOptions::color`. From `YUYV`, limited range is converted correctly. A color
  other than the camera's is refused when the camera is opened.

If the camera uses BT.709, set `ImageColorOptions::matrix` to `ImageColorMatrix::Bt709`.
The caps of a YUV result state the color in the node's options, also when the camera sends
another one.

## Frame rate

These operations do not change the frame rate. Prepared raw-image output caps
preserve a known upstream rate, including fractional rates. Author it on the
Input or an upstream caps boundary when a downstream consumer requires it;
configuring an encoder's rate does not establish the input rate. An unknown rate
remains absent rather than becoming an invented default.

Image publication uses a strict cold boundary projection: a node without an
`OutputSpecProvider` makes the inherited rate unknown, even if it happens to
pass frames through. An explicit downstream caps boundary can establish the
rate again. This is stricter than the general best-effort OutputSpec projection.
Changing the prepared input rate requires a new run; bounded dynamic Resize
input geometry does not authorize frame-rate changes.

## Color and storage

`ImageColorOptions` selects the BT.601 or BT.709 matrix family. Direct YUV-to-YUV
operations support full or limited range and centered or cosited chroma in each
axis; they preserve the coding range and matrix, rather than converting them.
RGB/GRAY-to-YUV supports only full range with centered chroma. Other profiles
are rejected during preparation. These options do not perform transfer-function
conversion. Packed RGB/GRAY outputs
retain legacy full-range, centered YUV interpretation; requesting other
range/siting settings fails instead of silently approximating them. YUYV input to
RGB/BGR is the exception: it honors full or limited range.

`ColorConvertOptions::input_colorimetry` takes the source's GStreamer
colorimetry string, such as `usb_camera_info(...).colorimetry` for a YUYV
camera. It must name the primaries and transfer function and agree with the
matrix and range in `color`. The node then rejects input caps with other
colorimetry, and a strict H.264 encoder downstream signals it in the stream.
When it is empty, the default, the output is described from `color` alone. No
transfer-function conversion is performed. Graph JSON does not store this
colorimetry, so `Graph::save` rejects a graph that carries it.

A multi-plane result is **one image with one storage owner**. Plane offsets and
positive pitches come from `GstVideoMeta`; consumers must not assume tightly
packed planes. Public NV16 samples carry Y and UV planes, with UV shape
`[height, width]` interleaved bytes.

`ImageSurfaceLayout::Native` uses tightly packed RGB/GRAY rows and aligns YUV
pitches to 16 bytes. It preserves YUV row padding and inter-plane holes.
`EncoderNv12` uses the encoder's layout authority: a
64-byte-aligned pitch and luma storage height rounded to eight rows. EV74 writes
all declared row tails and storage-only rows on every invocation. No per-frame
CPU zero-fill is inserted. This surface option is valid only for NV12; it does
not add NV16 support to a codec that rejects NV16.

For YUV letterboxing, `ResizeOptions::yuv_padding` is raw `[Y, U, V]`. If omitted,
the output range determines black: `[0,128,128]` for full range or `[16,128,128]`
for limited range. `pad_value` remains the packed RGB/GRAY fill value and must
remain zero for YUV output.

The existing fused `Preproc` API and its model-derived behavior remain unchanged.
The new factories retain the canonical `Preproc` node kind for graph tooling.
