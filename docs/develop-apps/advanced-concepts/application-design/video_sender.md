---
title: Send Video
description: VideoSender raw encoding and H.264, H.265 and MJPEG RTP/UDP output
sidebar_position: 2
slug: /develop-apps/advanced-concepts/video_sender
---

# Send Video

Use `VideoSender` when a Graph should send video to an external receiver. `VideoSender` returns a reusable `Graph` fragment, so add it with `Graph::add(...)`.

`VideoSender` sends H.264, H.265 or MJPEG over RTP/UDP. `FromRaw` encodes raw frames using `SimaEncodeOptions.type`, which defaults to H.264. `Passthrough` sends already encoded frames without re-encoding. The default UDP port is `video_port_base + channel`, with `video_port_base = 9000`.

| Codec | Raw encoder type | Encoded passthrough type | Default RTP payload type |
| --- | --- | --- | ---: |
| H.264 | `SimaEncodeType::H264` | `RtspCodec::H264` | 96 |
| H.265 | `SimaEncodeType::H265` | `RtspCodec::H265` | 98 |
| MJPEG | `SimaEncodeType::MJPEG` | `RtspCodec::MJPEG` | 26 |

Insight's RTP/WebRTC viewer supports H.264 and H.265, and MJPEG (RTP/JPEG, payload type 26) in releases after v0.0.8. With Insight v0.0.8 or earlier, MJPEG output needs another RTP/JPEG receiver.

If the receiver runs behind container port remapping, pass the mapped host and a matching `video_port_base` from the app.

## Send video on the Dataflow backend {#dataflow-backend}

A program runs on the Dataflow backend unless it [selects the GStreamer backend](/develop-apps/contribute/architecture#pushpull-runtime-model). On the Dataflow backend a `VideoSender` sends the decoded frames of a camera, or the frames that your program pushes, as H.264. It also sends a camera's own H.264 or H.265 stream as it is. The sections after this one describe the GStreamer backend.

### Send a camera's video {#dataflow-camera}

Make the sender with `VideoSenderOptions::FromRaw` and connect the camera to it. The camera can feed `Output`s, models and other senders as well, or only the sender:

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspDecodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspDecodedInput(camera);
neat::Graph graph;
graph.connect(source, neat::nodes::Output("frames"));
graph.connect(source, neat::nodes::groups::VideoSender(opt));
```

```python
camera = pyneat.RtspDecodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_decoded_input(camera)
graph = pyneat.Graph()
graph.connect(source, pyneat.nodes.output("frames"))
graph.connect(source, pyneat.groups.video_sender(opt))
```

- The camera is an `RtspDecodedInput`, or a `CameraInput` (MIPI or USB), that gives `NV12` frames. The hardware encoder reads them in place, without a copy, and each picture is sent as soon as it is encoded.
- The video has the size of the camera's frames. `H264RtpUdpFromRaw(width, height, fps)` must state that size.
- A level that is too low for the frame rate is raised at 1280x720 and 1920x1080. For another size, set a `level` that fits it, such as `5.1` for 3840x2160 at 30 frames a second.
- `async` has no effect.
- A graph that has only senders has nothing to pull. If its encoder fails, `Run::last_error()` says so with `codec.encode_failed`.

### Send a camera's stream as it is {#dataflow-camera-stream}

An IP camera already gives H.264 or H.265. To show it in a viewer, send that stream without decoding and encoding it again: make the sender with `VideoSenderOptions::Passthrough` and connect the camera's `RtspEncodedInput` to it. A decoder, a model behind it and `Output`s can stand beside the sender:

```cpp
namespace neat = simaai::neat;

neat::nodes::groups::RtspEncodedInputOptions camera;
camera.url = "rtsp://192.168.1.20/stream";

auto opt = neat::nodes::groups::VideoSenderOptions::Passthrough(
    neat::nodes::groups::RtspCodec::H264);
opt.host = "192.168.1.10";

const neat::Graph source = neat::nodes::groups::RtspEncodedInput(camera);
neat::Graph decoder;
decoder.add(neat::nodes::SimaDecode());

neat::Graph graph;
graph.connect(source, neat::nodes::groups::VideoSender(opt));
graph.connect(source, decoder);
graph.connect(decoder, neat::nodes::Output("frames")); // or your model
```

```python
camera = pyneat.RtspEncodedInputOptions()
camera.url = "rtsp://192.168.1.20/stream"

opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H264)
opt.host = "192.168.1.10"

source = pyneat.groups.rtsp_encoded_input(camera)
decoder = pyneat.Graph()
decoder.add(pyneat.nodes.sima_decode())

graph = pyneat.Graph()
graph.connect(source, pyneat.groups.video_sender(opt))
graph.connect(source, decoder)
graph.connect(decoder, pyneat.nodes.output("frames"))  # or your model
```

- **Codec.** The camera gives H.264 or H.265, and `Passthrough` names the same codec. For an H.265 camera, also set `RtspEncodedInputOptions::codec` and the decoder's `SimaDecodeOptions::type` to H.265; an `Output` of its access units cannot stand beside a decoder. Forwarding MJPEG needs the GStreamer backend.
- **What the viewer gets.** Each access unit as the camera made it, as soon as it arrives, with the camera's own time as its RTP time. Every keyframe has its SPS and PPS (for H.265 also its VPS) in front, so a viewer that joins later sees a picture from the next keyframe on. An `Output` of the same access units gets them there too, whatever `h264_parse_config_interval` says.
- **A network slower than the camera.** The sender never slows the camera or the decoder. Up to 16 access units wait, or as many as a `Queue` in front of the sender holds (256 at most). Beyond that, the sender leaves out the newest one until there is room, and a new keyframe replaces all that wait. The viewer then sees errors until the next keyframe. `MeasureReport::counters.outputs_dropped` counts the access units that were not sent whole.
- `async` has no effect. A link with `GraphLinkPolicy::RealtimeLatestByStream` in front of the sender is accepted and drops nothing.

### Send frames that your program pushes {#dataflow-pushed-frames}

Connect an `Input` to the sender and push each picture:

```cpp
namespace neat = simaai::neat;

neat::InputOptions frames;
frames.payload_type = neat::PayloadType::Image;
frames.format = neat::FormatTag::RGB;
frames.width = 1280;
frames.height = 720;
frames.fps_n = 30; // only the GStreamer backend needs it

neat::SimaEncodeOptions encode;
encode.fps = 30;
encode.bitrate_kbps = 4000;
auto opt = neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "192.168.1.10";

neat::Graph graph;
graph.connect(neat::nodes::Input("video", frames), neat::nodes::groups::VideoSender(opt));
neat::Run run = graph.build();

cv::Mat picture(720, 1280, CV_8UC3);
while (draw_next(picture)) { // your function: fills the RGB picture, false at the end
  const auto frame = neat::Tensor::from_cv_mat(picture, neat::ImageSpec::PixelFormat::RGB);
  if (!run.push("video", neat::TensorList{frame})) {
    break;
  }
}
run.close_input();
run.stop();
```

```python
frames = pyneat.InputOptions()
frames.payload_type = pyneat.PayloadType.Image
frames.format = pyneat.Format.RGB
frames.width = 1280
frames.height = 720
frames.fps_n = 30  # only the GStreamer backend needs it

encode = pyneat.SimaEncodeOptions()
encode.fps = 30
encode.bitrate_kbps = 4000
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "192.168.1.10"

graph = pyneat.Graph()
graph.connect(pyneat.nodes.input("video", frames), pyneat.groups.video_sender(opt))
run = graph.build()

for picture in pictures():  # your generator: RGB arrays of shape (720, 1280, 3), uint8
    if not run.push("video", [picture], copy=True, image_format=pyneat.PixelFormat.RGB):
        break
run.close_input()
run.stop()
```

- **Formats.** Push `NV12`, `RGB` or `BGR` frames. `NV12` is copied once into the encoder's layout. `RGB` and `BGR` are converted to `NV12` on the EV74. For another format, such as `GRAY8`, put a `ColorConvert` in front of the sender.
- **Size.** The width and height of the video must be even. The size is fixed for a `Run`: the one that the `Input` states, or else that of the first frame. A frame of another size is refused at the push with `misconfig.input_shape`, and the `Run` goes on. To send another size, build another `Run`.
- **Your own image nodes.** You can put `Resize` and `ColorConvert` between the `Input` and the sender. The last node must be a `ColorConvert` to `ImageFormat::NV12` with `ImageSurfaceLayout::EncoderNv12`.
- **Several senders.** One `Input` can feed several senders, but nothing else. To also give the frames to a model or an `Output`, push them into a second `Input`.
- **Time.** The RTP time of a frame is its `Sample::pts_ns`. Without one, the `Run` gives it the time of the push. State the time of all frames or of none, because the two clocks start at different points. `encode.fps` does not pace the frames. The encoder spreads the bitrate over it, so set it to the rate at which you push.
- **A program faster than the encoder.** `push` waits for room, so no frame is dropped. It returns `false` if the `Run` has stopped or no room came in time. `try_push` does not wait: [`RunOptions::overflow_policy`](/develop-apps/advanced-concepts/timing_model) decides whether it refuses the new frame or drops the oldest one. With one sender, `MeasureReport::counters.inputs_dropped` counts the dropped frames. With several senders and a policy that drops, one sender can miss a frame that another one sends.
- **End.** Call `close_input()` and then `stop()`. `stop()` first sends the frames that still wait, for up to two seconds. Without `close_input()` it drops them.
- **Color.** `RGB` and `BGR` become full-range `NV12`, with the BT.601 matrix up to 576 lines and BT.709 above. The H.264 stream states the matrix and the range, so a viewer can show the right colors. To choose the matrix, use your own `ColorConvert` and set `color.matrix`. The stream then states that one, but no color if you set `input_colorimetry`. For `NV12` that you push it states none, because only your program knows it. Viewers then usually assume limited range.
- **GStreamer backend.** The same program runs there if the `Input` states its frame rate with `InputOptions::fps_n`. Without it, no picture is sent. The Dataflow backend does not need it.

`level`, `async` and `Run::last_error()` work as for a camera's video.

### Dropped frames, memory and rate {#dataflow-sender-limits}

A camera's sender never slows the camera, the models or the `Output`s. When it falls behind, it drops its own oldest frame and sends the newest. Put a `Queue` in front of it to let more frames wait. That `Queue` drops as well, whatever its policy: the oldest frame, or the new one with `OverflowPolicy::DropIncoming`. A sender of pushed frames follows `RunOptions::overflow_policy` instead.

`MeasureReport::counters.outputs_dropped` includes the frames that senders dropped or could not send whole. With `SIMA_GRAPH_DEBUG=1`, `Run::stop()` also prints a line for each sender.

Each sender holds up to `num_buffers` frames in the encoder (2 when unset, 16 at most). One more of a camera's frames waits, or as many as its `Queue` holds. For pushed frames, `RunOptions::queue_depth` sets how many can wait, and a `Queue` adds its own. A frame takes about 1.5 MB at 1280x720 and 12.5 MB at 3840x2160.

All senders share one hardware encoder. As an order of size, it encodes about 340 pictures a second at 1280x720 in total, which is ten cameras at 30 frames a second. This is a measured value, not a guarantee. Beyond it, each camera's sender drops frames.

Pushed frames are copied or converted first. One Modalix board sent these at 30 frames a second each, also as an order of size and not a guarantee:

| Pushed frames | 1920x1080 | 1280x720 |
| --- | --- | --- |
| `NV12` | 4 streams | 8 streams |
| `RGB` | 2 streams | 4 streams |

With the receiver on the same board, no packet was lost, and 300 frames of 1280x720 that were pushed without a pause all arrived.

### What the Dataflow backend refuses {#dataflow-sender-refusals}

`Graph::build` refuses these with an error that names the sender or the node. The error also says how to select the GStreamer backend, which carries the other codecs and `sync`.

| Refused | Use instead on the Dataflow backend |
| --- | --- |
| H.265 or MJPEG encoding | `SimaEncodeType::H264` |
| `Passthrough` of MJPEG | A camera set to H.264 or H.265, or `FromRaw` behind the decoded camera, which encodes the frames again |
| `Passthrough` of access units that your program pushes | Push decoded frames, and send them with `FromRaw` |
| Results of a model, and a camera's frames behind image nodes such as `Resize` | Pull them, and push the pictures to send into an `Input` that feeds the sender |
| An `Input` that feeds a sender and also a model or an `Output` | An `Input` for the senders alone: push each frame into both |
| A `Queue` that drops between an `Input` and a sender | A `Queue` that blocks, and `RunOptions::overflow_policy` to drop at the push |
| `NV16` or `YUYV` frames | A camera, or a camera format, that gives `NV12` |
| Several cameras or `Input`s into one sender | A `VideoSender` for each, with its own `channel` |
| `sync = true` | `sync = false`: each picture is sent as soon as it is encoded |
| `EncoderInputPolicy::RequireDirect` for pushed frames | `EncoderInputPolicy::Compatible`, or your own `ColorConvert` with `ImageSurfaceLayout::EncoderNv12` in front of the sender |

## Raw Frames

Use the raw path when the pipeline input to `VideoSender` is raw video frames.
Neat selects the safe encoder ingress automatically:

```text
NV12 in a compatible DMA-BUF:
SimaEncode -> codec parser -> RTP payloader -> UdpOutput

CPU input or raw frames requiring conversion:
Convert/upload into encoder DMA-BUF -> SimaEncode -> codec parser -> RTP payloader -> UdpOutput
```

The codec selects the encoder, parser and RTP payloader together. The deprecated `H264RtpUdpFromRaw(...)` factory remains available and preserves its H.264 defaults. Compatible NV12 DMA-BUF input retains its backing
allocation. CPU-backed NV12 requires an upload; RGB, BGR, grayscale and I420
require conversion. Neat performs that work at the encoder-input boundary,
writing into the final DMA surface rather than staging a second copy inside
the encoder. Applications do not need to select a memory backend.

### Raw frame geometry and layout

`width` and `height` are the visible image dimensions. They do not need to be
multiples of 8, 16, or 32. For the NV12 and I420 4:2:0 formats, both dimensions
must be positive and even; the active codec, profile, level, and hardware define
the remaining minimum and maximum limits. For example, `680x382`, `672x384`,
and `642x480` are valid shapes when the installed encoder accepts them.

RTP/JPEG has stricter limits: MJPEG raw sending requires dimensions divisible by eight and within 8..2040 per axis. Encoded JPEG passthrough requires baseline JPEG with standard Huffman tables and dimensions representable by RTP/JPEG. Standalone encoding and RTP transport have separate size limits.

Hardware storage alignment is separate from visible geometry. Neat preserves
the requested dimensions in caps and produces encoder surfaces
with the pitch and storage height required by the hardware. A raw buffer with a
custom physical layout must carry `GstVideoMeta` with authoritative plane
offsets and strides. Without that metadata, the negotiated GStreamer layout is
used; property-driven file input must contain exactly one tightly packed frame
per buffer. Invalid, truncated, or unsupported layouts fail synchronously
instead of being partially copied.

### Strict encoder input {#strict-encoder-input}

Set `SimaEncodeOptions::input_policy` to `EncoderInputPolicy::RequireDirect`
(Python: `pyneat.EncoderInputPolicy.RequireDirect`) on the options passed to
`VideoSenderOptions::FromRaw`, and `VideoSender` never converts or copies raw
frames on the CPU. It requires H.264, NV12 input in the encoder's layout from a
`ColorConvert` with `ImageSurfaceLayout::EncoderNv12`, and an input frame rate
equal to the encoder's integer `fps`. Other input fails when the graph is built.
It signals the input's colorimetry, including primaries, transfer, matrix and
range, in the H.264 stream. A standalone `SimaEncode` whose `input_policy` is
`RequireDirect` applies the same rules. The default
`EncoderInputPolicy::Compatible` keeps the conversion described above. See
[Use a USB Camera](./usb-camera-input.md#view-yuyv-frames-as-h264) for a YUYV
camera viewer.

```cpp
simaai::neat::Graph graph;
const int channel = 0;

simaai::neat::SimaEncodeOptions encode;
encode.type = simaai::neat::SimaEncodeType::H265;
encode.fps = 30;
encode.bitrate_kbps = 2500;
encode.gop_length = 30;
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::FromRaw(encode);
opt.host = "127.0.0.1";
opt.channel = channel;
opt.video_port_base = 9000;

graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

Python:

```python
channel = 0

encode = pyneat.SimaEncodeOptions()
encode.type = pyneat.SimaEncodeType.H265
encode.fps = 30
encode.bitrate_kbps = 2500
encode.gop_length = 30
opt = pyneat.VideoSenderOptions.from_raw(encode)
opt.host = "127.0.0.1"
opt.channel = channel
opt.video_port_base = 9000

graph = pyneat.Graph()
graph.add(pyneat.groups.video_sender(opt))
```

Raw sending detects resolution from the input frames and preserves it without resizing.
Start a new run to send raw frames at a different resolution.
The legacy `H264RtpUdpFromRaw(width, height, fps)` factory retains its fixed input dimensions.

For MJPEG, select `SimaEncodeType::MJPEG` in C++ or `pyneat.SimaEncodeType.MJPEG` in Python and set `quality` from 1 to 100. Leave bitrate, rate control, profile, level, GOP and IDR settings unset. `FromRaw` copies the supplied options, so configure them before calling the factory.

The existing `opt.encoder` bitrate/profile/level overrides remain effective for raw H.264/H.265 senders. `sync=true` schedules sends against timestamps; the default `false` sends without that clock wait. `async=true` allows UDP sink startup to wait for its first buffer; the default is `false`. Python exposes this option as `async_`.

## Encoded frames

For encoded input, pass the stream codec to the passthrough factory. Neat
parses, packetizes, and sends the stream without re-encoding.

| Codec | C++ factory | Python factory | Default RTP payload type |
| --- | --- | --- | ---: |
| H.264 | `Passthrough(RtspCodec::H264)` | `passthrough(pyneat.RtspCodec.H264)` | 96 |
| H.265 | `Passthrough(RtspCodec::H265)` | `passthrough(pyneat.RtspCodec.H265)` | 98 |
| MJPEG | `Passthrough(RtspCodec::MJPEG)` | `passthrough(pyneat.RtspCodec.MJPEG)` | 26 |

Passthrough creates no encoder. The caller's codec selection must match the encoded input; encoder settings do not apply.

MJPEG, raw or passthrough, sends through `neatjpegudpsink` when the installed Scheduler provides it. That one sink reads each frame's JPEG headers, builds the RTP/JPEG packets and sends them over UDP, with no `jpegparse` in front of it when the input caps carry width and height (a USB camera, the encoder, an `Input` with sized caps). An input whose caps may lack dimensions, such as HTTP multipart MJPEG or an `Input` with `image/jpeg` caps only, keeps `jpegparse` in front of the sink. With an older Scheduler, Neat keeps `jpegparse`, `rtpjpegpay` and `udpsink`. The host, port, payload type, `sync` and `async` settings are the same for both.

When an RTSP source feeds both this sender and a `SimaDecode`, the default `async=false` lets Core render the sender behind a GStreamer `tee` in the source pipeline, so the source, sender, and decoder start, stop, and fail together. Set `async=true` (`async_` in Python) to keep them in separate pipelines.

H.265 example:

```cpp
auto opt = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(
    simaai::neat::nodes::groups::RtspCodec::H265);
opt.host = "127.0.0.1";
opt.channel = 0;
graph.add(simaai::neat::nodes::groups::VideoSender(opt));
```

```python
opt = pyneat.VideoSenderOptions.passthrough(pyneat.RtspCodec.H265)
opt.host = "127.0.0.1"
opt.channel = 0
graph.add(pyneat.groups.video_sender(opt))
```

### Fan out encoded RTSP to inference and preview

When one encoded RTSP source feeds both decoding/inference and `VideoSender`, connect the source directly to the sender.

```cpp
graph.connect(encoded_source, decoder);
graph.connect(decoder, detector, detector_link);
graph.connect(encoded_source, video_sender);
```

```python
graph.connect(encoded_source, decoder)
graph.connect(decoder, detector, detector_link)
graph.connect(encoded_source, video_sender)
```

The sender branch stays before `SimaDecode`, so it does not re-encode video or copy decoded frames to CPU.
