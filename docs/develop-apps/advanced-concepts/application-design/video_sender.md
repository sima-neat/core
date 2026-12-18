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

### Fan out an MP4 file {#fan-out-an-mp4-file}

An MP4 file fans out the same way. Use `FileInput`, `VideoTrackSelect` and `H264Parse` as the encoded source:

```cpp
simaai::neat::Graph encoded_source("encoded_source");
encoded_source.add(simaai::neat::nodes::FileInput("clip.mp4"));
encoded_source.add(simaai::neat::nodes::VideoTrackSelect(0));
encoded_source.add(simaai::neat::nodes::H264Parse(1));
```

```python
encoded_source = pyneat.Graph("encoded_source")
encoded_source.add(pyneat.nodes.file_input("clip.mp4"))
encoded_source.add(pyneat.nodes.video_track_select(0))
encoded_source.add(pyneat.nodes.h264_parse(1))
```

An MP4 file stores packetized access units: `stream-format=avc` or `avc3` for H.264, `hvc1` or `hev1` for H.265. Each branch receives them unchanged, including `codec_data`. The sender parses them itself. `SimaDecode` reads byte-stream access units only, so when a decoder branch receives packetized access units, Neat puts `h264parse` or `h265parse` in front of `SimaDecode`. The pipeline lists it with the decoder, under the decoder's name followed by `_parse` (`n<index>_decoder_parse` by default). An RTSP source already delivers byte-stream access units and needs no parser.

The parser in the decoder branch reads and rewrites the compressed data a second time. When every consumer of the source accepts byte-stream access units, replace the source's `H264Parse(1)` with a parser that produces them, and Neat adds no parser:

```cpp
simaai::neat::H264ParseOptions parse;
parse.enforce_caps = true;
parse.alignment = simaai::neat::H264ParseOptions::Alignment::AU;
parse.stream_format = simaai::neat::H264ParseOptions::StreamFormat::ByteStream;
encoded_source.add(simaai::neat::nodes::H264Parse(parse));
```

```python
parse = pyneat.H264ParseOptions()
parse.enforce_caps = True
parse.alignment = pyneat.H264ParseAlignment.AU
parse.stream_format = pyneat.H264ParseStreamFormat.ByteStream
encoded_source.add(pyneat.nodes.h264_parse(parse))
```

:::caution
With B-frames, pictures decoded behind a parser in the decoder branch come out in presentation order but carry the timestamps of the access units in decode order, for example 66, 166, 100 and 133 ms instead of 66, 100, 133 and 166 ms. This applies to the parser that Neat adds and to one that you add yourself. If your application uses picture timestamps, replace the source's `H264Parse(1)` with the byte-stream parser above. Do not add another parser to the decoder branch: the timestamps are right only when no parser runs there.
:::
