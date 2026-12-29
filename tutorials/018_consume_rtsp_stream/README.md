# 018 Consume a Live RTSP Stream

## Metadata
| Field | Value |
| --- | --- |
| Category | Cameras & Streaming |
| Difficulty | Intermediate |
| Estimated Read Time | 5-10 minutes |
| Model | None |
| Labels | rtsp, h264, h265, streaming, input-group, live-input |

## Concept

Attach a live H.264 or H.265 RTSP stream to a `Graph` with the
`RtspDecodedInput` fragment. The fragment connects to RTSP, selects the matching
RTP depacketizer and parser, and decodes the stream into raw frames.

## Walkthrough

This is the first chapter where input originates *outside the program*. Earlier chapters manufactured test images or read files from disk; here, frames arrive continuously from a network stream and you consume them as fast as you pull. The mechanism is a reusable `Graph` fragment, `RtspDecodedInput`, that bundles the whole RTSP-to-raw-frames front end behind one interface.

The chapter deliberately stops at "pull the decoded frames." Feeding them into a `Model` is covered elsewhere (001 for a single model run, 008 for plugging a model into a pipeline, 014 for embedding a model inside a graph). By the end you will have connected to an RTSP URL and printed the tensor shape of each decoded frame — proof the stream is flowing.

This is a *consumer* only. To publish a stream, run a separate RTSP server (e.g. `mediamtx`) and point `--url` at it.

### Configure the RTSP client {#step-configure-rtsp}

`RtspDecodedInputOptions` configures the source and decoder. `url` selects the
`rtsp://...` source. `codec` selects the encoded format. H.264 is the default;
the tutorial also accepts `avc`, `h265`, and `hevc`, where AVC equals H.264 and
HEVC equals H.265.

Set `source_fps` when you already know the source cadence. If you omit it, this
tutorial opens the RTSP source with OpenCV, reads its reported FPS, and supplies
the detected value to `RtspDecodedInput`. The group itself does not probe the
URL. In Python, supplying a positive `--source-fps` skips the probe and avoids
importing OpenCV. To enable probing, install the module with
`pip install opencv-python`. The C++ tutorial links against OpenCV even when
you specify the frame rate. For H.265, Neat propagates this value into the parsed
stream caps and decoder configuration. It does not change the frame rate. The
H.265 stream must use HEVC Main profile, 8-bit, 4:2:0 input.

The optional FPS probe can fail before the graph is built if OpenCV cannot open
the stream or read a positive frame rate. Skipping the probe does not skip the
RTSP connection.

Setting `tcp = true` carries RTP over TCP. TCP preserves order and retransmits
lost segments, which can reduce visible loss compared with UDP but can increase
latency while recovering lost data.

### Compose the graph {#step-compose-graph}

Build a `Graph` with just two stages: the `RtspDecodedInput` fragment (the source) and a bare `Output` node (the pull endpoint). Adding the fragment is a single `add(...)` — it expands internally into the connect/depacketize/decode elements, so your composition stays at the level of intent. Because the input originates *inside* the pipeline, we call the `build(RunOptions{})` overload that takes no priming sample: there is no frame to hand `build()` up front, since the stream produces them.

An unreachable server can make `graph.build()` fail with
`io.rtsp_connection_failed`; an unavailable resource can report `io.open`.
In Python, a `NeatError` from `graph.build()` is uncaught and produces a
traceback. C++ prints `[FAIL]` with the error and exits with status 1. A source
failure can also surface on a pull after the graph starts.

### Pull decoded frames {#step-pull-frames}

After the graph starts, the tutorial requests a 5,000 ms timeout for each pull.
Only `PullStatus.Timeout` prints `frame=N rtsp_timeout` and breaks the loop.
For any other non-`Ok` status, Python exits with `error.message`; C++ prints
the message prefixed with `[FAIL]` and exits with status 1.

A successful pull yields a decoded frame. The default NV12 output is a logical
`[H, W]` tensor with Y and UV plane metadata.

**C++:** Call `run.pull(5000, sample, &error)`. On success, extract the tensors
with `tensors_from_sample(sample, true)` and print the first tensor's shape.
A sample without a tensor causes an extraction error, not a timeout.

**Python:** Call `run.pull_status(timeout_ms=5000)`. On success, read the first
entry of `frame_sample.tensors` and print its shape.

## Run

This chapter consumes a live RTSP stream, so you must supply a reachable
`--url`. If you do not have a camera, publish a compatible video through an RTSP
server and point `--url` at it. Run the **Python** and **C++ (prebuilt)** commands
from the **Neat install root** (the directory that contains `share/` and
`lib/`); run the **build from source** commands from the **repo root**.

The automated tutorial regression runs both codecs. It reads the first configured
URL from `SIMANEAT_TEST_RTSP_H264_URL` or `SIMANEAT_TEST_RTSP_H264_URLS`, and
from `SIMANEAT_TEST_RTSP_H265_URL` or `SIMANEAT_TEST_RTSP_H265_URLS`. The test
probes each source and supplies its detected FPS to the RTSP group.

**Python:**
```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --source-fps 30 --frames 5
```

For H.265:

```bash
python3 share/sima-neat/tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py \
  --url rtsp://host:port/stream --codec hevc --source-fps 30 --frames 5
```

**C++ (prebuilt):**
```bash
./lib/sima-neat/tutorials/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

**C++ (build from source):**
```bash
./build.sh --target tutorial_018_consume_rtsp_stream
./build/tutorials-standalone/tutorial_018_consume_rtsp_stream \
  --url rtsp://host:port/stream --codec h265 --source-fps 30 --frames 5
```

Expected output (shape depends on the stream's resolution and decoder format):

```text
frame=0 shape=[720, 1280]
frame=1 shape=[720, 1280]
frame=2 shape=[720, 1280]
frame=3 shape=[720, 1280]
frame=4 shape=[720, 1280]
```

If you see a probe, connection, or source error, check that the RTSP server is
running and verify the URL's host, port, and mount path. Do not expect a
`rtsp_timeout` line for these failures.

To integrate this chapter's C++ source into your own project with a custom `CMakeLists.txt` (no extras folder required), see [How to Run Tutorials](/tutorials#compile-a-copy-yourself) on the landing page.

## Source Files
- C++: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.cpp`
- Python: `tutorials/018_consume_rtsp_stream/consume_rtsp_stream.py`
- Python OpenCV FPS probe: `tutorials/018_consume_rtsp_stream/probe_rtsp_fps.py`
