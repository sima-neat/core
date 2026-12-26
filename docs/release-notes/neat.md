---
title: Neat Library Release Notes
sidebar_position: 3
---

# Neat Library Release Notes

Release notes for the SiMa.ai Neat Library.

## 0.7.0 {#v070}

### Breaking changes {#v070-breaking}

- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions` and `SimaEncodeOptions` gained fields, and `usb_camera_info()` returns the larger `UsbCameraInfo` by value, so C++ applications that only use MJPEG cameras are affected too. Rebuild C++ applications, plugins and Python bindings with matching headers and runtime packages; source code needs no changes. Do not reuse ABI 7 binaries (0.6.2) or add compatibility symlinks.
- `SimaBEVPool` always publishes a dense NHWC `[1,nX,nY,nZ*C]` tensor, which a BEV model takes as its input. `SimaBEVPoolOptions::output_storage` and `pyneat.SimaBEVPoolOptions.output_storage` are removed, with the NCHW output they selected; transpose the bev yourself if you need NCHW. Reduce the bev's channels over axis 3, for example with `SimaArgMaxOptions::axis = 3`. `SimaBEVPoolOptions` changes layout under ABI 8 (`libsima_neat.so.8`): rebuild C++ applications, plugins and Python bindings against matching headers.
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `OutputOptions`, `Model::RouteOptions` and `Result` gained fields. Rebuild C++ applications, plugins, and Python bindings with matching headers and runtime packages.

### Graph output names {#v070-graph-outputs}

- Pull from every name in `Run::output_names()` to keep fan-out branches draining. Connecting an unnamed output before its input can now make `output` refer to a different branch. Use a distinct `Output("name")` on each branch for stable routing. Duplicate explicit names now fail at build even when a branch was connected downstream first.
- Saving a connected graph records generated output names as explicit names. After loading, `Graph::outputs()` lists these names in node order. Choose unique names before saving fragments that you plan to combine.
- `Graph::connect(a, b)` joins every endpoint name that the two fragments share. It used to fail when they shared more than one, so you needed one fragment per name. Graphs that connected before are composed as before. See [Build using `connect()`](/develop-apps/development-workflow/graph#build-using-connect).
- `Graph::load` of a graph with a model gives a graph that builds and runs, with the same results as the graph that you saved, on both backends. `Graph::build` used to refuse it. The file also keeps every option of the model, of its route and of the graph. Files saved by earlier versions load too. See [Save and reload graph definitions](/develop-apps/development-workflow/graph#save-and-reload-graph-definitions).

### Match by capture time {#v070-match-by-capture-time}

- An `Output` can match its branches by capture time. Set `OutputOptions::match_within` (Python: `match_within_ms`), connect two to eight branches, and read each result by branch name: `result["cloud"]`. A branch is an input you push to, a camera's frames, or the results of a model behind a camera or behind an input. `OutputOptions::reuse_last` names branches whose last item is used again, such as a position. Matching runs on the Dataflow backend; `Graph::build` refuses it on the GStreamer backend. See [Match Branches by Capture Time](/develop-apps/development-workflow/match-by-capture-time).
- A model of several inputs can match them the same way. Set `Model::RouteOptions::match_within` (Python: `match_within_ms`), connect an `Input` to each input of `Model::graph(route)`, and each run of the model reads one item of each. `reuse_last` names inputs whose last item is used again. An image input also takes a camera's frames, or images that you push, and the model prepares them. Two cameras can feed the two image inputs of one model; see [use two cameras with one model](/develop-apps/development-workflow/match-by-capture-time#two-cameras). See [match the inputs of a model](/develop-apps/development-workflow/match-by-capture-time#model-inputs).
- The matches of an `Output` with `match_within` can go on into one line of processing nodes and models, such as `SimaPillarScatter` with a detector behind it, in the same graph. See [send the matches into a node](/develop-apps/development-workflow/match-by-capture-time#into-nodes).

### Output placement {#v070-output-placement}

- Set `OutputOptions::placement` to `OutputPlacement::DSP` to allocate a tensor output in DSP-accessible memory (CMA on Modalix). `Model::RouteOptions::output` also configures buffering, dropping, and clock sync. The Dataflow backend, the default, allocates the results of a processing Node of the Graph there. It refuses this placement behind a Model or a camera, and clock sync, at `Graph::build`; use the GStreamer backend for them.

### USB cameras {#v070-usb-cameras}

- `UsbCameraInput` captures uncompressed YUYV modes. Set `UsbCameraInputOptions::format` to `UsbCameraFormat::YUYV`; `usb_camera_info()` checks the exact mode and returns the camera's color matrix, range and colorimetry. Pass them to `PreprocOptions::input_color` to run a model on the frames, and to `ColorConvertOptions::input_colorimetry` to convert them to NV12 for H.264. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` refuses any CPU conversion in front of the encoder. MJPEG stays the default. See [Use a USB Camera](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv).

### Combine on the Dataflow backend {#v070-dataflow-combine}

- `CombinePolicy::ByFrame` and `CombinePolicy::ByPts` run on the Dataflow backend for inputs that you push to, for the results of the models behind them, and for a camera's frames with the results of its model; `Graph::build` used to refuse them there. With several inputs, up to 4096 frames and 1 GiB wait for their partners. A push beyond that fails and names the missing input, and a push without the frame number or timestamp fails by itself while the run goes on. See [Frames that wait for a partner](/develop-apps/development-workflow/graph#combine-waiting).
- What a `Combine` of inputs that you push to gives can go on into a processing node that reads several tensors, on the Dataflow backend as on the GStreamer backend. See [a processing node behind a `Combine`](/develop-apps/development-workflow/graph#combine-into-node).
- A model can stand in that line of nodes, or begin it.
- Several such lines and `Output`s can stand beside each other behind one `Combine`.
- A branch of such a `Combine` can be the one tensor that a node or a model behind an input gives.
- The inputs of a model of several inputs can come from an `Input` each, matched by `frame_id`, without `match_within`. See [match the inputs of a model](/develop-apps/development-workflow/match-by-capture-time#model-inputs).
- A model whose package packs its inputs into one buffer runs on the Dataflow backend.

### Pushed frame attributes on the Dataflow backend {#v070-dataflow-attributes}

- `Sample::attributes` of a frame that you push come out with that frame on the Dataflow backend, as on the GStreamer backend. They used to be dropped without an error. See [Attributes of a frame you push](/develop-apps/advanced-concepts/frame_attributes#pushed-frames).
- A `Sample` that you pull on the Dataflow backend has `duration_ns`, `dts_ns`, `caps_string` and `output_index`, as on the GStreamer backend. They used to be unset.

### Your own processing nodes on the Dataflow backend {#v070-dataflow-nodes}

- A processing node that you place in a `Graph` yourself runs on the Dataflow backend: your own `Preproc` and `SimaBoxDecode` around `Model::inference()`, or a node between an `Input` and an `Output`, such as `Dequant`, `Cast`, `SimaVoxelize`, `SimaPillarScatter`, `SimaBEVPool`, `SimaCenterHeadDecode`, `ResizeArgMax` or `TrackKLT`. A node may read and publish several tensors. These graphs used to be refused at `Graph::build`. A node without a model takes the tensor's shape and data type from the build: call `Graph::build(inputs)`, or declare `InputOptions::shape` and `dtype`; in a graph with a named `Input`, the first item you push can give them too. Two nodes in a row where the second reads more than the one whole tensor of the first, and a node that the backend has no kernel for, are refused at `Graph::build` with an error that says which.
- `Resize`, `ColorConvert` and `Normalization` that you place in a `Graph` run on the Dataflow backend: behind an `Input` or a camera, one behind the other, and in front of a model. They used to be refused at `Graph::build`. See [Resize, color conversion, and normalization](/develop-apps/advanced-concepts/image-transforms#dataflow-backend).
- A `Queue` between the nodes of a `Graph` runs on the Dataflow backend. It holds `QueueOptions::max_buffers` items or, unset, up to 10 MB and at most 200 items. A branch of a Combine that has no name gets its node's name, as on the GStreamer backend.
- `GraphLinkPolicy::RealtimeLatestByStream` works on links between an `Input` or a node and several outputs on the Dataflow backend; `Graph::build` used to refuse it there. See [Connect live fragments](/develop-apps/development-workflow/graph#connect-live-fragments).
- A model takes `I420` and `GRAY8` images that you push on the Dataflow backend, and `RGB`, `BGR` and `GRAY8` images with padded rows, as on the GStreamer backend. Set `preprocess.color_convert.input_format`; for `GRAY8` also set `output_format`. `Graph::build` used to refuse them.
- A `Graph` with several `Input`s without a name builds on the Dataflow backend, as on the GStreamer backend. The first one is `input`; a `push` without a name is refused and lists the names. Give each `Input` a name to reach all of them.
- `stages::Preproc`, `Infer`, `MLA`, `BoxDecode` and `Postprocess` run on the Dataflow backend, also with heads that your program made. Tensors that you push into a box decode without an image stage in front are decoded in the image geometry that each frame states (`Semantic::preprocess`), and the geometry may change from frame to frame; a frame that does not state what the decode needs is refused at the push. Keep as many results of these calls as you like. `stages::Preproc` also takes a list of regions of interest: see [Preproc ROI Lists](/reference/preproc_roi).
- `groups::mla(model)` directly behind an `Input` takes the MLA's input buffer as a byte stream (`ByteFormat::Raw`) on the Dataflow backend too. A tensor of another size is refused at `Graph::build` with the number of bytes that the model needs.

### Cameras on the Dataflow backend {#v070-dataflow-cameras}

- `CameraInput` opens MIPI and USB (UVC) cameras on the Dataflow backend. Set `CameraInputOptions::transport` to `CameraTransport::USB` and `camera_name` to one of `usb_camera_ids()` for a USB camera; `camera_info()` checks its mode before the build. A MIPI camera gives `NV12` frames; a USB camera gives its JPEGs decoded to `NV12` or `NV16`, the JPEGs themselves (`MJPEG`), or uncompressed `YUYV` frames. On the GStreamer backend, keep using `UsbCameraInput` for USB cameras. See [What each backend carries](/reference/nodes/camera-input#backends).
- One graph pulls a USB `MJPEG` camera's JPEGs and their decoded frames: connect an `Output` beside the `SimaDecode`. It keeps the newest pictures without slowing the decoder, and a picture carries the same frame number and capture time as the frame decoded from it. See [What each backend carries](/reference/nodes/camera-input#backends).
- On the Dataflow backend, cameras of different sizes, formats and buses (IP, MIPI and USB) feed one model or one `Output` with no option: each result is in its own camera's pixels, and each pulled frame is described by its own camera. Up to 16 different frame layouts and 64 cameras feed one model. A model whose input format is `NV12` also takes `NV16` and `YUYV` cameras. See [Several cameras into one model](/develop-apps/development-workflow/graph#several-cameras-into-one-model-on-the-dataflow-backend).
- On the Dataflow backend a model behind a camera takes the camera's own format when `preprocess.color_convert.input_format` is not set. The build used to refuse it. See [What each backend carries](/reference/nodes/camera-input#backends).
- Every camera frame and every model output computed from it carries its capture time on the board's monotonic clock. `Tensor::metadata()` adds `media.instant` (which instant `stamp.source_time` marks), `media.exposure_ns` and `media.wall_ns`, to fuse cameras with other sensors. See [Frame time and sensor fusion](/reference/nodes/camera-input#frame-time).
- A camera that is absent, in use, short of USB bandwidth, or asked for a mode it lacks fails `Graph::build` with `io.camera_not_found`, `io.open` or `misconfig.media_caps`. A camera unplugged while the graph runs closes its output with `io.camera_not_found`. See [Failure modes](/reference/nodes/camera-input#failures).
- A `VideoSender` sends a camera's frames as H.264 over RTP/UDP on the Dataflow backend. Make it with `VideoSenderOptions::FromRaw` and connect the camera to it, with or without an `Output` or a model beside it. `Graph::build` used to refuse every `VideoSender` there. A sender that falls behind drops its own oldest frames, counts them in `outputs_dropped`, and never slows the model. Encoding H.265 or MJPEG still needs the GStreamer backend. See [Send a camera's video](/develop-apps/advanced-concepts/video_sender#dataflow-camera).
- A `VideoSender` made with `VideoSenderOptions::Passthrough` sends an IP camera's own H.264 or H.265 stream as it is on the Dataflow backend, with no decoder and no encoder. Connect the camera's `RtspEncodedInput` to it, with or without a decoder and a model beside it. `Graph::build` used to refuse it. MJPEG streams still need the GStreamer backend. See [Send a camera's stream as it is](/develop-apps/advanced-concepts/video_sender#dataflow-camera-stream).
- A `VideoSender` also sends the frames that your program pushes on the Dataflow backend. Connect an `Input` of `NV12`, `RGB` or `BGR` frames to it, with your own `Resize` and `ColorConvert` between them if you need them. The EV74 converts `RGB` and `BGR`, and the stream states their color. `close_input()` and then `stop()` send the frames that still wait. `Graph::build` used to refuse such an `Input`. See [Send frames that your program pushes](/develop-apps/advanced-concepts/video_sender#dataflow-pushed-frames).
- `use_videorate` with `video_rate_fps`, and `nodes::VideoRate()` with a `CapsRaw` behind it, limit the frame rate of a camera or a video file on the Dataflow backend. Everything behind the limit gets the same frames. `Graph::build` used to refuse them. See [Limit a camera's frame rate](/develop-apps/development-workflow/pipeline#limit-camera-frame-rate).

### Video files on the Dataflow backend {#v070-dataflow-video-files}

- `VideoInputGroup` reads the H.264 video of an MP4 or MOV file on the Dataflow backend. Every picture reaches your `Output` or model once, in display order, however slowly you pull, unless you ask for the newest one with `OutputOptions::Latest()` or a `KeepLatest` queue; then the pull ends with `Closed` and `io.source_ended`. `Graph::build` used to refuse it. A file that the decoder cannot take (another codec, 10-bit video) is refused at `Graph::build` with the `ffmpeg` command that makes one it can. To read another container, copy its video into an MP4 file: `ffmpeg -i input -c copy output.mp4`.

### HTTP cameras on the Dataflow backend {#v070-dataflow-http-cameras}

- `HttpMjpegDecodedInput` reads an HTTP or HTTPS Motion JPEG camera on the Dataflow backend. The newest picture goes on, so a slow model never holds the camera back. `Graph::build` used to refuse it. A camera that does not answer, a login that is rejected, or an address that is no multipart stream fails `Graph::build` with what to check. `header_capture` and the options that add a GStreamer converter still need the GStreamer backend. See [Nodes and node groups](/develop-apps/development-workflow/node).

### Time per node on the Dataflow backend {#v070-dataflow-node-times}

- `MeasureReport::node_metrics`, `run.node_metrics` of a saved run and `build_graph_metrics_report_run_lifetime` have the time of each node on the Dataflow backend, with the same rows as on the GStreamer backend. They used to be empty. See [Time per node](/reference/diagnostics#time-per-node).

### GenAI in a Graph {#v070-genai-graph}

- `genai::graphs::VisionLanguage` and `genai::graphs::SpeechTranscriber` run on the Dataflow backend, each in a Graph of its own. `Graph::build` used to refuse them. To ask about the images of a camera, use a second Graph: see [Images from a camera or another graph](/develop-apps/development-workflow/genai-model/direct-api#images-from-another-graph).
- A prompt is answered about the image pushed before it. It could be answered about an older image when both were pushed quickly, one after the other.
- `Run::stop()` ends the answer that a GenAI fragment is generating, also with `streaming = false`. It used to wait for the whole answer when `streaming` was `false`, or when the answer was just starting.
- The outputs `encoded` and `error` of a GenAI fragment keep their newest 64 items. Leaving them unread used to stop the answers after a few images or errors.

### Deprecations {#v070-deprecations}

- `RunAdvancedOptions::prepare_output_cpu_visible` is deprecated in C++ and PyNeat and will be removed in 1.0. Leave it unset. Core handles CPU visibility when mapping output tensors.
- `InputOptions::memory_policy` and `InputMemoryPolicy` are deprecated in C++ and PyNeat and will be removed in a future release. Leave input allocation to Core in new graphs. Existing overrides and saved graphs remain supported during migration.

## 0.6.2 {#v062}

### Breaking changes {#v062-breaking}

- The Neat Library C++ ABI is now 7 (`libsima_neat.so.7`). `ResizeOptions`, `ResizeSpec`, `PreprocessOptions`, `PreprocOptions`, `NormalizationOptions` and `Model::Options` gained fields. Rebuild C++ applications, plugins and Python bindings with matching headers and runtime packages; do not reuse ABI 6 binaries (0.6.0 and 0.6.1) or add compatibility symlinks.

### Semantic segmentation {#v062-segmentation}

- New `ResizeArgMax` node and `Model::Options::semantic_segmentation` option decode segmentation scores on the EV74. The decode bilinearly resizes per-class scores to the chosen size and returns the first class with the largest score, matching SegFormer's `interpolate` and `argmax` postprocessing. It reads padded MLA outputs in place and compares INT8 scores without dequantization. The model then returns the class map instead of the scores. Requires EV74 firmware that includes the operation. See [Semantic segmentation decode](/reference/semantic_segmentation_decode).

### Segment Anything masks {#v062-segment-anything}

- New `BoxDecodeType` values decode MobileSAM, EdgeTAM, EfficientSAM and EfficientSAM3 into masks at the original image size. `EdgeTamSeg` returns the mask, and `EdgeTamTrack` also returns the decoder's raw outputs for tracking. See [Segment Anything masks](/reference/boxdecode_decode_types#segment-anything-masks).

### Preprocessing {#v062-preproc}

- Center crop now accepts an optional `preprocess.resize.shorter_side` before the final MPK-sized crop. Cropping retains full-resize sampling support and publishes its inverse transform. Rebuild against ABI 7 and the matching kernel firmware; do not mix earlier binaries.

- `preprocess.resize.placement = LetterboxPlacement.TopLeft` places a letterboxed image at the canvas origin with all padding on the right and bottom, as MobileSAM expects. Detection BoxDecode profiles map boxes through the published affine; pose, segmentation and proposal profiles reject a non-centered letterbox. See [Preproc](/reference/nodes/preproc).

- Model preprocessing and standalone Resize share `ResizeInterpolation`. Use `preprocess.resize.interpolation = ResizeInterpolation.BilinearAntialiased` instead of a sampler string in new code. Existing `scaling_type` strings remain compatible; conflicting nondefault strings are rejected.

- Existing preprocessing options now accept antialiased bilinear resize, an explicit source rescale factor, color-conversion placement and floating-conversion policy. On the fixed source-arithmetic path, mean and standard-deviation fields retain the original mean and divisor rather than a folded affine transform. BF16 defaults to legacy truncation; nearest-even is opt-in. FP16 uses nearest-even. Precise INT8 quantization requires the original source step consistent with the model's multiplier; the multiplier cannot reconstruct that step. Absent new options preserve the existing path. See [Preproc](/reference/nodes/preproc).

## 0.6.1 {#v061}

0.6.1 fixes 0.6.0 and keeps ABI 6 (`libsima_neat.so.6`): applications built for 0.6.0 run without a rebuild.

### Fixes {#v061-fixes}

- Host-to-device transfers reuse pooled DMA buffers again without blocking live inputs, and the process-wide DMA transfer cache is bounded. Eviction never frees a tensor that is still in use.
- An asynchronous run with no work outstanding no longer times out, and it resumes when input arrives. `Run::run()` and `Model::run()` wait for output according to their per-call `timeout_ms`; `-1` waits without limit, as `Run::pull(-1)` does. `RunOptions::input_timeout_ms` applies to input-mode `Graph::run()` and seeded build preflight.
- `Model` validates the complete native MLA input batch.
- MLA-only models with packed outputs keep their typed output views.
- Model-managed routes accept YOLO heads decoded in the graph, such as legacy YOLOv6 packs: use `BoxDecodeType::Yolo` for them.
- Execution reports keep the native BoxDecode settings.
- The H.265 encoder rejects level 4.2, which it does not support.
- The video sender no longer limits input to 3840×2160; dimensions must still be positive and even.
- Offline PCIe host bundles are rebuilt when their dependency inputs change, and their archive names carry a checksum suffix.

### Documentation {#v061-docs}

- H.264 decode input must be 8-bit, 4:2:0 and progressive; High 10, High 4:2:2 and interlaced bitstreams are not supported.
- The SDK host needs Docker Engine 20.10.10 or later.
- The Model guide states what `preprocess.enable = Off` disables and which MPK adapters remain.

## 0.6.0

### Breaking changes

- Tensor-mode `Model::input_specs()` now preserves the MPK-authored rank, including a singleton batch axis (`[1,H,W,C]`). Batch-one HWC inputs remain accepted, including after unseeded `build()`. `compiled_batch_size()` reads the MLA’s declared batch size rather than inferring it from tensor dimensions.

- Model outputs now expose the terminal logical shape and layout authored in the
  MPK, rather than an intermediate device shape. For example, the ResNet-50
  batch-flatten output has shape `[1, 1000]` and unknown logical layout, not a
  four-dimensional HWC shape. Its Float32 tensor format may be `EVXX_FLOAT32`
  instead of `FP32`. Use the tensor's dtype and shape to interpret values; do not
  infer logical axes from a backend format tag.
- The Neat Library C++ ABI is now 6 and the shared-library SONAME is `libsima_neat.so.6`. Tensors now carry feature-extractor semantic metadata, public GenAI request/result types carry ASR task, language, and probe metadata, `GraphLinkOptions` contains realtime admission limits, and `BenchmarkOptions` and `BenchmarkReport` gained fields. Rebuild C++ applications and plugins and install matching Core runtime and development packages. `SimaArgMaxOptions` gained `axis` and `keepdims`, and the `SimaArgMax` class layout also changed.
- Realtime graph composition now uses `GraphLinkOptions`, `Graph::connect()`, and `Graph::build()`. The preview `RealtimeGraphLinkOptions`, `connect_realtime()`, `build_fused_realtime_sources()` / `build_fused_realtime_source()`, and `RealtimeEveryFrameByStream` APIs were removed. Saved graphs containing `realtime_every_frame_by_stream` must be recreated with a supported policy; see [Connect live fragments](/develop-apps/development-workflow/graph/#connect-live-fragments).

- The package version is **0.6.0**. `Model::Options` and
  `BoxDecodeOptions` now carry `yolox_seg_pose.pose_classes`; these public layout
  additions require ABI 6 consumers. Do not use ABI compatibility symlinks.
  `GraphOptions` now includes `kernel_runner_a65_workers`. Rebuild applications,
  plugins and Python extensions against the matching runtime and development
  packages when updating to 0.6.0. Do not mix preview binaries with release
  packages merely because both use ABI 6.

### Runtime changes

- `Model::benchmark()` reads board telemetry from [Sentinel](/tools/sentinel/)
  instead of sampling power rails itself. The latency and throughput passes now
  each run until they have measured `num_samples` inputs and at least
  `BenchmarkOptions::min_duration_ms` has elapsed, 10 s by default, so power and
  temperature readings span several Sentinel samples. Set `min_duration_ms` to 0
  for the previous count-based timing. `BenchmarkReport` adds `latency_p50_ms`, `latency_p95_ms`,
  `latency_p99_ms`, `peak_power_watts`, `throughput_samples`,
  `throughput_duration_ms`, and `telemetry` with rail power, die and board
  temperatures, CPU utilization overall and per core, and MLA, EV74, and
  board-wide Linux memory.
  `avg_power_watts` and `energy_joules` keep their meaning; `energy_joules` is
  the energy for `num_samples` inputs. When Sentinel is unavailable, latency and
  FPS are still reported and `telemetry.status` names the reason. The DevKit
  installer installs Sentinel with `sima-cli neat install sentinel`, or upgrades
  it when the running version is not the latest production build. See
  [Measure model execution](/develop-apps/development-workflow/model#power-and-board-telemetry).
- Run power telemetry, enabled with `enable_board_power()`, also reads from
  Sentinel. Core no longer opens the I2C power monitors, so its readings no
  longer interfere with Sentinel's reads of the same rails, and the installer no
  longer adds `sima` to the `i2c` group. Sentinel samples every 2 s, so a
  measurement window shorter than about 2 s can have no power samples. Rails are
  named after Sentinel's metrics, such as `mla`, and report power only.
  `sample_interval_ms`, `PowerMonitorProfile`, the built-in rail tables, the
  `PowerRailConfig` I2C fields, `enable_modalix_som_power()`,
  `enable_modalix_dvt_power()`, and `modalix_som_power_monitor_options()` /
  `modalix_dvt_power_monitor_options()` are deprecated and ignored.
- `TelemetryMonitor` records board power, temperatures, CPU usage, and memory
  from Sentinel between `start()` and `stop()`, in C++ and Python. `read()`
  returns the summary so far, and a `Telemetry` prints as YAML and saves as
  YAML or JSON. `Model::benchmark()` uses it for `BenchmarkReport::telemetry`.
  `PowerMonitor`, `read_power_snapshot()`, `RunOptions::enable_board_power()`,
  `RunOptions::power_monitor`, and `MeasureOptions::include_power` are
  deprecated in favor of `TelemetryMonitor` and keep working. See
  [Record board telemetry](/develop-apps/development-workflow/model#record-board-telemetry).
- `BenchmarkOptions::inputs` runs `Model::benchmark()` on your own tensors
  instead of synthetic ones, and `BenchmarkReport::input` records which were
  used. See
  [Measure with your own inputs](/develop-apps/development-workflow/model#measure-with-your-own-inputs).
- Plugin latency is deprecated and will be removed. This covers
  `MeasureOptions::include_plugin_latency` and `plugin_latency_source`,
  `BenchmarkOptions::include_plugin_latency`, `start_measurement(bool)`, and
  `Model::benchmark(int, bool)` / `Model::benchmark(bool)`. Use
  `start_measurement()` and `benchmark(num_samples)` instead.
- Hardware decode uses direct codec sessions and DMA-BUF output. Core no longer
  uses decoder-daemon admission leases or `SIMA_DECODER_ADMISSION_REQUIRE`.
  Decoder pool and tuning options remain available.
- Native H.265/HEVC decode is available through `SimaDecode` and
  `RtspDecodedInput` in C++ and Python. `RtspEncodedInput` provides parsed H.265
  access units without decoding them. H.265 inputs must use HEVC Main profile,
  8-bit, 4:2:0. The codec selectors accept both `H265` and `HEVC`; H.264
  selectors also accept `AVC`. `FormatTag` / `pyneat.Format` accept the same
  aliases at encoded graph boundaries, and still serialize as `H264` and `H265`.
- `VideoSender` forwards encoded H.264 or H.265 as RTP over UDP without
  re-encoding through `VideoSenderOptions::Passthrough(codec)` /
  `pyneat.VideoSenderOptions.passthrough(codec)`. H.265 uses RTP payload type 98
  by default; H.264 keeps 96. `H264RtpUdpFromEncoded()` is deprecated in favor
  of `Passthrough(RtspCodec::H264)`.
- Raw `VideoSender` input now omits its format conversion automatically for
  compatible DMA-backed NV12 when the installed encoder advertises
  `input-layout-aware=true`. The existing encoder-input boundary prepares other
  raw inputs in final encoder storage. The `H264RtpUdpFromRaw(...)` C++ and Python
  APIs are unchanged.
- `InputMemoryPolicy::Auto` distinguishes preferred allocation from required
  input storage. Device-preferred routes retain caller-owned `Tensor` and
  `Sample` storage instead of converting it through a CPU image. Compatible
  DMA-BUF inputs stay zero-copy; existing CPU inputs can still require
  device-ingress materialization. Explicit EV74/DMS0 input requirements remain
  enforced.
- RTSP inputs select the RTP payload type with a single codec-neutral
  `payload_type` field on `RtspEncodedInputOptions` and
  `RtspDecodedInputOptions`: `-1` selects the codec default (96 for H.264/H.265,
  26 for MJPEG), `0` disables payload filtering, and a positive value selects an
  exact payload. `RtspEncodedInputOptions::h264_payload_type` and
  `mjpeg_payload_type` are deprecated and warn once at runtime when they change
  the resolved payload.
- Ordinary `build()` now selects fused lowering automatically for eligible live fan-in. A direct encoded H.264 or H.265 `VideoSender` branch is fused before decode without a decoded-frame CPU copy. The source, decoder, and sender must agree on codec; a mismatched pair stays in separate pipeline segments. Set that edge to `RealtimeLatestByStream` for live preview so a slow video receiver replaces stale access units instead of backpressuring the decoder branch.

- Added C++ and Python `CameraInput` documentation and tutorial coverage for MIPI/libcamera source-owned graphs, including adaptive SiMaAI memory handoff before CVU/MLA model routes.
- `MetadataSender` now keeps UDP payloads within 1200 bytes by chunking larger
  JSON messages. Update Insight to a version with metadata chunk reassembly
  before or together with this Neat Library version; older Insight versions
  continue to support unchanged JSON payloads up to 1200 bytes.

### Graph construction and validation

- New `SimaVoxelize`, `SimaPillarScatter`, `SimaBEVPoolPlan`, and `SimaBEVPool` nodes run the
  kernels-library LiDAR and camera-to-BEV operations of PointPillars and BEVFusion
  on A65 or EV74, with INT8 or BF16 tensors. Each runs on the target you select,
  with no fallback. See
  [LiDAR and BEV kernel nodes](/reference/lidar_bev_kernel_nodes).
- A default public `Input` directly connected to one model image ingress now
  inherits its declared image format. Explicit input options remain authoritative;
  ambiguous connections require explicit options. This changes sample
  interpretation without adding a payload copy.
- Graph composition now treats one Node object as one logical vertex. Duplicate insertion and
  overlapping fragment imports fail atomically, while repeated `connect()` calls reuse an existing
  Node for fan-out.
- Every materialized pipeline segment now validates final GStreamer names during `build()`; an
  explicit `validate()` call is not required. Duplicate or dropped names fail with
  `misconfig.pipeline_shape` instead of producing a truncated pipeline.
- Custom fragments now report all explicit names and transform named-pad references together with
  declarations. Name collisions are rejected rather than auto-renamed.

| Release | C++ ABI | Compatible Palette SDK | Notes |
| --- | --- | --- | --- |
| 0.7.0 | 8 | — | In development. |
| 0.6.2 | 7 | 3.0.0.2 | [Neat Library 0.6.2](https://github.com/sima-neat/core/releases/tag/v0.6.2) |
| 0.6.1 | 6 | 3.0.0.1 | [Neat Library 0.6.1](https://github.com/sima-neat/core/releases/tag/v0.6.1) |
| 0.6.0 | 6 | 3.0.0.0 | [Neat Library 0.6.0](https://github.com/sima-neat/core/releases/tag/v0.6.0) |
| 0.5.0 | 5 | 2.1.3.1 | [Neat Library 0.5.0](https://github.com/sima-neat/core/releases/tag/v0.5.0) |
| 0.4.0 | 4 | 2.1.3.0 | [Neat Library 0.4.0](https://github.com/sima-neat/core/releases/tag/v0.4.0) |
| 0.3.0 | 3 | 2.1.2.3 | [Neat Library 0.3.0](https://github.com/sima-neat/core/releases/tag/v0.3.0) |
| 0.2.2 | 2 | 2.1.2.2 | [Neat Library 0.2.2](https://github.com/sima-neat/core/releases/tag/v0.2.2) |
| 0.2.1 | 2 | 2.1.2.1 | [Neat Library 0.2.1](https://github.com/sima-neat/core/releases/tag/v0.2.1) |
| 0.2.0 | 2 | 2.1.2 | [Neat Library 0.2.0](https://github.com/sima-neat/core/releases/tag/v0.2.0) |
| 0.1.0 | 2 | 2.0.0 | [Neat Library 0.1.0](https://github.com/sima-neat/core/releases/tag/v0.1.0) |
