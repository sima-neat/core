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
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `OutputOptions`, `Model::RouteOptions`, `SimaDecodeOptions` and `RtspDecodedInputOptions` gained fields, so `SimaDecode` is larger too. Rebuild C++ applications, plugins, and Python bindings with matching headers and runtime packages.
- `SimaDecode`, `H264Decode` and the decoded input groups now refuse these settings when the node is created, with a `NeatError` (`pyneat.NeatError` in Python) carrying `misconfig.option_out_of_range`; update `catch` and `except` clauses:
  - With `raw_output`, an `out_format` other than NV12, I420 or (JPEG/MJPEG only) NV16 on `SimaDecode`, or other than NV12 or I420 on `H264Decode`. Before, `SimaDecode` threw `std::invalid_argument` (`ValueError` in Python) when the graph was built, and `H264Decode` accepted it although the decoder output NV12. `H264Decode` takes NV12 and I420 in any letter case, with `YUV420` and `YUV420P` as names of I420, and now decodes to I420. `YUV420P` now names I420 in every `FormatSpec`; before, it meant no format, and `SimaDecode` decoded NV12. Without `raw_output`, `H264Decode` now spells the format as `FormatSpec` does, so a lower-case format works.
  - Positive decoder `num_buffers` and `input_buffers` outside 2 to 100; 0 or less keeps the decoder default. Before, the decoder ignored them.
- `SimaEncode` refuses frame sizes outside the hardware encoder's limits when the run starts: H.264 below 128x96, H.265 below 256x128, MJPEG below 32x32 or with a width that is not a multiple of 16, any size above 4096 (MJPEG height 8192), and odd H.264 or H.265 dimensions. Some of these sizes encoded before. See 'Hardware encoding' in the node documentation for the table.
- When the element after a decoder or encoder refuses its caps (not-negotiated), the run now fails with `misconfig.media_caps`.

### Output placement {#v070-output-placement}

- Set `OutputOptions::placement` to `OutputPlacement::DSP` to allocate a tensor output in DSP-accessible memory (CMA on Modalix). `Model::RouteOptions::output` also configures buffering, dropping, and clock sync.

### USB cameras {#v070-usb-cameras}

- `UsbCameraInput` captures uncompressed YUYV modes. Set `UsbCameraInputOptions::format` to `UsbCameraFormat::YUYV`; `usb_camera_info()` checks the exact mode and returns the camera's color matrix, range and colorimetry. Pass them to `PreprocOptions::input_color` to run a model on the frames, and to `ColorConvertOptions::input_colorimetry` to convert them to NV12 for H.264. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` refuses any CPU conversion in front of the encoder. MJPEG stays the default. See [Use a USB Camera](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv).

### Deprecations {#v070-deprecations}

- `RunAdvancedOptions::prepare_output_cpu_visible` is deprecated in C++ and PyNeat and will be removed in 1.0. Leave it unset. Core handles CPU visibility when mapping output tensors.
- `InputOptions::memory_policy` and `InputMemoryPolicy` are deprecated in C++ and PyNeat and will be removed in a future release. Leave input allocation to Core in new graphs. Existing overrides and saved graphs remain supported during migration.
- `decoder_tuning` and `memory_opt` (`decoder_memory_opt` on `RtspDecodedInputOptions`) are deprecated and have no effect, because the codec interface has no tuning setting. Each prints one warning per process when set. `decoder_tuning` is still validated. Remove them.

### Decoder {#v070-decoder}

- New `SimaDecodeOptions::dpb_mode` (`RtspDecodedInputOptions::decoder_dpb_mode`; `pyneat` has both) requests a decoder DPB mode, `normal` or `no-reordering`, and is sent to `neatdecoder` as `dpb-mode`. It is a request: `no-reordering` is honoured only when an H.264 stream declares no reordering; otherwise the decoder runs in normal mode with a warning. HEVC and other codecs are unchanged except for the warning. A `neatdecoder` without the `dpb-mode` property fails the pipeline parse, so use the option only with a scheduler that has it.

### Diagnostics {#v070-diagnostics}

- A WARNING from a Neat GStreamer element (`neat*`, `sima*`) is printed to stderr as `[WARN] <element>: <text>`, once per element and text, for the first 64 such pairs per pipeline, and kept in `GraphReport::bus`, which keeps every ERROR and the first 64 and last 192 other messages, with one `DROPPED` entry giving the number left out. An app reads this bus when a run fails, from `NeatError::report()` or `PullError::report`. Texts with a raw pointer, a source path or `gst_`, longer than 240 bytes or of more than one line are not printed; URL credentials are redacted.
- If a configuration error of such an element has no structured reason, or one that a similar filter refuses, the `Reason:` line of the `io.parse` diagnostic shows the element's message when the filter above allows it.
- An explicit decoder `num_buffers` below the decoder's recommended count for the stream, including one below its minimum, decodes with one warning and may stall with no error. Leave `num_buffers` unset (`-1`) or use at least the recommended count.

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
