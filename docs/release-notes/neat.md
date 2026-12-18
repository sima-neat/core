---
title: Neat Library Release Notes
sidebar_position: 3
---

# Neat Library Release Notes

Release notes for the SiMa.ai Neat Library.

## 0.7.0 {#v070}

### Breaking changes {#v070-breaking}

- Frame-sized `semantic_segmentation` maps now exclude `Letterbox` padding. Use a fixed frame size, respect tensor strides and pull through `Output` before further processing. When the map needs a window, which a padded `Letterbox` normally does, a frame whose preprocessing metadata shows another size, placement or a region other than the whole frame now fails with `misconfig.input_shape` instead of returning a misaligned map. For such frames, request the canvas with both dimensions at 0 or enable `Stretch`. The private layout of `ResizeArgMax` changes under ABI 8; rebuild with matching headers.
- Unknown ProcessCVU targets in model or graph options or `SIMA_PROCESSCVU_RUN_TARGET` now raise `misconfig.option_out_of_range`. Replace invalid values with `AUTO`, `CPU`, or `DSP`.
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions` and `SimaEncodeOptions` gained fields, and `usb_camera_info()` returns the larger `UsbCameraInfo` by value, so C++ applications that only use MJPEG cameras are affected too. Rebuild C++ applications, plugins and Python bindings with matching headers and runtime packages; source code needs no changes. Do not reuse ABI 7 binaries (0.6.2) or add compatibility symlinks.
- `SimaBEVPool` always publishes a dense NHWC `[1,nX,nY,nZ*C]` tensor, which a BEV model takes as its input. `SimaBEVPoolOptions::output_storage` and `pyneat.SimaBEVPoolOptions.output_storage` are removed, with the NCHW output they selected; transpose the bev yourself if you need NCHW. Reduce the bev's channels over axis 3, for example with `SimaArgMaxOptions::axis = 3`. `SimaBEVPoolOptions` changes layout under ABI 8 (`libsima_neat.so.8`): rebuild C++ applications, plugins and Python bindings against matching headers.
- Without an explicit `dtype`, `Tensor.from_list` now raises `ValueError` when an integer would overflow `Int32` during conversion. Check the reported index and correct the value or choose a supported data type that preserves it.
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `OutputOptions` and `Model::RouteOptions` gained fields. Rebuild C++ applications, plugins, and Python bindings with matching headers and runtime packages.
- `Run::push` and `Run::try_push` now raise `NeatError` for explicit input, ingress, and lifecycle errors. Use `misconfig.input_shape`, `misconfig.pipeline_shape`, or the new `runtime.push` instead of matching the old `[runtime.pull]` prefix. Backpressure, input-side closure returning false, and pull behavior are unchanged.
- `Run::run` and `Model::Runner::run` now use the same `NeatError` codes for input validation and submission, including `runtime.push` when submission is refused after `close_input()` and there is no more specific cause. In Python, catch `pyneat.NeatError` instead of only `RuntimeError` for these failures and branch on `error_code`. Output waits and timeouts are unchanged.
- Invalid inference terminal selectors, preprocessing settings (including model-managed `Preproc` output dtype), and options of the video groups `RtspEncodedInput`, `RtspDecodedInput`, `HttpMjpegDecodedInput` and `VideoSender` and of the factories `SimaEncode`, `RTSPInput`, `HttpSource` and `MultipartJpegDemux` now raise `NeatError` at the original validation points. `normalize_multipart_header_capture()` still throws `std::invalid_argument`. `Graph::load` refuses a saved `VideoSender` with odd dimensions with `io.parse`. Replace Python `RuntimeError`-only and `ValueError`-only catches with `pyneat.NeatError` and branch on `error_code`. In C++, catch `NeatError` rather than `std::invalid_argument` for these failures and read `report().error_code`. See the [Error code catalog](/reference/error-codes).
- `ImageInputGroup` keeps a still image on the chroma grid of its output format: NV12 and I420 need an even width and height, NV16 and YUYV an even width. When a needed dimension is not set, `output_caps.format` is `Auto`, or the output caps are off, the group resizes the decoded image once, before repeating it, so a 640x427 photo can arrive as 640x426; use the delivered size for coordinates and saved frames. RGB, BGR and GRAY8 keep any size. A positive odd `output_caps.width` or `output_caps.height` that the format does not allow, including the NV12 the SiMa decoder path needs, now raises `misconfig.caps` when the group is built. The two SiMa decoder errors for a missing output size or frame rate now also raise `misconfig.caps`; in Python they are now `pyneat.NeatError` instead of `RuntimeError`, so `except RuntimeError` no longer catches them. `ImageInputGroupOutputSpec` (`pyneat.groups.image_input_output_spec`) reports no format when nothing fixes it. With `use_videoconvert` on and no fixed format, the group now delivers only NV12, I420, NV16, YUYV, RGB, BGR or GRAY8; for another format, such as RGBA from a PNG, set `use_videoconvert` to `false` and convert after the group.
- Raw `NV12`, `NV16` and `I420` frames now describe every chroma row and column in the buffer: an odd length on a subsampled axis rounds up, for example a `[214, 640]` UV plane for 640x427 `NV12`. `Tensor::validate()` reports a frame whose size is off the format's grid as invalid: an odd width, or an odd height for `NV12` and `I420`. Wrapping an odd-sized frame whose buffer is too small for these planes raises `misconfig.input_shape`.
- An application-fed `Input` now preserves a supplied `pts_ns` or `dts_ns`, including zero, and no longer adds the pipeline's running time as the other timestamp. This applies to raw frames as well as encoded data. When `InputOptions::do_timestamp` is enabled, the input sets both timestamps only for a frame that has neither: to the pipeline's running time when the input hands the frame to `appsrc` if it is available then, otherwise, on a non-live input (`InputOptions::is_live` false), when the frame leaves the input queue if it is available by then. The very first frame can leave earlier and stay untimed. Frames still waiting in the queue when the first frame is stamped at handoff get no later time than that frame. With asynchronous input the handoff can be later than `Run::push`; pass `pts_ns` for the capture time. Pass the source DTS if known; otherwise leave it unset. This change does not guarantee metadata preservation through parsers or downstream timestamp ordering.
- The C++ and Python default for `queue_depth` is now `-1`. Leave it unset for preset behavior. An explicit 4 now gives 4 instead of 2 for `Realtime`, 8 for `Reliable` or 1 for synchronous runs. With the depth unset, asynchronous graphs with branches or named inputs or outputs use a shared limit on device-backed samples held across all outputs of 4 for `Realtime` (was 6), 6 for `Balanced` and 10 for `Reliable` (was 6). Simple unnamed linear graphs keep their segment-local window.
- PyNeat now copies tensor metadata when you read `Sample.tensor` or `Sample.tensors`. After editing metadata, assign the tensor or list back to the sample. The tensor data remains shared.
- On a batched model, `Model::benchmark` counts single inferences, as `fps` does: `BenchmarkOptions::num_samples`, `BenchmarkReport::throughput_samples` and `energy_joules` count one inference per batch slot. Each pass submits whole batches until it has measured at least `num_samples` inferences and `min_duration_ms` has elapsed. When `num_samples` ends the pass, as with `min_duration_ms = 0`, a batched model submits about 1/batch as many batches as before; a pass that `min_duration_ms` ends need not submit fewer. The latency and `fps` calculations do not change. `MeasureOptions::logical_batch_size` now defaults to 0 (automatic), so a `Model::Runner` from `Model::build()` reports `throughput_inferences_per_s` as its batch rate multiplied by `compiled_batch_size()`. Rebuild C++ applications and Python bindings against the matching headers to get the automatic value: code built against earlier headers passes 1, except through the deprecated `start_measurement(bool)` overloads, which already get the automatic value. The ABI stays 8. Batch-1 numbers do not change; the printed benchmark summary now labels counts as inferences, and `MeasureReport::to_text()` prints `Logical batch size` instead of `Compiled batch size`. To keep measuring K batches, request K × `compiled_batch_size()` samples, and stop dividing `energy_joules` by the batch size. Set `logical_batch_size` to 1 to count one inference per output.
- `VideoInputGroupOptions` gained `source_fps` under ABI 8 (`libsima_neat.so.8`); rebuild C++ applications, plugins and Python bindings against matching headers. Set it to open an MP4 that declares no frame rate (`framerate=0/1`). A caps error now shows the caps that the stage in front of the failing one currently offers, when they are known, and names `source_fps` when a video decoder's encoded input declares no frame rate.
- The storage and mapping of an `OutputMemory::Owned` pull can now be shorter than the producer's buffer (see [Owned outputs](#v070-owned-outputs)). Read through the tensor views rather than relying on the producer's buffer size.
- Tensor caps whose `format` names a data type, such as `INT16`, `FP64` or `EVXX_BF16`, now give a tensor of that type, for example from `from_gst_sample`, instead of `UInt8` bytes; `data_type` newly accepts `EVXX_BF16`, `EVXX_FP32`, `EVXX_FP64` and `EVXX_FLOAT64` and reads its other names as before. When both fields are set, `data_type` wins, and unknown names still give bytes.
- A Model now normalizes image input by default. With `preprocess.normalize.enable` left at `Auto`, without statistics marked with `has_explicit_stats` and without a preset, pixels are divided by 255 and then use `normalize.mean` and `normalize.stddev` (0 and 1 unless you set them) before quantization; before, they stayed at `[0, 255]`. With fixed source arithmetic, `rescale_factor` sets the scale instead: an authored factor of `1` keeps raw pixels under `Auto`, and only a missing factor becomes `1/255`. Fixed source arithmetic with a preset or statistics marked with `has_explicit_stats` still needs an explicit `rescale_factor`. Statistics marked with `has_explicit_stats`, presets and tensor input are unchanged. For a model trained on raw `[0, 255]` pixels, set `preprocess.normalize.enable = AutoFlag::Off` (`pyneat.AutoFlag.Off`), or `enable` to `Off` on the `Normalize` transform if you use `preprocess.transforms`. Saved graphs store the requested `Auto`: for raw-pixel models, set `Off` and save them again. See [Preproc Node](/reference/nodes/preproc#normalization).
- The Neat CLI rejects options for the wrong command. Use `--offline` and `--json` only with status, and `--yes` (or `-y`), `--channel`, `--tag`, `--core-only`, and `--insight-only` only with update. Use at most one component selector.
- JSON exports now reject indentation above 1024 with `misconfig.option_out_of_range`. Larger values could previously corrupt the JSON or crash the process. A measured Run export now lists each plugin once under its node, so totals calculated from these rows can change.
- `DequantOptions(model)` now builds a working `Dequant` node that uses the model's compiled scale and zero point. In C++, `DequantOptions` gains `q_scale_by_output` and `q_zp_by_output`, keyed by output name: a model with several distinctly named outputs fills them with its defaults, and a model with one output fills `q_scale` and `q_zp`. In PyNeat, `DequantOptions.q_scale` and `DequantOptions.q_zp` each take a number, a dictionary keyed by output name, or `None` to restore the model values. A number changes that parameter for every output; a named value changes only that output. An invalid value, an unknown output name, or conflicting scalar and named edits to the same parameter raise `NeatError` with code `misconfig.option_out_of_range`. Standalone `Dequant` uses the explicit `q_scale` and `q_zp` pair instead of upstream quantization metadata. The C++ layout changes under ABI 8 (`libsima_neat.so.8`): rebuild C++ applications, plugins, and Python bindings with matching headers and runtime packages.
- `CameraInputOptions` gained six camera control fields and changes layout under ABI 8 (`libsima_neat.so.8`). Rebuild C++ applications, plugins and Python bindings with matching headers. Code that assigns fields by name or initializes only the existing fields compiles unchanged.

### Neat CLI status {#v070-cli-status}

- SDK and DevKit status JSON adds `versionState` for PyNeat and Insight. Use this field to distinguish `installed`, `missing`, and `unknown`. For PyNeat, `importFailed` and `importTimedOut` keep `version` set to `null` and report the known package version in `metadataVersion`. With `metadataOnly`, the import was not checked.
- For Core and Insight, `updateAvailable` is `null` without comparable tags, and text status does not show such a component as outdated. For Insight, `venv` is `null` when the directory is absent. The update plan shows missing Insight as a first install and defaults to `main` when no channel is supplied or known.

### Graph output names {#v070-graph-outputs}

- Pull from every name in `Run::output_names()` to keep fan-out branches draining. Connecting an unnamed output before its input can now make `output` refer to a different branch. Use a distinct `Output("name")` on each branch for stable routing. Duplicate explicit names now fail at build even when a branch was connected downstream first.
- Saving a connected graph records generated output names as explicit names. After loading, `Graph::outputs()` lists these names in node order. Choose unique names before saving fragments that you plan to combine.
- An open aggregate model output now defaults to the top-level `name` in the MPK manifest, or the archive basename if that field is missing or empty. `Model::Options::name_suffix` still distinguishes instances that use the default, and `Model::RouteOptions::buffer_name` still overrides it. Individually exposed outputs and `tensor.route.name` are unchanged.
- `Graph::inputs()` and `Graph::outputs()` no longer list a model port hint on a side the route already covers with an input or output node. Saving retains resolved input names supplied by wrappers. Older saved connections to a single aggregate model output without an explicit name override can still load.

### Saved graphs with models {#v070-saved-model-graphs}

- `Graph::load()` rebuilds model nodes from the archive at `source_path` and the saved options. It ignores the saved copies of generated node options, labels and launch text. Keep the original archive: the loader does not verify its identity. A structured model error keeps its diagnostic and recovery advice and identifies the failed fragment. If Core cannot reproduce the saved nodes, recreate and save the graph again. Standalone nodes that need typed configuration may still need to be recreated in code.
- Graphs with a `Model` fragment now save the owning graph's nondefault `kernel_runner_a65_workers` value; when absent, it defaults to `2`. Graphs without a model fragment do not save this setting.
- Files saved before 0.7.0 can omit the model options `num_classes`, `decode_type_option`, `semantic_segmentation` and `advanced_execution`, the route option `advanced_execution`, and the owning graph's execution settings. Omitted settings load with their defaults; if your graph sets any of them, recreate it in code once and save it again.

### Graph pull timeout {#v070-graph-pull-timeout}

- `Run::pull` and `pyneat.Run.pull` now honor one `timeout_ms` budget for building the output segment and waiting for a sample, including before the first push. `SIMA_GRAPH_BUILD_TIMEOUT_MS` no longer affects pulls. If startup needs more time, pass a longer timeout, or pass `-1` to wait indefinitely. A first pull can include building a downstream segment. An empty result from a timed pull does not necessarily mean end-of-stream.
- A graph pull no longer reports `Closed` while the output's last sample is still queued, also when held zero-copy outputs delay that sample. The sample stays available and is delivered before `Closed`. A pull with `-1` waits until older zero-copy outputs are released or `stop()` is called: release them, including the `Sample` you pass to the pull, before a blocking pull.

### Output placement {#v070-output-placement}

- Set `OutputOptions::placement` to `OutputPlacement::DSP` to allocate a tensor output in DSP-accessible memory (CMA on Modalix). `Model::RouteOptions::output` also configures buffering, dropping, and clock sync.

### Owned outputs {#v070-owned-outputs}

- An `OutputMemory::Owned` pull copies the byte range of each numerical tensor view instead of the producer's whole buffer. Offsets and the padding inside a strided view are kept, and the gaps between merged view ranges are zero. Images, encoded data, byte streams, tiled or opaque layouts and other non-numerical outputs still keep every byte.

### MIPI cameras {#v070-mipi-cameras}

- `CameraInputOptions` and `pyneat.CameraInputOptions` can request exposure, gain and white balance settings from a MIPI camera when a `CameraInput` graph starts: `auto_exposure`, `auto_white_balance`, `exposure_time_us`, `analogue_gain`, `digital_gain` and `color_gains` (red, blue). Unset fields keep libcamera's behavior; the settings cannot be changed or read back while the graph runs. A manual value requires its automatic mode set to `false`, otherwise `misconfig.option_out_of_range` is raised. See [Camera controls](/reference/nodes/camera-input#camera-controls).

### USB cameras {#v070-usb-cameras}

- `UsbCameraInput` captures uncompressed YUYV modes. Set `UsbCameraInputOptions::format` to `UsbCameraFormat::YUYV`; `usb_camera_info()` checks the exact mode and returns the camera's color matrix, range and colorimetry. Pass them to `PreprocOptions::input_color` to run a model on the frames, and to `ColorConvertOptions::input_colorimetry` to convert them to NV12 for H.264. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` refuses any CPU conversion in front of the encoder. MJPEG stays the default. See [Use a USB Camera](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv).

### NV12 image inputs {#v070-nv12-image-inputs}

- `Tensor::from_cv_mat` now accepts stacked `CV_8UC1` NV12 images, and `pyneat.Tensor.from_numpy` accepts the same layout as a two-dimensional `uint8` array. Pass `ImageSpec::PixelFormat::NV12` or `image_format=pyneat.PixelFormat.NV12` and build with the tensor as a seed without starting a decoder. See [Seed an NV12 image input](/develop-apps/development-workflow/graph#seed-nv12-without-a-decoder).
- A view of an image with row padding, such as a region of a wider `cv::Mat`, can now be a seed or a pushed frame. Build and push copy only its visible bytes. Before, such a view was refused with `storage too small for video input`. An NV12 region must keep all stored rows and have an even width that starts at an even column. Other NV12 regions may be refused or silently give wrong colors.
- In PyNeat, a two-dimensional array imported with `image_format=pyneat.PixelFormat.NV12` now has the shape `[H, W]` and Y and UV planes instead of `[H*3/2, W]` without planes. Such a tensor has no `to_numpy()` or DLPack export; read it with `copy_payload_bytes()` and its plane offsets and strides. The old tensor could not be built or run.

### PyNeat bindings {#v070-pyneat-request-lists}

- PyNeat now submits items appended to `GenerationRequest` and `ChatMessage` lists. Edits that used to be discarded may change the result or trigger validation errors. Use `list(request.images)` to edit a separate list without changing the request's membership.
- PyNeat now exposes `Graph.set_tensor_callback`, `Graph.validate(options, [frame])`, unseeded `Model.build(run_options=...)`, and the four `ERROR_KERNEL_*` constants.

### GenAI server {#v070-genai-server}

- The server now checks requests before any stream starts and answers HTTP 400 for malformed JSON, a raw NUL byte in the body, a body that is not a JSON object, a `model` that is not a string, unusable `messages` or `prompt`, and token limits that are not integers from 0 to 65535 (a `null` limit counts as omitted). Before, malformed JSON on the text routes and `/stop` got HTTP 500, a cache request with a raw NUL after a valid body was carried out, limits such as `-5` or `"64"` were accepted, and a chat request ending with an empty user message was answered anyway. On Ollama-compatible routes, `options.num_predict` values `-1` and `-2` and `"options": null` are still accepted and set no limit of their own.
- A stream whose client has disconnected is cancelled at the next failed write, so the next request no longer waits for the abandoned reply.
- `GenAIServer::stop()` now cancels active streams instead of waiting for the full reply. Chat and text completion streams end with a `request_cancelled` error event and `[DONE]`. Audio streams end with an `audio.transcription.done` or `audio.translation.done` event with `finish_reason: "interrupted"` and `[DONE]`, and Ollama-compatible `/api/*` streams with a final line with `"done": true` and `"done_reason": "interrupted"`. A `stop()` during warm-up makes `start()` throw and `serve()` return without listening.
- When a prompt leaves no room for a reply, Ollama-compatible streams end with a final line that carries `"done": true` and `"code": "context_length_exceeded"`.

### Video decoding {#v070-video-decoding}

- `SimaDecode` now decodes packetized H.264 (`avc`, `avc3`) and H.265 (`hvc1`, `hev1`) access units that reach it through an `Input`, for example an MP4 source fanned out to a decoder and a `VideoSender`. Neat puts `h264parse` or `h265parse` in front of the decoder. These graphs failed with `misconfig.media_caps` before. See [Fan out an MP4 file](/develop-apps/advanced-concepts/video_sender#fan-out-an-mp4-file).

### BoxDecode coordinates {#v070-boxdecode}

- [BoxDecode](/reference/boxdecode_decode_types#crop-coordinate-mapping) now maps a single ROI to source pixels for YOLO pose and segmentation and 91-class multiclass SSD (Stretch only) with a compatible kernel. YOLO masks stay on the model grid. Correction: profiles that read per-frame geometry (all but Segment Anything and SuperPoint) reject an off-center letterbox when the frame has no usable affine (dimension-only metadata with the default identity included) or the decoder cannot use one, instead of returning shifted results. For pose, segmentation and 91-class SSD, an identity affine is used only when the selected ROI or the whole image sits unscaled at the same position on the model canvas. Otherwise it is ignored: a whole, centered frame keeps the whole-frame mapping, and any other frame is rejected. Every SSD profile now requires `ResizeMode::Stretch` when the graph is built.

### Deprecations {#v070-deprecations}

- `RunAdvancedOptions::prepare_output_cpu_visible` is deprecated in C++ and PyNeat and will be removed in 1.0. Leave it unset. Core handles CPU visibility when mapping output tensors.
- `InputOptions::memory_policy` and `InputMemoryPolicy` are deprecated in C++ and PyNeat and will be removed in a future release. Leave input allocation to Core in new graphs. Existing overrides and saved graphs remain supported during migration.
- `PreprocOptions::next_cpu` is deprecated in C++ and PyNeat and will be removed in 1.0, with the C++ helpers in `builder/NextCpuPolicy.h`. The field is now empty by default. Leave it unset; Core plans the output memory from the connected nodes. Set values keep their effect: Core prints a warning once per process, and PyNeat raises a `DeprecationWarning` on each non-empty assignment. If you remove `"APU"` or `"CPU"`, a standalone `Preproc` reports the memory of its input, or `SimaAI` when the input does not say, instead of `SystemMemory`; reading the output on the CPU works as before. When several `Preproc` branches feed the same input, the memory they report must match, or the graph fails to build with an input memory mismatch. If the inputs of those branches are in different memory, keep `"APU"` or `"CPU"` on every branch until a replacement exists; otherwise remove it from all of them together.
- The `nodes::groups::InferOptions` fields `preproc_next_cpu`, `num_buffers_cvu`, `num_buffers_mla`, `queue_max_buffers`, `queue_max_time_ns`, `queue_leaky` and `sync_mode` are deprecated and will be removed in 1.0. They never took effect, because the model route sizes its own buffers and queues. `nodes::groups::preprocessing()` and `nodes::groups::infer()` now print a warning that names the fields you changed. Leave them at their defaults.
- `SIMA_MLA_NEXT_CPU` is removed from the environment variable reference. It had no effect in any released version.

### Fixes {#v070-fixes}

- Pulling different zero-copy outputs of one run from several threads no longer races while Core raises the automatic loan credit limit; the race could leave the limit too low and cause unnecessary waits.
- Pulling one branch of a graph fan-out no longer rewrites tensor storage that another branch is still reading. Each pulled zero-copy Sample now holds its output loan in its own tensors: one credit per distinct zero-copy buffer it uses, not one per frame, shared by the branches that pull the same buffer. Keep the `Tensor`, or map it with `Tensor::map`, to keep the credit. A copy of `TensorBuffer::holder` or a mapping from `TensorBuffer::map` does not guarantee the credit, while its memory still occupies the producer's buffer pool. `SIMA_INPUTSTREAM_DROP_HOLDER_AFTER_PUSH` is removed.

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
