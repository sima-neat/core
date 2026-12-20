---
title: Neat Library Release Notes
sidebar_position: 3
---

# Neat Library Release Notes

Release notes for the SiMa.ai Neat Library.

## 0.7.0 {#v070}

### Breaking changes {#v070-breaking}

- Unknown ProcessCVU targets in model or graph options or `SIMA_PROCESSCVU_RUN_TARGET` now raise `misconfig.option_out_of_range`. Replace invalid values with `AUTO`, `CPU`, or `DSP`.
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `UsbCameraInputOptions`, `UsbCameraInfo`, `PreprocOptions`, `ColorConvertOptions` and `SimaEncodeOptions` gained fields, and `usb_camera_info()` returns the larger `UsbCameraInfo` by value, so C++ applications that only use MJPEG cameras are affected too. Rebuild C++ applications, plugins and Python bindings with matching headers and runtime packages; source code needs no changes. Do not reuse ABI 7 binaries (0.6.2) or add compatibility symlinks.
- `SimaBEVPool` always publishes a dense NHWC `[1,nX,nY,nZ*C]` tensor, which a BEV model takes as its input. `SimaBEVPoolOptions::output_storage` and `pyneat.SimaBEVPoolOptions.output_storage` are removed, with the NCHW output they selected; transpose the bev yourself if you need NCHW. Reduce the bev's channels over axis 3, for example with `SimaArgMaxOptions::axis = 3`. `SimaBEVPoolOptions` changes layout under ABI 8 (`libsima_neat.so.8`): rebuild C++ applications, plugins and Python bindings against matching headers.
- `SimaBEVPoolPlanOptions::format` now defaults to `V2`, and `SimaBEVPoolOptions::plan_format` to the new `SimaBEVPoolPlanFormat::Auto`, in C++ and PyNeat. A default `SimaBEVPoolPlan` needs `context_channels`, the pool's context channel count; set `format = V1` to keep the 0.6.2 plan. An `Auto` pool takes the format of the connected `SimaBEVPoolPlan` or of a plan passed to `Graph::build`, and `V2` otherwise. A pool whose `plan_format` disagrees with its plan now fails `Graph::build` with `misconfig.kernel_request`, naming both formats, instead of failing its first frame with `infra.accelerator_execution_failed`. A pool set to `plan_format = V1` with a plan left at its default `format` now fails this way; leave the pool at `Auto` or set `format = V1` on the plan too. An app that keeps the 0.6.2 defaults, calls `Graph::build` without inputs and pushes a saved V1 plan now fails at that push; set `plan_format = V1` on the pool. For BF16 inputs, also set `input_dtype = TensorDType::BFloat16` on the plan: a `V2` plan budgets its EV74 caches in bytes, which a `V1` plan doesn't, and BF16 `bev` bytes can differ from `V1` because each sum follows the plan's point order.
- Without an explicit `dtype`, `Tensor.from_list` now raises `ValueError` when an integer would overflow `Int32` during conversion. Check the reported index and correct the value or choose a supported data type that preserves it.
- The Neat Library C++ ABI is now 8 (`libsima_neat.so.8`). `OutputOptions`, `Model::RouteOptions`, `SimaDecodeOptions` and `RtspDecodedInputOptions` gained fields, so `SimaDecode` is larger too. Rebuild C++ applications, plugins, and Python bindings with matching headers and runtime packages.
- `Run::push` and `Run::try_push` now raise `NeatError` for explicit input, ingress, and lifecycle errors. Use `misconfig.input_shape`, `misconfig.pipeline_shape`, or the new `runtime.push` instead of matching the old `[runtime.pull]` prefix. Backpressure, input-side closure returning false, and pull behavior are unchanged.
- `Run::run` and `Model::Runner::run` now use the same `NeatError` codes for input validation and submission, including `runtime.push` when submission is refused after `close_input()` and there is no more specific cause. In Python, catch `pyneat.NeatError` instead of only `RuntimeError` for these failures and branch on `error_code`. Output waits and timeouts are unchanged.
- `Graph::build` and `Graph::run` now raise `NeatError` with `misconfig.input_shape` for a `Sample` without a payload, including a Bundle that was only reserved; such a Bundle was previously read past its fields. An empty `Sample` raised a plain `std::runtime_error` before, which PyNeat reported as `RuntimeError`. Catch `NeatError` and check its error code instead.
- Invalid inference terminal selectors, preprocessing settings (including model-managed `Preproc` output dtype), and options of the video groups `RtspEncodedInput`, `RtspDecodedInput`, `HttpMjpegDecodedInput` and `VideoSender` and of the factories `SimaEncode`, `RTSPInput`, `HttpSource` and `MultipartJpegDemux` now raise `NeatError` at the original validation points. `normalize_multipart_header_capture()` still throws `std::invalid_argument`. `Graph::load` refuses a saved `VideoSender` with odd dimensions with `io.parse`. Replace Python `RuntimeError`-only and `ValueError`-only catches with `pyneat.NeatError` and branch on `error_code`. In C++, catch `NeatError` rather than `std::invalid_argument` for these failures and read `report().error_code`. See the [Error code catalog](/reference/error-codes).
- The C++ and Python default for `queue_depth` is now `-1`. Leave it unset for preset behavior. An explicit 4 now gives 4 instead of 2 for `Realtime`, 8 for `Reliable` or 1 for synchronous runs. With the depth unset, asynchronous graphs with branches or named inputs or outputs use a shared limit on device-backed samples held across all outputs of 4 for `Realtime` (was 6), 6 for `Balanced` and 10 for `Reliable` (was 6). Simple unnamed linear graphs keep their segment-local window.
- PyNeat now copies tensor metadata when you read `Sample.tensor` or `Sample.tensors`. After editing metadata, assign the tensor or list back to the sample. The tensor data remains shared.
- JSON exports now reject indentation above 1024 with `misconfig.option_out_of_range`. Larger values could previously corrupt the JSON or crash the process. A measured Run export now lists each plugin once under its node, so totals calculated from these rows can change.
- `SimaDecode`, `H264Decode` and the decoded input groups now refuse these settings when the node is created, with a `NeatError` (`pyneat.NeatError` in Python) carrying `misconfig.option_out_of_range`; update `catch` and `except` clauses:
  - With `raw_output`, an `out_format` other than NV12, I420 or (JPEG/MJPEG only) NV16 on `SimaDecode`, or other than NV12 or I420 on `H264Decode`. Before, `SimaDecode` threw `std::invalid_argument` (`ValueError` in Python) when the graph was built, and `H264Decode` accepted it although the decoder output NV12. `H264Decode` takes NV12 and I420 in any letter case, with `YUV420` and `YUV420P` as names of I420, and now decodes to I420. `YUV420P` now names I420 in every `FormatSpec`; before, it meant no format, and `SimaDecode` decoded NV12. Without `raw_output`, `H264Decode` now spells the format as `FormatSpec` does, so a lower-case format works. `SimaDecode` without `raw_output` now spells a YUYV or YUY2 `out_format` as `YUY2` in its caps.
  - Positive decoder `num_buffers` and `input_buffers` outside 2 to 100; 0 or less keeps the decoder default. Before, the decoder ignored them. `RtspDecodedInputOutputSpec` refuses the same settings.
- `SimaEncode` refuses frame sizes outside the hardware encoder's limits when the run starts: H.264 below 128x96, H.265 below 256x128, MJPEG below 32x32 or with a width that is not a multiple of 16, any size above 4096 (MJPEG height 8192), and odd H.264 or H.265 dimensions. Some of these sizes encoded before. See 'Hardware encoding' in the node documentation for the table.
- The decoder refuses a configured frame size below its minimum when the decoder starts: H.264 below 80x96, H.265 below 128x128 and JPEG or MJPEG below 8x32. These minimums were not checked before; some sizes below them decoded before, for example H.265 160x96. The run fails with one `neatdecoder` error, `Decoder refused the configuration`, which names the codec and the size but not the range; the range is in the system journal line starting `simaai_dec:`. See the decoder minimum sizes table in the node documentation.
- When the element after a decoder or encoder refuses its caps (not-negotiated), the run now fails with `misconfig.media_caps`.

### EV74 firmware {#v070-ev74-firmware}

- Update the Neat Library and the EV74 firmware together: install the complete Core bundle. The Neat Library now reads the layout of EV74 requests from the firmware. See [Install or Update Neat Library](/getting-started/neat-library/install-or-update/).
- Neat Library 0.6 refuses the 0.7 firmware. To go back to 0.6, install the complete Core bundle of that release.
- For now, Neat Library 0.7 can still use 0.6 firmware for operations whose version has not changed. `Preproc` has changed and needs the 0.7 firmware.
- On a DevKit, preparing a model or graph with EV74 stages now contacts the EV74, also in `Graph::validate()`. The application needs access to `/dev/cvu` and `/dev/dma_heap/linux,cma`, and matching firmware. A computer without an EV74 does not need them.
- When Neat finds firmware that does not match, the kernel error is now `misconfig.kernel_unsupported` instead of `infra.accelerator_execution_failed`, and it tells you to install the complete Core bundle. See [Troubleshooting](/reference/troubleshooting#firmware-mismatch).

### Graph output names {#v070-graph-outputs}

- Pull from every name in `Run::output_names()` to keep fan-out branches draining. Connecting an unnamed output before its input can now make `output` refer to a different branch. Use a distinct `Output("name")` on each branch for stable routing. Duplicate explicit names now fail at build even when a branch was connected downstream first.
- Saving a connected graph records generated output names as explicit names. After loading, `Graph::outputs()` lists these names in node order. Choose unique names before saving fragments that you plan to combine.

### Output pulls {#v070-output-pulls}

- A run that waits because a zero-copy output loan was refused now retries every 5 ms instead of every 50 ms.

### Output placement {#v070-output-placement}

- Set `OutputOptions::placement` to `OutputPlacement::DSP` to allocate a tensor output in DSP-accessible memory (CMA on Modalix). `Model::RouteOptions::output` also configures buffering, dropping, and clock sync.

### USB cameras {#v070-usb-cameras}

- `UsbCameraInput` captures uncompressed YUYV modes. Set `UsbCameraInputOptions::format` to `UsbCameraFormat::YUYV`; `usb_camera_info()` checks the exact mode and returns the camera's color matrix, range and colorimetry. Pass them to `PreprocOptions::input_color` to run a model on the frames, and to `ColorConvertOptions::input_colorimetry` to convert them to NV12 for H.264. `SimaEncodeOptions::input_policy = EncoderInputPolicy::RequireDirect` refuses any CPU conversion in front of the encoder. MJPEG stays the default. See [Use a USB Camera](/develop-apps/advanced-concepts/usb-camera-input#capture-yuyv).

### Deprecations {#v070-deprecations}

- `RunAdvancedOptions::prepare_output_cpu_visible` is deprecated in C++ and PyNeat and will be removed in 1.0. Leave it unset. Core handles CPU visibility when mapping output tensors.
- `InputOptions::memory_policy` and `InputMemoryPolicy` are deprecated in C++ and PyNeat and will be removed in a future release. Leave input allocation to Core in new graphs. Existing overrides and saved graphs remain supported during migration.
- `decoder_tuning` and `memory_opt` (`decoder_memory_opt` on `RtspDecodedInputOptions`) are deprecated and print one warning per process when set; PyNeat also raises a `DeprecationWarning` when you assign them. `memory_opt` has no effect. `decoder_tuning` `throughput-low-latency` sets `dpb_mode` to `no-reordering` when `dpb_mode` is empty, the DPB setting that preset made before; the other presets have no effect. `decoder_tuning` is still validated. Set `dpb_mode` instead.

### Decoder {#v070-decoder}

- New `SimaDecodeOptions::dpb_mode` (`RtspDecodedInputOptions::decoder_dpb_mode`; `pyneat` has both) selects a decoder DPB mode, `normal` or `no-reordering`, and is sent to `neatdecoder` as `dpb-mode`.
  `no-reordering` is the caller's promise that the stream needs no reordering.
  For progressive H.264 it is applied whatever the stream says; a stream that does reorder is decoded without error (with enough output buffers; below the minimum it can stall with no error) but its frames come out in decoding order, with their own timestamps. With `no-reordering`, a later H.264 SPS with more reference frames than the first one had, and more than 2, is refused as an unsupported level (status 524).
  HEVC applies it to the output only: a picture is output no later than the end of its decoding, and the DPB size stays the level's.
  A HEVC stream that does reorder comes out in an order that is neither display order nor guaranteed decoding order, every frame once.
  H.264 whose SPS allows interlaced coding (`frame_mbs_only_flag` 0) and JPEG run in normal mode and the decoder warns.
  Such an H.264 stream of frame pictures (not MBAFF, not field pictures) decodes with the normal DPB and, at a configured width times height of at most 921,600 pixels (1280x720 and 720x1280 included), with one command in flight: on one DevKit a 1280x704 stream with `no-reordering` decoded all 60 frames equal to a software decode, with the warning `dpb-mode=no-reordering was not applied; the decoder runs with the normal DPB (minimum output count 8)`; its unpaced speed was 41 to 42 percent lower than in the default mode, the same as for a progressive stream (pipeline time of 600 frames, two DevKits), and the automatic output count was 10 against 11 in the default mode (7 for a progressive stream with `no-reordering`).
  With frame cropping the decoder applies the full SPS crop: a 1280x720 stream coded as 1280x736 with a crop of 16 rows is output as 1280x720, with every frame, in both DPB modes.
  The decoder refuses H.264 field pictures before any frame is delivered (status 525, one fatal `neatdecoder` error `Decoder refused the stream: unsupported interlaced stream`, no restart; checked on a board with a crafted clip whose slice headers declare field pictures, a header-only edit and not an encoder-made field stream), but an MBAFF stream only after the end of the stream is signalled (status 527); until then it delivers no frame and no error.
  A `neatdecoder` without the `dpb-mode` property fails the pipeline parse, so use the option only with a scheduler that has it.
  In one measurement (a gst plug-in pipeline, one board, one run per count, a 720p H.264 stream of 60 frames with four reference frames and no VUI `bitstream_restriction`), the normal DPB stalled with 2, 3, 4 and 6 output buffers at level 3.1 and with 2, 3, 4, 6, 8 and 10 at level 4.0, and decoded all frames from 8 and 13 (7, 11 and 12 were not tried).
  With `no-reordering` (one command in flight) a stream with one reference frame decoded all 60 frames with 2 to 6 buffers at both levels, and a stream with four reference frames stalled with 2 and 3 buffers and decoded with 5.
  This is not a guarantee.
  `decoder_tuning` `throughput-low-latency` alone now sends `dpb-mode`, so it also needs a scheduler whose `neatdecoder` has that property.

- With `no-reordering`, progressive H.264 at any size sizes its motion-vector and picture-order buffers from the DPB size derived from the stream's SPS instead of the level, which can lower the minimum output count. For H.264 and H.265 with a configured width times height of at most 921,600 pixels (1280x720 and 720x1280 included), the decoder also keeps one command in flight instead of two, and the minimum output count, read from the decoder's output request on one DevKit, is one lower than with two commands in flight: for example 5 instead of 6 for a 720p H.264 stream with one reference frame, 7 instead of 8 with four, and for HEVC 8 instead of 9 at level 3.1 and 14 instead of 15 at level 4.0. The configured width and height are `dec_width` and `dec_height`; when they are unset, the caps size, or for H.264 caps without one the size the plug-in parses from the SPS.
  Measured on one DevKit with 720p H.264: 60 streams at 10 fps with 4 output buffers decoded at full rate, every channel at least 9.8 fps, with a peak DMA-BUF of 1,359 MiB, about 22.7 MiB per stream; up to 65 streams decoded with every channel at least 9.0 fps (65 in three of three runs on one DevKit and two of three on a second one, which ran a different decoder build).
  The 22.7 MiB is the peak DMA-BUF of the whole pipeline on the board (not of the decoder alone) in runs of 60 to 76 streams, divided by the number of streams; the setup was `decoder_tuning` `throughput-low-latency`, which selects `no-reordering`.
  With the decoder that this change replaces, a run of 60 streams with the same example and settings held 1,527 MiB of DMA-BUF in steady state, about 25.5 MiB per stream (with this decoder the steady-state total of a 60-stream run was within 1 MiB of its peak). With that decoder, the `decoder_tuning` `throughput-low-latency` preset used for these runs already selected no reordering with one command in flight up to a configured width times height of 921,600 pixels (1280x720 and 720x1280 included).
  One stream alone, with the automatic output buffer count, peaked at about 28.4 MiB with the new decoder and at about 28.4 MiB with the decoder that this change replaces, with that preset. The one-stream figures were measured with a `gst-launch` pipeline with zero-copy output and `fakesink`, on one DevKit, median of three runs, with the final build of the new decoder. In every one-stream arm measured with both decoders (the default mode included), the new decoder was level with the replaced one, 0.01 to 0.05 MiB below it. One stream alone was not measured with the code that gave the 22.7 MiB figure.
  With 6 output buffers, up to 67 HEVC streams (720p, level 3.1, 10 fps) decoded with every channel at least 9.2 fps. With the decoder that this change replaces, on the same DevKit and with the same rule of at least 9.0 fps on every channel, 51 streams passed in 3 of 3 runs, 52 in 2 of 3, and 53 in none of 3.
  Both runs used fewer output buffers than the minimum given above (5 for H.264, 8 for HEVC at level 3.1); the decoder warns for such a count, so these counts are measurements, not a supported configuration.
  In measurements on the final build of the new decoder, with one command in flight, one 720p stream of I and P frames decoded without pacing at 381.4 fps (H.264) and 429.8 fps (H.265), against 612.0 fps and 683.0 fps with the default `dpb_mode` (two commands in flight); a `gst-launch` pipeline with zero-copy output and `fakesink`, on one DevKit, median of three runs.
  With the decoder that this change replaces, the same pipeline gave 378.5 fps and 423.2 fps with `decoder_tuning` `throughput-low-latency`, and 576.8 fps and 671.9 fps with its default tuning.
  At 30 fps the new decoder had the same latency with both settings (2.9 ms for H.264, 2.7 ms for H.265). The effect on several channels at once was not measured.

- H.264 and H.265 at 4K reserve 2 buffers for the next element.
  Measured with `gst-launch` pipelines on one DevKit (one decoder process per stream, 4K 30 fps clips of I and P frames) and compared with the decoder that this change replaces (the baseline), one 4K stream holds 339 MiB (H.265) and 367 MiB (H.264) of DMA-BUF, the same as the baseline, and 5 H.265 and 4 H.264 streams fit the 1,788 MiB decoder area (baseline: 4 H.264 and 5 H.265 streams).
  Single-stream 4K speed (synthetic clips of I and P frames, GOP 30, 24 Mbps, measured on another DevKit) is 93.2 fps for H.265 and 77.2 fps for H.264 (baseline: 85.1 and 68.9).

- The decoder takes its buffers from the 1,788 MiB `linux,cma` area of a DevKit, not from the whole `CmaTotal` in `/proc/meminfo`.
  With `decoder_tuning` `throughput-low-latency` (which selects `no-reordering`, one command in flight), in runs of 60 to 76 streams (720p H.264) the peak DMA-BUF of the whole pipeline on the board (not of the decoder alone), divided by the number of streams, was about 22.7 MiB per stream with 4 output buffers, and in runs of 62 to 67 streams (720p HEVC) about 25.7 MiB per stream with 6 output buffers, on one DevKit.
  One H.264 stream alone, with the automatic output buffer count, peaked at about 28.4 MiB with the new decoder, measured on its final build (a `gst-launch` pipeline with zero-copy output and `fakesink`, one DevKit, median of three runs); it was not measured with the code that gave the figures above.
  A decoder buffer is an open file: the process held about 51 open files per 720p H.264 stream and about 61 per 720p HEVC stream in these runs (all its files counted; the open-file limit was raised to 65,536), so a process that runs many channels can reach its open-file limit (`ulimit -n`). 'Decoder memory and channel limits' in the node documentation lists the stream counts tested and their conditions; limits depend on resolution, codec, buffer count and stream structure.

- The decoder accepts an MJPEG frame with an odd width and outputs it as NV16 or NV12; an odd width in I420 output is still refused. The decoder IP specifies JPEG width and height in multiples of 8, so an odd size is outside the specification and not a hardware guarantee; the plugin accepts it only as a software-tolerant layout. The nodes after the decoder do not all take such a frame: `Tensor::validate()` reports an odd width of NV12, NV16 and I420 as invalid, an image transform needs an even width for NV12, NV16 and I420 and an even height for NV12 and I420, for a YUV source and for a YUV output, `SimaRender` takes only NV12 and I420 with an even width and height, and the encoder refuses odd sizes. Crop or convert such frames first; 'Decode MJPEG cameras' in the node documentation lists the rules. The decoder side of an odd-sized frame was run on a board; the nodes after the decoder were not run with such a frame. With H.264 or H.265 and `dec-type` set, NV16 is refused at start with an error from the `neatdecoder` plugin, `NV16 output is only available for 4:2:2 MJPEG; H.264/H.265 4:2:2 decoding is unsupported`; before, the start failed with `Decoder init failed before start`. A `SimaDecode` node with `raw_output` refuses NV16 with H.264 or H.265 earlier, at creation. The start-time refusal and the odd-width decoding were checked on a board. The error text comes from the plugin and can change with it.

- New `SimaDecodeOptions::sched` (`RtspDecodedInputOptions::decoder_sched`; `pyneat` has both) is an opt-in load check for the decoder's channel admission and is sent to `neatdecoder` as `dec-sched`. Empty keeps the decoder default, `non-realtime`, the mode the decoder used before, so an application that leaves `sched` unset behaves as before. `realtime` refuses a channel that does not fit the decoder's capacity as counted for this process; `non-realtime` has no load check, so the total load can exceed what the decoder IP sustains and all frame rates drop. For H.264, H.265 and JPEG channels, the two modes cannot be mixed in one process. A `neatdecoder` without the `dec-sched` property fails the pipeline parse, so use the option only with a scheduler that has it.

- A refusal of the channel (status 506) or of the stream by the decoder (unsupported bit depth, chroma format, resolution, level, interlace, profile or stream; statuses 521 to 527) fails the run with one `neatdecoder` error that names the status and, for a stream refusal, the codec and the configured size. Some cases are refused earlier, with an error that names no status: `neatdecoder` refuses the caps of an H.264 or H.265 stream that the parser declares as 4:2:2 or as other than 8-bit, and a configured frame size outside the decoder's range fails the start with `Decoder refused the configuration`.
  An unsupported stream (status 527, for example MBAFF) is refused the same way, but only after the end of the stream is signalled; until then a live stream delivers no frame and no error.

- A 4:2:2 JPEG or MJPEG stream decodes natively to NV16 (`out_format` NV16 with `raw_output`), with no extra buffer. With `out_format` I420 the decoder library converts it on the CPU; that conversion holds one extra NV16 buffer per output (1,966,080 B at 720p) that the buffer counts do not include. NV12 is refused with `misconfig.media_format`, and so is every other `SimaDecode` `out_format` except I420 when `raw_output` is false, because that path decodes to NV12 first: request I420, or NV16 with `raw_output`, and convert downstream yourself if you need another format. 4:2:2 is outside the decoder IP's specified 8-bit 4:2:0 JPEG, so it is not a hardware guarantee.

- A JPEG or MJPEG frame whose chroma format differs from the first frame of the channel, such as a one-component (grayscale) frame after a 4:2:0 frame, is not decoded. With any `SimaDecode` `out_format` other than I420, a change between 4:2:0 and 4:2:2 fails the run with `misconfig.media_format`. Any other such frame makes `neatdecoder` restart the decoder and post a warning; the run continues if the frames after the restart decode, and fails after repeated restarts (more than 3 in 30 seconds) or if the stream ends before a decoded picture has recovered it. A grayscale first frame is refused. A chroma change within one stream is outside the decoder IP's specified 8-bit 4:2:0 JPEG, so it is not a hardware guarantee.

### Encoder {#v070-encoder}

- H.265 encodes with a flat scaling list (the default of the new codec library), not the default lists of 0.6.2. The bitstream differs at the same settings; at equal bitrate the difference was at most about 0.1 dB on the real 1080p clip measured and larger on a real 720p clip.
- The encoder writes a Picture-Timing SEI message in every access unit and a Buffering-Period SEI message on I pictures of every H.264 and H.265 stream, and H.265 also writes an Active Parameter Sets SEI message in every access unit; before, it wrote none. No option turns them off yet.
- H.265 encodes a level 4.0 request, which is also the default, as level 4.1; before, it was written as 4.0. H.264 is unchanged.
- A `neatencoder` with a custom SEI (`enc-sei-payload-type`, `enc-sei-prefix`, `enc-sei-payload-hex`) takes only a prefix `user_data_unregistered` message (type 5) that starts with a 16-byte UUID. Any other SEI setting fails the encoder start with an error; before, other types were passed on.
- `SimaEncode` (the `neatencoder` element) requests non-realtime encoder channels. More than two encoders of width up to 2048, which use one encoder core each, can therefore start in one process; before, a third encoder in one process was refused when the encoders started one after another. A non-realtime channel has no load check, so the total load of all channels can exceed what the encoder IP sustains, and the frame rates of all channels then drop. There is no option to change the mode.

### Diagnostics {#v070-diagnostics}

- A WARNING from a Neat GStreamer element (`neat*`, `sima*`) is printed to stderr as `[WARN] <element>: <text>`, once per element and text, for the first 64 such pairs per pipeline, and kept in `GraphReport::bus`, which keeps every ERROR and the first 64 and last 192 other messages, with one `DROPPED` entry giving the number left out. An app reads this bus when a run fails, from `NeatError::report()` or `PullError::report`. Texts with a raw pointer, a source path or `gst_`, longer than 240 bytes or of more than one line are not printed; URL credentials are redacted. Warnings posted after a run has started are not guaranteed to be printed or kept. A run with neither an Input nor an Output does not read them.
- If a configuration error of such an element has no structured reason, or one that a similar filter refuses, the `Reason:` line of the `io.parse` diagnostic shows the element's message when the filter above allows it.
- An explicit decoder `num_buffers` below the decoder's minimum for the stream decodes with one warning and can stall with no error. In measurements (a gst plug-in pipeline, one board, one run per count, 720p H.264 streams) the pipeline stopped after 0 to 4 frames, with no error and no exit, and logged only the startup warning and a `No session completion` warning every 2 to 2.5 s (at `GST_DEBUG` level 2, warning). The minimum in the warning is conservative: some counts below it decoded all frames; for example 6 buffers against a minimum of 9 decoded all 150 frames of a 720p H.264 file. Leave `num_buffers` unset (`-1`) or use at least the recommended count.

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
