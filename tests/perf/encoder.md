# Encoder performance

The existing performance runner has a separate encoder suite so new references do not replace historical Core/decoder baselines:

```sh
python3 tests/perf/tools/run_perf_matrix.py --suite encoder --prebuilt-tests-dir build/tests --results-dir build/encoder-performance
```

Run it exclusively on Modalix with the intended Core library and matching native encoder plugin/runtime installed. The regular performance gate and Vulcan workflow run this suite sequentially after the existing matrix. Functional encoder and sender cases remain in ordinary CTest.

Each case warms the same session with 200 frames and measures at least 500 frames and two seconds three times. A separate run submits at least 500 frames, scheduled over at least two seconds at 90% of the median completed-frame rate. All measurements use four native outputs and prepared inputs. The median must reach 90% of its saved matching reference; attempted, accepted, encoded and delivered frames must agree. Sender cases also require every emitted RTP packet to arrive in order. Producer shortfall fails independently of accepted-frame loss. The producer submits the complete scheduled count instead of discarding the last frame at a timer boundary. Producer and delivery duration must stay within 5% of the scheduled duration plus the larger of 20 milliseconds or one frame period; lateness remains reported separately. Existing process and drain timeouts remain unchanged. In routine CI, p50/p95 latency breaches during maximum-throughput runs are reported as warnings in the log, summary table and JSON; throughput, loss, startup, memory and runtime failures remain blocking.

For longer qualification measurements, set `SIMA_PERF_ENCODER_QUALIFICATION=1` on the same runner command. This uses the previous 1,000-frame/ten-second throughput minimums and a sixty-second paced measurement, and makes p50/p95 latency comparisons blocking. Both modes pace at 90%; configuration coverage, warmup, repetitions, reference identity and loss checks stay the same.

The 15 cases cover standalone H.264/H.265/MJPEG with CPU and DMA input, legacy H.264 with DMA input, raw senders with DMA input and encoded passthrough for all three codecs. The standalone and raw sender H.264 DMA paths run at both 30/1 and 30000/1001. The legacy baseline and the standalone H.264 DMA path at 30/1 use identical inputs and settings. Input hashes, raw plane layout and native encoder settings must match the saved reference. The hash covers every input frame and its caps; references store one shared raw layout and only settings relevant to the selected codec. Passthrough has no encoder settings. Encoded passthrough measures transport using prepared fixtures, not encoding throughput.

Each run retains JSON, diagnostics and a warmup bitstream capture. Completed-frame rate, encoder completion timing, output latency and paced counts are separate fields. Independent software decode/pixel checks belong outside the measured window. The emitter fails on incomplete drain or hung teardown.

References live in `baselines/v2/modalix_encoder`. They are first measured references for these Core paths, not evidence of improvement over an earlier implementation. Compare native Labs results only with matching standalone DMA settings. Keep actual environment and library identities with the qualification record when refreshing references; do not copy thresholds from another SDK or alter the input hash to make a mismatched run pass.

## Fractional rate and first output

For H.264 DMA, the standalone and raw sender cases compare the median time from first submission to first access unit across the three unpaced starts. The limits are 27.94 ms and 28.39 ms respectively, for both rates. These allow 10% above the observed 30/1 reference maxima of 25.4 and 25.81 ms, rounded to hundredths of a millisecond. This check is separate from graph startup and remains blocking during routine CI.

The 30000/1001 references were measured on Platform 3.0.1 at 1280×720 with DMA input. The middle throughput runs delivered 242.996 fps standalone and 242.434 fps through the raw sender. The 60-second paced runs at 90% of these rates completed without drops.

Run the emitter directly to compare first output with a fixed-size legacy encoder. Replace `legacy` with `standalone` for caps-sized input. The legacy encoder stays configured at 30 fps while the source supplies 30000/1001.

```sh
build/tests/perf_runtime_encoder_test --path legacy --codec h264 --input dma \
  --size 1920x1080 --input-fps 30000/1001
```

To check CBR at 4 Mbps, use `--bitrate-mode cbr --pattern high-entropy` on the standalone path. Use `--codec h264` or `--codec h265`. The four prepared NV12 frames contain different 16×16 random tiles. Use `--pattern noise` for a separate stress test with independent pixel noise. That input can exceed the target even at maximum quantization.

```sh
for rate in 30/1 30000/1001 25/2 15/2; do
  SIMA_PERF_ENCODER_QUALIFICATION=1 build/tests/perf_runtime_encoder_test \
    --path standalone --codec h264 --input dma --size 1280x720 \
    --input-fps "$rate" --bitrate-mode cbr --pattern high-entropy \
    --median-fps 66.66666666666666
done
```

This example uses a fixed reference to submit 60 frames per second for 60 seconds. For throughput qualification, supply the measured median instead. The input rate controls stream timing independently of submission speed. After 200 warmup frames, `delivered_bitrate_kbps` counts the bits in completed access units divided by the nominal stream duration and 1000. Compare it with 4000 kbps using a ±2% budget. The `p99` field measures public output latency in milliseconds and `completion.p99_ms` measures latency at the encoded access unit.

## Prepare the accepted encoded inputs

Run from the Core source root (SDK or DevKit):

```bash
python3 tests/perf/tools/prepare_codec_perf_fixtures.py \
  --output-dir build/test-assets/codec-perf
```

Both the `prepare_perf_codec_fixtures` build target and extras installation use
this command. `tools/codec_perf_fixtures.lock.json` pins the accepted H.264/H.265
streams **and** their twelve-frame NV12 references from immutable Core extras.
The preparer verifies sizes and content hashes, downloads the exact archive from
the public artifact host over HTTPS if needed, and replaces only these four
files. A generator stamp or nonempty file is not evidence of a matching
workload. Existing JPEG and I/P/B accuracy fixtures keep their separate recipes.

Verified baseline files are reusable without network access. To repair from a
previously downloaded archive without downloading again:

```bash
python3 tests/perf/tools/prepare_codec_perf_fixtures.py \
  --output-dir build/test-assets/codec-perf --offline \
  --archive /path/to/sima-neat-0.6.0+develop.0fbe72665c2a-Linux-extras.tar.gz
```

`--offline` fails if required baseline files are missing or corrupt and no
verified archive is available. Independent accuracy preparation still needs its
normal Python/Pillow and FFmpeg tools. Preparation is serialized and validates
all source/reference members before replacing any file; tests run only after it
succeeds. An interrupted preparation must be rerun, not treated as ready.

To investigate a **new** workload, use the unchanged generator explicitly in a
separate directory:

```bash
python3 tests/perf/tools/make_codec_perf_fixtures.py \
  --output-dir /tmp/new-codec-workload --force
```

These generated bytes are not the accepted benchmark inputs. A deliberate
baseline update needs independently reviewed source/reference content and new
measurements; never replace saved input fingerprints to hide a mismatch.

## Measured reference

These first references were measured on 2026-09-26 with Platform 3.0.0 build 1493, GCC 14 and GStreamer 1.26.2. Each value is the median of three warmed runs. Every corresponding 60-second run at 95% of its measured rate completed without frame loss, packet loss or producer shortfall.

| Path | Codec | Input | FPS |
|---|---|---|---:|
| legacy | H264 | DMA | 191.760651 |
| standalone | H264 | CPU | 189.256333 |
| standalone | H264 | DMA | 191.874578 |
| standalone | H265 | CPU | 239.566898 |
| standalone | H265 | DMA | 241.984181 |
| standalone | MJPEG | CPU | 390.583008 |
| standalone | MJPEG | DMA | 395.151141 |
| raw-sender | H264 | DMA | 191.371369 |
| raw-sender | H265 | DMA | 240.996281 |
| raw-sender | MJPEG | DMA | 24.989478 |
| encoded-sender | H264 | CPU | 3696.254126 |
| encoded-sender | H265 | CPU | 2132.899615 |
| encoded-sender | MJPEG | CPU | 572.802254 |

Encoded sender rows measure forwarding of prepared compressed inputs; their FPS is not encoder throughput. These references establish the 90% regression floor for matching workloads.

Raw MJPEG sending is limited to about 25 FPS in this measurement, while standalone MJPEG encoding reaches about 395 FPS and encoded passthrough reaches about 573 FPS. The raw-sender bottleneck remains unresolved; the saved reference records that limitation and does not establish its cause.

### Input mismatch diagnostics

Before encoder timing, H.264/H.265 passthrough preparation writes one
`encoder_input_diagnostics=` JSON record to stderr. It includes the source file
size/hash, the actual preparation parser's factory and plugin file/hash/version,
GStreamer version, AU count, and each AU's size/payload hash. Both the exact
emitted caps and the effective caps are retained in the diagnostic record;
parsed caps fields are explanatory only. This exposes a missing-caps fallback
without changing that existing behavior.

The observer reads the source/plugin files and hashes prepared AUs only during
cold preparation. It does not retain payload copies or diagnostic records after
preparation, add measured-loop work, or normalize caps. Its cold cost is not
included in frame throughput timing, though process-wide peak RSS can observe
preparation. The existing length-prefixed `input_fingerprint` remains the
acceptance authority and is unchanged. A mismatch still fails; diagnostics are
not permission to replace the reference fingerprint.
