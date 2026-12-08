"""Installed-runtime decoder checks requiring Modalix and packaged fixtures."""

import pyneat


def test_mjpeg_422_i420_retained_output():
  import json
  from pathlib import Path

  here = Path(__file__).resolve()
  manifests = (
      here.parents[2] / "build/test-fixtures/runtime_manifest.json",
      here.parents[4] / "lib/sima-neat/test-fixtures/runtime_manifest.json",
  )
  manifest = next((path for path in manifests if path.is_file()), None)
  assert manifest is not None, "missing installed decoder fixture manifest"
  assets = json.loads(manifest.read_text())
  fixtures = (manifest.parent.parent / assets["codec_perf_h264_fixture_rel"]).parent
  caps = "image/jpeg,width=160,height=96,framerate=10/1"
  frames = []
  references = []
  for index in range(4):
    sample = pyneat.make_encoded_sample(
        (fixtures / f"jpeg422_{index}.jpg").read_bytes(), caps,
        pts_ns=index * 100_000_000)
    sample.frame_id = index
    sample.attributes = {"fixture-frame": str(index)}
    frames.append(sample)
    references.append((fixtures / f"jpeg422_{index}.i420").read_bytes())

  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Encoded
  input_options.caps_override = caps
  input_options.memory_policy = pyneat.InputMemoryPolicy.SystemMemory
  decode = pyneat.SimaDecodeOptions()
  decode.type = pyneat.SimaDecodeType.MJPEG
  decode.out_format = pyneat.Format.I420
  decode.dec_width, decode.dec_height, decode.dec_fps = 160, 96, 10
  graph = pyneat.Graph("jpeg-422-retention")
  graph.add(pyneat.nodes.input(input_options))
  graph.add(pyneat.nodes.sima_decode(decode))
  graph.add(pyneat.nodes.output(pyneat.OutputOptions.every_frame(2)))
  options = pyneat.RunOptions()
  options.output_memory = pyneat.OutputMemory.ZeroCopy
  options.startup_preflight = False
  run = graph.build([frames[0]], options)

  def visible_pixels(sample):
    assert len(sample.tensors) == 1
    tensor = sample.tensors[0]
    assert tensor.is_i420() and len(tensor.planes) == 3
    assert (tensor.width(), tensor.height()) == (160, 96)
    pixels = tensor.contiguous().copy_payload_bytes()
    assert len(pixels) == 160 * 96 * 3 // 2
    return pixels

  retained = None
  try:
    for frame, reference in zip(frames, references):
      assert run.push([frame])
      out = run.pull(5000)
      assert out is not None, "missing decoded JPEG output"
      assert not out.owned
      assert out.pts_ns == frame.pts_ns
      assert out.frame_id == frame.frame_id
      assert out.attributes == frame.attributes
      pixels = visible_pixels(out)
      assert len(reference) == len(pixels)
      assert max(abs(a - b) for a, b in zip(pixels, reference)) <= 3
      if retained is None:
        retained, retained_pixels = out, pixels
      del out
    run.close_input()
  finally:
    run.close()
  assert retained is not None
  assert visible_pixels(retained) == retained_pixels


def _installed_fixture(name):
  from pathlib import Path
  import json
  here = Path(__file__).resolve()
  manifests = [
      here.parents[2] / "build/test-fixtures/runtime_manifest.json",
      here.parents[4] / "lib/sima-neat/test-fixtures/runtime_manifest.json",
  ]
  manifest = next((path for path in manifests if path.is_file()), None)
  assert manifest is not None, "missing installed decoder fixture manifest"
  assets = json.loads(manifest.read_text())
  return manifest.parent.parent / assets[name]


def _with_h264_level(stream, level_idc):
  """The stream with its first SPS's level_idc rewritten (what ffmpeg's h264_metadata=level= does)."""
  data = bytearray(stream)
  for start in (b"\x00\x00\x00\x01\x67", b"\x00\x00\x01\x67"):
    at = data.find(start)
    if at >= 0:
      data[at + len(start) + 2] = level_idc  # profile_idc, constraint flags, level_idc
      return bytes(data)
  raise AssertionError("no SPS in the H.264 fixture")


def test_sima_decode_num_buffers_below_stream_need_fails_with_option_error(tmp_path):
  # #1562: at 1280x720, level 5.2 allows 16 reference frames, so a decoder with 8 output
  # buffers never delivers a frame. That used to be a silent pull timeout with an empty
  # last_error(); it must be a misconfig.option_out_of_range error naming num_buffers.
  fixture = _installed_fixture("codec_perf_h264_fixture_rel")
  clip = tmp_path / "h264_720p_level52.h264"
  clip.write_bytes(_with_h264_level(fixture.read_bytes(), 52))

  def decode(num_buffers, stream=clip, frames_wanted=30, downstream=None):
    options = pyneat.SimaDecodeOptions()
    options.type = pyneat.SimaDecodeType.H264
    options.num_buffers = num_buffers
    graph = pyneat.Graph("dpb")
    graph.add(pyneat.nodes.file_input(str(stream)))
    graph.add(pyneat.nodes.h264_parse())
    graph.add(pyneat.nodes.sima_decode(options))
    if downstream:
      graph.add(pyneat.nodes.custom(downstream))
    graph.add(pyneat.nodes.output("out"))
    run = graph.build()
    frames = 0
    try:
      while frames < frames_wanted and run.pull(timeout_ms=6000) is not None:
        frames += 1
      return frames, run.last_error()
    finally:
      run.close()

  frames, error = decode(-1)
  assert frames == 30 and not error, (frames, error)

  try:
    frames, error = decode(8)
  except pyneat.NeatError as raised:
    frames, error = 0, str(raised)
  assert frames == 0
  assert "[misconfig.option_out_of_range]" in error, error
  assert "num_buffers" in error and "1280x720" in error, error
  assert "No decoded frame for" in error, error

  # The level 3.1 stream decodes with 8 buffers although the decoder warns. A stage after the
  # decoder that holds the first frame longer than the 3 s stall window must not turn that warning
  # into an error: the decoder did produce the frame.
  frames, error = decode(8, stream=fixture, frames_wanted=1,
                         downstream="identity sleep-time=4000000")
  assert frames == 1 and not error, (frames, error)
