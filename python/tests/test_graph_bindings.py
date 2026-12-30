"""Model-free Graph binding tests; need GStreamer videotestsrc, capsfilter and app plugins."""

import gc
import os
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import numpy as np
import pytest

import pyneat as pn


def _finite_source():
  graph = pn.Graph("callback_source")
  graph.custom_with_role(
      "videotestsrc name=test_src num-buffers=5 pattern=black ! capsfilter name=test_caps "
      "caps=video/x-raw,format=RGB,width=320,height=240", pn.InputRole.Source)
  graph.add(pn.nodes.output("out", pn.OutputOptions.every_frame(5)))
  return graph


def _exercise_source_callbacks():
  graph = _finite_source()
  unrelated = _finite_source()
  retained = []
  caller = threading.get_ident()

  def first(frame):
    assert threading.get_ident() == caller
    retained.append(frame)
    for replacement in (None, lambda other: True):
      with pytest.raises(pn.NeatError, match="source run is active") as active:
        graph.set_tensor_callback(replacement)
      assert active.value.error_code == pn.ERROR_PIPELINE_SHAPE
    for recursive in (graph.run, graph.run_source):
      with pytest.raises(pn.NeatError, match="source run is already active") as active:
        recursive()
      assert active.value.error_code == pn.ERROR_PIPELINE_SHAPE
    unrelated.set_tensor_callback(lambda other: False)
    unrelated.run_source()
    unrelated.set_tensor_callback(None)
    return False

  assert graph.set_tensor_callback(first) is None
  assert graph.run_source() is None
  assert len(retained) == 1
  initial = retained[0].to_numpy(copy=True)
  assert initial.shape == (240, 320, 3) and initial.dtype == np.uint8

  def more(frame):
    assert threading.get_ident() == caller
    retained.append(frame)
    return True

  graph.set_tensor_callback(more)
  assert graph.run() is None
  assert len(retained) == 6
  with pytest.raises(TypeError, match="expected a callable or None"):
    graph.set_tensor_callback(7)
  for not_bool, name in ((1, "int"), (np.True_, "numpy.bool")):
    graph.set_tensor_callback(lambda frame, value=not_bool: value)
    with pytest.raises(TypeError, match=f"callback must return bool, got {name}"):
      graph.run_source()

  original = ValueError("source callback test")

  def fail(frame):
    raise original

  graph.set_tensor_callback(fail)
  with pytest.raises(ValueError) as raised:
    graph.run()
  assert raised.value is original
  graph.set_tensor_callback(None)
  with pytest.raises(pn.NeatError, match="tensor callback not set") as missing:
    graph.run_source()
  assert missing.value.error_code == pn.ERROR_PIPELINE_SHAPE
  del graph
  np.testing.assert_array_equal(retained[0].to_numpy(copy=True), initial)
  print("source callbacks complete")


def test_graph_source_tensor_callback():
  # The subprocess uses only finite CPU test sources and catches reentrancy hangs.
  # Core refuses to start with the plugin path that an earlier test in this process set.
  env = os.environ.copy()
  env.pop("GST_PLUGIN_SYSTEM_PATH_1_0", None)
  child = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                         capture_output=True, text=True, timeout=30, check=False, env=env)
  assert child.returncode == 0, child.stdout + child.stderr
  assert "source callbacks complete" in child.stdout


def _push_graph(*, resize=False, float_tensor=False, fragment=None, image_format=pn.Format.RGB):
  graph = pn.Graph("validation_input")
  config = pn.InputOptions()
  config.is_live = False
  config.width, config.height, config.depth = 32, 24, 1 if float_tensor else 3
  config.payload_type = pn.PayloadType.Tensor if float_tensor else pn.PayloadType.Image
  config.format = pn.Format.FP32 if float_tensor else image_format
  graph.add(pn.nodes.input("in", config))
  if resize:
    options = pn.ResizeOptions()
    options.width, options.height = 160, 120
    graph.add(pn.nodes.resize(options))
  if fragment:
    graph.custom(fragment)
  graph.add(pn.nodes.output("out"))
  return graph


def test_graph_validate_with_input():
  rgb = np.zeros((24, 32, 3), dtype=np.uint8)
  graph = _push_graph(resize=True)
  report = graph.validate()
  assert report.error_code == pn.ERROR_PIPELINE_SHAPE
  assert report.pipeline_string == "<input required>"
  assert "Input() is present" in report.repro_note
  options = pn.ValidateOptions()
  options.parse_launch = False
  report = graph.validate(options=options, input=[rgb])
  assert report.error_code == ""
  assert report.repro_note == "validate(input, parse_launch=false): skipped."

  graph = _push_graph()
  tensor = pn.Tensor.from_numpy(rgb, copy=False, memory=pn.TensorMemory.CPU,
                                layout=pn.TensorLayout.HWC)
  for seed in ([rgb], (tensor,)):
    report = graph.validate(pn.ValidateOptions(), seed)
    assert report.error_code == ""
    assert report.repro_note == "validate(input): preroll OK (PAUSED)."


def test_graph_validate_checks_the_declared_image_format_like_run():
  rgb = np.zeros((24, 32, 3), dtype=np.uint8)
  graph = _push_graph()
  tagged = {fmt: pn.Tensor.from_numpy(rgb, copy=True, memory=pn.TensorMemory.CPU,
                                      layout=pn.TensorLayout.HWC, image_format=fmt)
            for fmt in (pn.PixelFormat.RGB, pn.PixelFormat.BGR)}
  for accepted in ([rgb], [tagged[pn.PixelFormat.RGB]]):
    report = graph.validate(pn.ValidateOptions(), accepted)
    assert report.error_code == "", report.repro_note
    assert [out.to_numpy().shape for out in graph.run(accepted)] == [(24, 32, 3)]
  for call in (lambda seed: graph.validate(pn.ValidateOptions(), seed), graph.run):
    with pytest.raises(pn.NeatError, match="image format mismatch") as refused:
      call([tagged[pn.PixelFormat.BGR]])
    assert refused.value.error_code == pn.ERROR_INPUT_SHAPE
    assert "BGR" in str(refused.value) and "RGB" in str(refused.value)


@pytest.mark.parametrize("declared, tagged, channels", [
    (pn.Format.YUYV, pn.PixelFormat.RGB, 3),
    (pn.Format.RGB, pn.PixelFormat.YUYV, 2),
], ids=["rgb_tensor_yuyv_input", "yuyv_tensor_rgb_input"])
def test_image_format_mismatch_names_formats_as_users_write_them(declared, tagged, channels):
  graph = _push_graph(image_format=declared)
  tensor = pn.Tensor.from_numpy(np.zeros((24, 32, channels), dtype=np.uint8), copy=True,
                                memory=pn.TensorMemory.CPU, layout=pn.TensorLayout.HWC,
                                image_format=tagged)
  calls = [graph.run]
  if channels == 3:  # validate takes one- or three-channel frames only
    calls.append(lambda seed: graph.validate(pn.ValidateOptions(), seed))
  for call in calls:
    with pytest.raises(pn.NeatError, match="image format mismatch") as refused:
      call([tensor])
    assert refused.value.error_code == pn.ERROR_INPUT_SHAPE
    message = str(refused.value)
    assert f"tensor is {tagged.name}, InputOptions.format is {declared.name}; use the same" in message
    assert "YUY2" not in message


def test_graph_validate_input_contract():
  graph = _push_graph()
  options = pn.ValidateOptions()
  options.parse_launch = False
  rgb = np.zeros((24, 32, 3), dtype=np.uint8)
  for wrong in (rgb, pn.Sample(), [pn.Sample()], None, [None]):
    with pytest.raises(TypeError, match="list or tuple containing one tensor"):
      graph.validate(options, wrong)
  for empty_or_multiple in ([], [rgb, rgb]):
    report = graph.validate(options, empty_or_multiple)
    assert report.error_code == pn.ERROR_INPUT_SHAPE
    assert f"expected one input, got {len(empty_or_multiple)}" in report.repro_note

  short = pn.Tensor.from_numpy(rgb, copy=False, memory=pn.TensorMemory.CPU)
  short.shape = [48, 32, 3]
  short.strides_bytes = []
  encoded = pn.Tensor.from_numpy(rgb, copy=False, memory=pn.TensorMemory.CPU,
                                 byte_format=pn.ByteFormat.Raw)
  for invalid in (np.zeros((3, 24, 32), dtype=np.uint8),
                  np.zeros((3, 24, 3), dtype=np.uint8),
                  np.zeros((1, 24, 32, 3), dtype=np.uint8),
                  np.zeros((24, 32, 3), dtype=np.float64),
                  np.zeros((24, 32, 4), dtype=np.uint8),
                  np.zeros((24, 32, 6), dtype=np.uint8)[:, :, ::2], rgb[:, :30],
                  short, pn.Tensor(), encoded):
    report = graph.validate(options, [invalid])
    assert report.error_code == pn.ERROR_INPUT_SHAPE
    assert "input[0] cannot be viewed as a packed HW/HWC matrix" in report.repro_note

  read_only = rgb.copy()
  read_only.flags.writeable = False
  with pytest.raises(pn.NeatError, match="read-only") as rejected:
    graph.validate(options, [read_only])
  assert rejected.value.error_code == pn.ERROR_INPUT_SHAPE

  missing = _push_graph(fragment="definitely_not_a_neat_test_plugin")
  report = missing.validate(pn.ValidateOptions(), [rgb])
  assert report.error_code == pn.ERROR_PLUGIN_MISSING


@pytest.mark.parametrize("shape", [(24, 32, 3), (24, 32)])
@pytest.mark.parametrize("dtype,expected", [
    (np.int8, pn.TensorDType.Int8),
    (np.uint16, pn.TensorDType.UInt16),
    (np.int16, pn.TensorDType.Int16),
    (np.int32, pn.TensorDType.Int32),
    (np.float64, pn.TensorDType.Float64),
])
def test_graph_validate_names_refused_dtype(dtype, expected, shape):
  options = pn.ValidateOptions()
  options.parse_launch = False
  report = _push_graph().validate(options, [np.zeros(shape, dtype=dtype)])
  assert report.error_code == pn.ERROR_INPUT_SHAPE
  assert f"expected uint8 or float32, got dtype {expected.name}" in report.repro_note


def test_graph_validate_names_refused_bfloat16():
  options = pn.ValidateOptions()
  options.parse_launch = False
  tensor = pn.Tensor.from_numpy(np.zeros((24, 32), dtype=np.uint16), copy=True,
                                memory=pn.TensorMemory.CPU)
  tensor.dtype = pn.TensorDType.BFloat16
  report = _push_graph().validate(options, [tensor])
  assert report.error_code == pn.ERROR_INPUT_SHAPE
  assert "expected uint8 or float32, got dtype BFloat16" in report.repro_note


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_graph_validate_borrows_dlpack_for_the_call(dtype):
  class Provider:
    def __dlpack__(self):
      frame = np.zeros((24, 32), dtype=dtype)
      self.owner = weakref.ref(frame)
      return frame.__dlpack__()

  provider = Provider()
  graph = _push_graph(float_tensor=True)
  report = graph.validate(pn.ValidateOptions(), [provider])
  if dtype == np.float32:
    assert report.error_code == ""
    assert report.repro_note == "validate(input): preroll OK (PAUSED)."
  else:
    assert report.error_code == pn.ERROR_INPUT_SHAPE
  gc.collect()
  assert provider.owner() is None


if __name__ == "__main__":
  _exercise_source_callbacks()
