"""Graph.add_output_tensor gives a UInt8 tensor in the requested format and size.

OutputTensorOptions() has format RGB, dtype UInt8 and -1 for target_width, target_height and
target_fps, as in GraphOptions.h. add_output_tensor accepts only a UInt8 dtype and returns the
graph.

A BGR 16x12 output on an RGB 32x24 red test source pulls one UInt8 (12, 16, 3) frame in BGR order.

Needs no model package; uses GStreamer videotestsrc, videoconvert, videoscale and appsink.
"""
import numpy as np
import pytest

import pyneat as pn


def _red_source():
  graph = pn.Graph()
  graph.custom_with_role(
      "videotestsrc num-buffers=1 is-live=false pattern=red ! "
      "video/x-raw,format=RGB,width=32,height=24,framerate=30/1",
      pn.InputRole.Source,
  )
  return graph


def test_output_tensor_options_defaults():
  options = pn.OutputTensorOptions()
  assert options.format == pn.Format.RGB
  assert options.dtype == pn.TensorDType.UInt8
  assert (options.target_width, options.target_height, options.target_fps) == (-1, -1, -1)


@pytest.mark.parametrize("dtype", [pn.TensorDType.Float32, pn.TensorDType.Int8])
def test_add_output_tensor_refuses_a_dtype_other_than_uint8(dtype):
  graph = _red_source()
  before = graph.describe()
  options = pn.OutputTensorOptions()
  options.dtype = dtype
  with pytest.raises(RuntimeError, match="only UInt8 is supported"):
    graph.add_output_tensor(options)
  assert graph.describe() == before


def test_add_output_tensor_pulls_uint8_in_the_requested_format_and_size():
  graph = _red_source()
  options = pn.OutputTensorOptions()
  options.format = pn.Format.BGR
  options.target_width, options.target_height = 16, 12
  assert graph.add_output_tensor(options) is graph
  run = graph.build()
  try:
    tensors = run.pull_tensors(5000)
    assert len(tensors) == 1
    frame = tensors[0].to_numpy(copy=True)
  finally:
    run.close()
  assert frame.dtype == np.uint8
  assert frame.shape == (12, 16, 3)
  # A red RGB frame is (255, 0, 0); in BGR order the same pixel is (0, 0, 255).
  np.testing.assert_allclose(frame, np.broadcast_to([0, 0, 255], frame.shape), atol=2)
