"""FixedRemap bindings and a Graph run on the EV74.

The option and construction checks are build-time descriptions and run without a
runtime. The Graph test runs one frame and its fixed-point maps through
Input -> FixedRemap -> Output on a DevKit (set SIMA_GRAPH_PHASE3_PY_RUNTIME=1) and
compares it with a NumPy reference; the full numerical matrix is the C++
fixed_remap_ev_test suite.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import pyneat

_TENSOR_SET = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
               "storage=(string)tensorbuffer")


def _runtime_enabled():
  return os.environ.get("SIMA_GRAPH_PHASE3_PY_RUNTIME", "0") not in ("", "0", "false", "False", "no")


def _reference(image, map1, map2, nearest, replicate, border_value):
  """cv::remap with CV_16SC2 + CV_16UC1 maps: OpenCV's 15-bit bilinear weights or nearest."""
  height, width, channels = image.shape
  x = map1[..., 0].astype(np.int64)
  y = map1[..., 1].astype(np.int64)
  a = map2[..., 0].astype(np.int64) & 1023
  fx, fy = a & 31, a >> 5
  border = np.asarray(border_value[:channels], dtype=np.int64)

  def tap(tx, ty):
    if replicate:
      return image[np.clip(ty, 0, height - 1), np.clip(tx, 0, width - 1)].astype(np.int64)
    inside = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
    values = image[np.clip(ty, 0, height - 1), np.clip(tx, 0, width - 1)].astype(np.int64)
    return np.where(inside[..., None], values, border)

  if nearest:
    nx = (x + (fx >= 16)).astype(np.int16).astype(np.int64)
    ny = (y + (fy >= 16)).astype(np.int16).astype(np.int64)
    return tap(nx, ny).astype(np.uint8)
  weights = [32 * (32 - fx) * (32 - fy), 32 * fx * (32 - fy), 32 * (32 - fx) * fy, 32 * fx * fy]
  weights[0] = np.where(a == 0, 32767, weights[0])
  weights[3] = np.where(a == 0, 1, weights[3])
  total = 1 << 14
  for weight, (dx, dy) in zip(weights, ((0, 0), (1, 0), (0, 1), (1, 1))):
    total = total + weight[..., None] * tap(x + dx, y + dy)
  out = total >> 15
  if not replicate:
    outside = (x >= width) | (x < -1) | (y >= height) | (y < -1)
    out = np.where(outside[..., None], border, out)
  return out.astype(np.uint8)


def test_fixed_remap_options_and_node():
  opt = pyneat.FixedRemapOptions()
  assert opt.interpolation == pyneat.FixedRemapInterpolation.Bilinear
  assert opt.border == pyneat.FixedRemapBorder.Constant
  assert list(opt.border_value) == [0, 0, 0]
  opt.interpolation = pyneat.FixedRemapInterpolation.Nearest
  opt.border = pyneat.FixedRemapBorder.Replicate
  opt.border_value = [7, 128, 255]
  assert opt.interpolation == pyneat.FixedRemapInterpolation.Nearest
  assert opt.border == pyneat.FixedRemapBorder.Replicate
  assert list(opt.border_value) == [7, 128, 255]
  node = pyneat.nodes.fixed_remap(opt)
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "FixedRemap"
  assert pyneat.nodes.fixed_remap().kind() == "FixedRemap"


@pytest.mark.parametrize("nearest,replicate,channels", [
    (False, False, 1),
    (False, True, 3),
    (True, False, 3),
    (True, True, 1),
])
def test_fixed_remap_graph_matches_reference(nearest, replicate, channels):
  if not _runtime_enabled():
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run FixedRemap on the EV74")
  rng = np.random.default_rng(channels * 4 + nearest * 2 + replicate)
  image = rng.integers(0, 256, size=(90, 160, channels), dtype=np.uint8)
  map1 = np.stack([rng.integers(-3, 163, size=(60, 80)),
                   rng.integers(-3, 93, size=(60, 80))], axis=-1).astype(np.int16)
  map2 = rng.integers(0, 1 << 16, size=(60, 80, 1)).astype(np.uint16)

  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Tensor
  input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
  input_options.caps_override = _TENSOR_SET
  opt = pyneat.FixedRemapOptions()
  if nearest:
    opt.interpolation = pyneat.FixedRemapInterpolation.Nearest
  if replicate:
    opt.border = pyneat.FixedRemapBorder.Replicate
  opt.border_value = [17, 128, 250]
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(input_options))
  graph.add(pyneat.nodes.fixed_remap(opt))
  graph.add(pyneat.nodes.output())
  frame = [image, map1, map2]
  run = graph.build(frame)
  try:
    out = run.run(frame, 10000)
    assert len(out) == 1
    result = out[0].to_numpy(copy=True)
  finally:
    run.close()
  assert result.dtype == np.uint8
  assert result.shape == (60, 80, channels)
  np.testing.assert_array_equal(
      result, _reference(image, map1, map2, nearest, replicate, [17, 128, 250]))
