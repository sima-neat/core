"""SimaBEVPool's published bev as NumPy and DLPack read it, on a DevKit (core#1297).

The bev is dense NHWC [1,nX,nY,nZ*C]. Every axis of the grid here has its own size, and the
expected values are computed in NumPy from the plan, so a transposed or restrided view fails.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import pyneat

CAMERAS, DEPTH_BINS, ROWS, COLUMNS, CHANNELS = 2, 2, 2, 3, 16
NX, NY, NZ = 3, 5, 2
BEV_SHAPE = (1, NX, NY, NZ * CHANNELS)
TIMEOUT_MS = 20000


def _require_runtime():
  if os.environ.get("SIMA_GRAPH_PHASE3_PY_RUNTIME", "0") in ("", "0", "false", "False", "no"):
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run SimaBEVPool on a DevKit")


def _cell_points():
  """The frustum points of each cell; a few cells hold several and many hold none."""
  points = [[] for _ in range(NX * NY * NZ)]
  for p in range(CAMERAS * DEPTH_BINS * ROWS * COLUMNS):
    points[p * p % len(points)].append(p)
  return points


def _v1_plan(cell_points):
  """A format-1 plan: a 64-byte header, cell_start[cells + 1], then the points of each cell."""
  counts = [len(points) for points in cell_points]
  words = np.zeros(16, dtype="<u4")
  words[:11] = [0x4C505642, 1, CAMERAS, DEPTH_BINS, ROWS, COLUMNS, NX, NY, NZ, sum(counts),
                max(counts)]
  starts = np.concatenate([[0], np.cumsum(counts)])
  points = [p for cell in cell_points for p in cell]
  return np.frombuffer(np.concatenate([words, starts, points]).astype("<u4").tobytes(),
                       dtype=np.uint8).copy()


def _expected(depth, context, cell_points, options):
  """The INT8 bev in NHWC order, from channels-last depth [N,fH,fW,D] and context [N,fH,fW,C]."""
  sums = np.zeros((NX, NY, NZ, CHANNELS), dtype=np.int32)
  for cell, points in enumerate(cell_points):
    x, y, z = np.unravel_index(cell, (NX, NY, NZ))
    for p in points:
      n, d, h, w = np.unravel_index(p, (CAMERAS, DEPTH_BINS, ROWS, COLUMNS))
      sums[x, y, z] += (int(depth[n, h, w, d]) - options.depth_zero_point) * (
          context[n, h, w].astype(np.int32) - options.context_zero_point)
  scaled = np.rint(sums.astype(np.float32) * np.float32(options.quantization.multiplier))
  codes = np.clip(scaled + options.quantization.zero_point, -128, 127).astype(np.int8)
  return codes.reshape(BEV_SHAPE)


@pytest.mark.parametrize("output_memory", ["Owned", "ZeroCopy"])
@pytest.mark.parametrize("target", ["CPU", "DSP"])
def test_bev_reads_as_dense_nhwc_through_numpy_and_dlpack(target, output_memory):
  _require_runtime()

  options = pyneat.SimaBEVPoolOptions()
  options.cells = [NX, NY, NZ]
  options.depth_zero_point = -128
  options.context_zero_point = -5
  options.quantization.multiplier = 0.0625
  options.quantization.zero_point = 3
  options.target = getattr(pyneat.SimaKernelTarget, target)

  depth = (np.arange(CAMERAS * ROWS * COLUMNS * DEPTH_BINS) * 37 % 256 - 128).astype(
      np.int8).reshape(CAMERAS, ROWS, COLUMNS, DEPTH_BINS)
  context = (np.arange(CAMERAS * ROWS * COLUMNS * CHANNELS) * 13 % 61 - 30).astype(
      np.int8).reshape(CAMERAS, ROWS, COLUMNS, CHANNELS)
  cell_points = _cell_points()
  expected = _expected(depth, context, cell_points, options)
  assert len(np.unique(expected)) > 16, "the fixture must tell the axes apart"

  memory = pyneat.TensorMemory.DSP if target == "DSP" else pyneat.TensorMemory.CPU
  inputs = [pyneat.Tensor.from_numpy(array, copy=True, memory=memory)
            for array in (depth, context, _v1_plan(cell_points))]

  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Tensor
  input_options.caps_override = ("application/vnd.simaai.tensor, "
                                 "representation=(string)tensor-set, "
                                 "storage=(string)tensorbuffer")
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(input_options))
  graph.add(pyneat.nodes.sima_bev_pool(options))
  graph.add(pyneat.nodes.output())

  run_options = pyneat.RunOptions()
  run_options.output_memory = getattr(pyneat.OutputMemory, output_memory)
  run = graph.build(inputs, run_options)
  try:
    assert run.push(inputs)
    outputs = run.pull_tensors(TIMEOUT_MS)
    assert len(outputs) == 1
    bev = outputs[0]

    strides = (NX * NY * NZ * CHANNELS, NY * NZ * CHANNELS, NZ * CHANNELS, 1)
    assert bev.dtype == pyneat.TensorDType.Int8
    assert tuple(bev.shape) == BEV_SHAPE
    assert tuple(bev.strides_bytes) == strides
    assert bev.layout == pyneat.TensorLayout.HWC
    assert bev.is_dense() and bev.is_contiguous()
    storage = {"Owned": pyneat.StorageKind.CpuOwned, "ZeroCopy": pyneat.StorageKind.GstSample}
    assert bev.storage.kind == storage[output_memory]

    for name, view in (("to_numpy", bev.to_numpy()), ("from_dlpack", np.from_dlpack(bev))):
      assert view.dtype == np.int8, name
      assert view.shape == BEV_SHAPE, name
      assert view.strides == strides, name
      assert view.flags.c_contiguous, name
      np.testing.assert_array_equal(view, expected, err_msg=name)

    # DLPack carries the shape, strides and values; the layout tag is the importer's to set.
    imported = pyneat.Tensor.from_dlpack(bev, copy=True, memory=pyneat.TensorMemory.CPU)
    assert tuple(imported.shape) == BEV_SHAPE
    assert tuple(imported.strides_bytes) == strides
    np.testing.assert_array_equal(imported.to_numpy(), expected)
  finally:
    run.close()
