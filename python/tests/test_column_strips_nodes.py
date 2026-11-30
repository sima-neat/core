"""ColumnStrips and ColumnUnstrips bindings and a Graph run on the EV74.

The option and construction checks are build-time descriptions and run without a
runtime. The Graph tests run frames through Input -> ColumnStrips (-> ColumnUnstrips)
-> Output on a DevKit (set SIMA_GRAPH_PHASE3_PY_RUNTIME=1) and compare them with a
NumPy reference; the full numerical matrix is the C++ column_strips_ev_test suite.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import pyneat


def _runtime_enabled():
  return os.environ.get("SIMA_GRAPH_PHASE3_PY_RUNTIME", "0") not in ("", "0", "false", "False", "no")


def _strips_reference(frame, strips, halo, zero_point):
  """INT8 strips with multiplier 1: reflect-101 padding, n strips of W/n + 2r columns."""
  padded = np.pad(frame[..., 0], halo, mode="reflect").astype(np.int16)
  width = frame.shape[1] // strips
  columns = [padded[:, c * width:c * width + width + 2 * halo] for c in range(strips)]
  return np.clip(np.stack(columns, axis=-1) + zero_point, -128, 127).astype(np.int8)


def _zero_point(value):
  q = pyneat.SimaKernelQuantization()
  q.zero_point = value
  return q


def _run(nodes, frame):
  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Tensor
  input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(input_options))
  for node in nodes:
    graph.add(node)
  graph.add(pyneat.nodes.output())
  run = graph.build([frame])
  try:
    out = run.run([frame], 10000)
    assert len(out) == 1
    return out[0].to_numpy(copy=True)
  finally:
    run.close()


def test_column_strips_options_and_node():
  opt = pyneat.ColumnStripsOptions()
  assert (opt.strips, opt.halo, opt.output_dtype) == (16, 0, pyneat.TensorDType.Int8)
  assert opt.quantization.multiplier == 1.0
  opt.strips = 64
  opt.halo = 8
  q = pyneat.SimaKernelQuantization()
  q.multiplier = 0.5
  q.zero_point = -128
  opt.quantization = q
  opt.output_dtype = pyneat.TensorDType.BFloat16
  assert (opt.strips, opt.halo, opt.quantization.zero_point) == (64, 8, -128)
  node = pyneat.nodes.column_strips(opt)
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "ColumnStrips"
  assert pyneat.nodes.column_strips().kind() == "ColumnStrips"


def test_column_unstrips_options_and_node():
  opt = pyneat.ColumnUnstripsOptions()
  assert (opt.scale, opt.zero_point, opt.output_dtype) == (1.0, 0, pyneat.TensorDType.UInt8)
  opt.scale = 0.25
  opt.zero_point = -3
  opt.output_dtype = pyneat.TensorDType.Float32
  assert (opt.scale, opt.zero_point, opt.output_dtype) == (0.25, -3, pyneat.TensorDType.Float32)
  assert pyneat.nodes.column_unstrips(opt).kind() == "ColumnUnstrips"
  assert pyneat.nodes.column_unstrips().kind() == "ColumnUnstrips"


@pytest.mark.parametrize("field,value,message", [
    ("strips", 0, "strips must be at least 1"),
    ("halo", -1, "halo must not be negative"),
    ("output_dtype", pyneat.TensorDType.Float32, "output_dtype must be Int8 or BFloat16"),
])
def test_column_strips_rejects_invalid_options(field, value, message):
  opt = pyneat.ColumnStripsOptions()
  setattr(opt, field, value)
  with pytest.raises(ValueError, match=message):
    pyneat.nodes.column_strips(opt)


def test_column_unstrips_rejects_invalid_output_dtype():
  opt = pyneat.ColumnUnstripsOptions()
  opt.output_dtype = pyneat.TensorDType.Int8
  with pytest.raises(ValueError, match="output_dtype must be UInt8 or Float32"):
    pyneat.nodes.column_unstrips(opt)


@pytest.mark.parametrize("strips,halo", [(16, 0), (16, 3), (64, 8)])
def test_column_strips_graph_matches_reference(strips, halo):
  if not _runtime_enabled():
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run ColumnStrips on the EV74")
  rng = np.random.default_rng(strips + halo)
  frame = rng.integers(0, 256, size=(90, 192, 1), dtype=np.uint8)
  opt = pyneat.ColumnStripsOptions()
  opt.strips = strips
  opt.halo = halo
  opt.quantization = _zero_point(-128)
  result = _run([pyneat.nodes.column_strips(opt)], frame)
  assert result.dtype == np.int8
  np.testing.assert_array_equal(result, _strips_reference(frame, strips, halo, -128))


def test_column_strips_round_trip():
  if not _runtime_enabled():
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run ColumnStrips on the EV74")
  frame = np.random.default_rng(7).integers(0, 256, size=(72, 256, 1), dtype=np.uint8)
  strips = pyneat.ColumnStripsOptions()
  strips.quantization = _zero_point(-128)
  unstrips = pyneat.ColumnUnstripsOptions()
  unstrips.zero_point = -128
  result = _run([pyneat.nodes.column_strips(strips), pyneat.nodes.column_unstrips(unstrips)], frame)
  assert result.dtype == np.uint8
  np.testing.assert_array_equal(result, frame)
