"""Lut bindings and a Graph run on the EV74.

The construction check is a build-time description and runs without a runtime. The
Graph test runs frames, each with its own table, through Input -> Lut -> Output on a
DevKit (set SIMA_GRAPH_PHASE3_PY_RUNTIME=1) and compares them with NumPy indexing;
the full numerical matrix is the C++ lut_ev_test suite.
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


def test_lut_node():
  node = pyneat.nodes.lut()
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "Lut"


@pytest.mark.parametrize("shape", [(90, 160, 1), (72, 128, 3)])
def test_lut_graph_maps_each_frame_through_its_table(shape):
  if not _runtime_enabled():
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run Lut on the EV74")
  rng = np.random.default_rng(shape[-1])
  frames = [rng.integers(0, 256, size=shape, dtype=np.uint8) for _ in range(3)]
  tables = [rng.integers(0, 256, size=(256,), dtype=np.uint8) for _ in range(3)]

  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Tensor
  input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
  input_options.caps_override = _TENSOR_SET
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(input_options))
  graph.add(pyneat.nodes.lut())
  graph.add(pyneat.nodes.output())
  run = graph.build([frames[0], tables[0]])
  try:
    for frame, table in zip(frames, tables):
      out = run.run([frame, table], 10000)
      assert len(out) == 1
      result = out[0].to_numpy(copy=True)
      assert result.dtype == np.uint8
      np.testing.assert_array_equal(result, table[frame])
  finally:
    run.close()
