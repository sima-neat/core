"""RankFilter bindings and a Graph run on the EV74.

The option and construction checks are build-time descriptions and run without a
runtime. The Graph test runs one grey frame through Input -> RankFilter -> Output on a
DevKit (set SIMA_GRAPH_PHASE3_PY_RUNTIME=1) and compares it with a NumPy reference;
the full numerical matrix is the C++ rank_filter_ev_test suite.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import pyneat


def _runtime_enabled():
  return os.environ.get("SIMA_GRAPH_PHASE3_PY_RUNTIME", "0") not in ("", "0", "false", "False", "no")


def _reference(image, mode, window):
  """Min, max or median of each window x window neighbourhood, edge pixels replicated."""
  r = window // 2
  padded = np.pad(image[..., 0], r, mode="edge")
  windows = np.lib.stride_tricks.sliding_window_view(padded, (window, window))
  windows = windows.reshape(*windows.shape[:2], window * window)
  if mode == pyneat.RankFilterMode.Min:
    out = windows.min(axis=-1)
  elif mode == pyneat.RankFilterMode.Max:
    out = windows.max(axis=-1)
  else:
    out = np.partition(windows, window * window // 2, axis=-1)[..., window * window // 2]
  return out.astype(np.uint8)[..., None]


def test_rank_filter_options_and_node():
  opt = pyneat.RankFilterOptions()
  assert (opt.mode, opt.window) == (pyneat.RankFilterMode.Median, 3)
  opt.mode = pyneat.RankFilterMode.Max
  opt.window = 7
  assert (opt.mode, opt.window) == (pyneat.RankFilterMode.Max, 7)
  node = pyneat.nodes.rank_filter(opt)
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "RankFilter"
  assert pyneat.nodes.rank_filter().kind() == "RankFilter"


@pytest.mark.parametrize("window", [0, 1, 2, 4, -3])
def test_rank_filter_rejects_invalid_window(window):
  opt = pyneat.RankFilterOptions()
  opt.window = window
  with pytest.raises(ValueError, match="window must be odd and at least 3"):
    pyneat.nodes.rank_filter(opt)


@pytest.mark.parametrize("mode,window", [
    (pyneat.RankFilterMode.Min, 3),
    (pyneat.RankFilterMode.Max, 7),
    (pyneat.RankFilterMode.Median, 5),
])
def test_rank_filter_graph_matches_reference(mode, window):
  if not _runtime_enabled():
    pytest.skip("set SIMA_GRAPH_PHASE3_PY_RUNTIME=1 to run RankFilter on the EV74")
  rng = np.random.default_rng(window)
  frame = rng.integers(0, 256, size=(90, 160, 1), dtype=np.uint8)

  input_options = pyneat.InputOptions()
  input_options.payload_type = pyneat.PayloadType.Tensor
  input_options.memory_policy = pyneat.InputMemoryPolicy.Ev74
  opt = pyneat.RankFilterOptions()
  opt.mode = mode
  opt.window = window
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input(input_options))
  graph.add(pyneat.nodes.rank_filter(opt))
  graph.add(pyneat.nodes.output())
  run = graph.build([frame])
  try:
    out = run.run([frame], 10000)
    assert len(out) == 1
    result = out[0].to_numpy(copy=True)
  finally:
    run.close()
  assert result.dtype == np.uint8
  assert result.shape == frame.shape
  np.testing.assert_array_equal(result, _reference(frame, mode, window))
