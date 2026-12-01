"""SimaRemap bindings.

Node factories are build-time descriptions: these check option round trips,
defaults, construction and structural validation without a runtime. Numerical
results are covered by the C++ sima_remap_ev_test and sima_remap_a65_test suites
on a DevKit.
"""

from __future__ import annotations

import pytest
import pyneat


def test_sima_remap_options_and_node():
  opt = pyneat.SimaRemapOptions()
  assert (opt.output_width, opt.output_height) == (0, 0)
  assert opt.interpolation == pyneat.SimaRemapInterpolation.Bilinear
  assert opt.border == pyneat.SimaRemapBorder.Constant
  assert list(opt.fill) == [0, 128, 128]
  assert opt.target == pyneat.SimaKernelTarget.EV74
  opt.output_width = 1280
  opt.output_height = 720
  opt.interpolation = pyneat.SimaRemapInterpolation.Nearest
  opt.border = pyneat.SimaRemapBorder.Replicate
  opt.fill = [16, 128, 128]
  opt.target = pyneat.SimaKernelTarget.A65
  assert (opt.output_width, opt.output_height, list(opt.fill)) == (1280, 720, [16, 128, 128])
  assert opt.interpolation == pyneat.SimaRemapInterpolation.Nearest
  assert opt.border == pyneat.SimaRemapBorder.Replicate
  assert opt.target == pyneat.SimaKernelTarget.A65
  node = pyneat.nodes.sima_remap(opt)
  assert isinstance(node, pyneat.Node)
  assert node.kind() == "SimaRemap"
  assert pyneat.nodes.sima_remap().kind() == "SimaRemap"


@pytest.mark.parametrize("width,height", [(-1, 0), (0, -720)])
def test_sima_remap_rejects_negative_output_size(width, height):
  opt = pyneat.SimaRemapOptions()
  opt.output_width = width
  opt.output_height = height
  with pytest.raises(ValueError, match="SimaRemap: output_width and output_height"):
    pyneat.nodes.sima_remap(opt)


def test_sima_remap_fill_is_three_bytes():
  opt = pyneat.SimaRemapOptions()
  with pytest.raises((TypeError, ValueError)):
    opt.fill = [0, 128, 256]
  with pytest.raises((TypeError, ValueError)):
    opt.fill = [0, 128]
