"""Tensor geometry helpers read height, width, channels, format tag, composite and axis tags.

height() is shape[0] and width() is shape[1] for rank-2 and rank-3 tensors, both are shape[0]
for a rank-1 tensor and both are -1 for a tensor with no shape. channels() is shape[2] for an
HWC tensor and -1 for the same array with an unknown layout. On a HW tensor it falls back to
the image format tag: 3 for RGB and BGR, 1 for GRAY8, 2 for YUYV and -1 for NV12, I420, NV16,
UNKNOWN or no tag. image_format(), is_nv12() and is_i420() read the same tag. A stacked NV12
import is composite and not dense and reports the frame's height and width; a HW tensor and a
tensor with no shape are dense and not composite. has_axis_semantics() is false until axis
tags are set, and axis_semantics_match_shape() is true for no tags or one tag per axis and
false for fewer or more.

Needs no model package; the tensors stay in CPU memory.
"""
import numpy as np
import pytest

import pyneat as pn
from test_tensor_interop import _NV12_HEIGHT, _NV12_WIDTH, _stacked_nv12

HEIGHT, WIDTH, DEPTH = 4, 6, 3
NOT_KNOWN = -1


def _tensor(shape, layout=None):
  return pn.Tensor.from_numpy(np.zeros(shape, np.uint8), copy=True, layout=layout,
                              memory=pn.TensorMemory.CPU)


def _tag(tensor, image_format):
  spec = pn.ImageSpec()
  spec.format = image_format
  semantic = tensor.semantic
  semantic.image = spec
  tensor.semantic = semantic


@pytest.mark.parametrize("depth", [1, 3, 4])
def test_hwc_tensor_takes_channels_from_its_last_axis(depth):
  hwc = _tensor((HEIGHT, WIDTH, depth), pn.TensorLayout.HWC)
  assert hwc.layout == pn.TensorLayout.HWC
  assert (hwc.height(), hwc.width(), hwc.channels()) == (HEIGHT, WIDTH, depth)
  unknown_layout = _tensor((HEIGHT, WIDTH, depth), pn.TensorLayout.Unknown)
  assert unknown_layout.layout == pn.TensorLayout.Unknown
  assert (unknown_layout.height(), unknown_layout.width(), unknown_layout.channels()) == (
      HEIGHT, WIDTH, NOT_KNOWN)


@pytest.mark.parametrize("image_format,channels", [
    (None, NOT_KNOWN),
    (pn.PixelFormat.RGB, 3),
    (pn.PixelFormat.BGR, 3),
    (pn.PixelFormat.GRAY8, 1),
    (pn.PixelFormat.YUYV, 2),
    (pn.PixelFormat.NV12, NOT_KNOWN),
    (pn.PixelFormat.I420, NOT_KNOWN),
    (pn.PixelFormat.NV16, NOT_KNOWN),
    (pn.PixelFormat.UNKNOWN, NOT_KNOWN),
])
def test_hw_tensor_takes_channels_from_its_format_tag(image_format, channels):
  # The tag is set by hand: the getters only read it, while import has its own rules per format.
  tensor = _tensor((HEIGHT, WIDTH), pn.TensorLayout.HW)
  if image_format is not None:
    _tag(tensor, image_format)
  assert (tensor.height(), tensor.width(), tensor.channels()) == (HEIGHT, WIDTH, channels)
  assert tensor.image_format() == image_format
  assert tensor.is_nv12() == (image_format == pn.PixelFormat.NV12)
  assert tensor.is_i420() == (image_format == pn.PixelFormat.I420)
  assert tensor.is_dense() and not tensor.is_composite()


def test_stacked_nv12_import_is_composite_with_frame_geometry():
  tensor = pn.Tensor.from_numpy(_stacked_nv12(), copy=True, image_format=pn.PixelFormat.NV12,
                                memory=pn.TensorMemory.CPU)
  assert tensor.is_composite() and not tensor.is_dense()
  assert tensor.is_nv12() and not tensor.is_i420()
  assert tensor.image_format() == pn.PixelFormat.NV12
  assert (tensor.height(), tensor.width(), tensor.channels()) == (
      _NV12_HEIGHT, _NV12_WIDTH, NOT_KNOWN)


def test_rank1_uses_its_length_and_shapeless_reports_not_known():
  line = _tensor((WIDTH,))
  assert (line.height(), line.width(), line.channels()) == (WIDTH, WIDTH, NOT_KNOWN)
  empty = pn.Tensor()
  assert list(empty.shape) == []
  assert (empty.height(), empty.width(), empty.channels()) == (NOT_KNOWN,) * 3
  assert empty.image_format() is None
  assert not empty.is_nv12() and not empty.is_i420()
  assert empty.is_dense() and not empty.is_composite()
  assert not empty.has_axis_semantics() and empty.axis_semantics_match_shape()


@pytest.mark.parametrize("axes,matches", [
    ((), True),
    (("H", "W", "C"), True),
    (("H", "W"), False),
    (("N", "H", "W", "C"), False),
], ids=["none", "one-per-axis", "fewer", "more"])
def test_axis_semantics_match_shape_needs_one_tag_per_axis(axes, matches):
  tensor = _tensor((HEIGHT, WIDTH, DEPTH), pn.TensorLayout.HWC)
  assert not tensor.has_axis_semantics() and tensor.axis_semantics_match_shape()
  tensor.axis_semantics = [getattr(pn.TensorAxisSemantic, axis) for axis in axes]
  assert tensor.has_axis_semantics() == bool(axes)
  assert tensor.axis_semantics_match_shape() == matches
