"""Tensor.is_contiguous and Tensor.contiguous follow the layout of a NumPy array imported in place.

A C-contiguous array imported with copy=False reports is_contiguous() True, and contiguous() is a
no-op: the result still reads the array's memory. A view with padded rows, a column step or a
transpose reports False, and contiguous() returns a copy with compact row-major strides that holds
the view's values after the array changes.

Needs no fixtures; every tensor is in CPU memory.
"""
import numpy as np
import pytest

import pyneat as pn

DTYPE = np.float32
SOURCE_SHAPE = (4, 6)
CPU = pn.TensorMemory.CPU
CHANGED = -1


def _source():
  return np.arange(np.prod(SOURCE_SHAPE), dtype=DTYPE).reshape(SOURCE_SHAPE)


def test_contiguous_array_is_returned_as_is():
  source = _source()
  tensor = pn.Tensor.from_numpy(source, copy=False, memory=CPU)
  assert tensor.is_contiguous()
  result = tensor.contiguous()
  # A no-op keeps the imported memory. A later write to the array shows through.
  source[0, 0] = CHANGED
  assert result.to_numpy(copy=False)[0, 0] == CHANGED


@pytest.mark.parametrize("make_view", [
    lambda array: array[:, :-1],
    lambda array: array[:, ::2],
    lambda array: array.T,
], ids=["padded_rows", "column_step", "transpose"])
def test_strided_view_is_copied_to_compact_strides(make_view):
  source = _source()
  view = make_view(source)
  expected = view.copy()
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=CPU)
  assert not tensor.is_contiguous()
  result = tensor.contiguous()
  assert result.is_contiguous()
  assert result.shape == list(view.shape)
  # The header lets strides stay empty for a compact tensor; NumPy judges the exported layout.
  assert result.to_numpy(copy=False).flags.c_contiguous
  source.fill(CHANGED)
  np.testing.assert_array_equal(result.to_numpy(copy=True), expected)
