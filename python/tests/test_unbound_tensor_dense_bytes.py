"""A default Tensor has no storage: it reports no dense bytes and refuses a tight copy or a clone.

Tensor() has storage None and dense_bytes_tight() 0, and copy_dense_bytes_tight() and clone()
raise RuntimeError with their exact messages. A bound tensor whose shape is set to [0, 256] also
reports 0, but its tight copy is b"".

Needs no fixtures; every tensor is in CPU memory.
"""
import numpy as np
import pytest

import pyneat as pn
from test_metadata_sender_refusals import _exactly

UNKNOWN_DENSE_SIZE = "copy_dense_bytes_tight: unknown dense size"
MISSING_STORAGE = "Tensor::clone: missing source storage"
ZERO_EXTENT = [0, 256]


def test_unbound_tensor_reports_no_dense_bytes_and_refuses_copies():
  tensor = pn.Tensor()
  assert tensor.storage is None
  assert tensor.dense_bytes_tight() == 0
  with pytest.raises(RuntimeError, match=_exactly(UNKNOWN_DENSE_SIZE)):
    tensor.copy_dense_bytes_tight()
  with pytest.raises(RuntimeError, match=_exactly(MISSING_STORAGE)):
    tensor.clone()


def test_bound_zero_extent_tensor_copies_to_no_bytes():
  # The DLPack import refuses a zero dimension; the shape is set after a bound import instead.
  tensor = pn.Tensor.from_numpy(np.zeros((1, ZERO_EXTENT[1]), dtype=np.float32), copy=True,
                                memory=pn.TensorMemory.CPU)
  tensor.shape = ZERO_EXTENT
  assert tensor.storage is not None
  assert tensor.dense_bytes_tight() == 0
  assert bytes(tensor.copy_dense_bytes_tight()) == b""
