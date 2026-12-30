"""Tensor.from_numpy keeps the dtype of a rank-1 array and refuses a dtype it cannot map.

uint8, uint16, int8, int16, int32, float32 and float64 arrays become UInt8, UInt16, Int8, Int16,
Int32, Float32 and Float64 tensors, and to_numpy gives back the same dtype and values. int64,
uint32, uint64 and float16 arrays raise RuntimeError "unsupported DLPack dtype": unlike
Tensor.from_list, from_numpy does not narrow int64 to Int32. Rank-1 arrays keep layout inference
out of the check.

Needs no model package; the tensors stay in CPU memory.
"""
import re

import numpy as np
import pytest

import pyneat as pn


def _extremes(dtype):
  # The type's own limits show the values were not narrowed on the way in or out.
  if np.issubdtype(dtype, np.integer):
    info = np.iinfo(dtype)
    return np.array([info.min, 0, 1, info.max], dtype=dtype)
  info = np.finfo(dtype)
  return np.array([-info.max, -0.5, 0.0, info.max], dtype=dtype)


@pytest.mark.parametrize("dtype,expected", [
    (np.uint8, pn.TensorDType.UInt8),
    (np.uint16, pn.TensorDType.UInt16),
    (np.int8, pn.TensorDType.Int8),
    (np.int16, pn.TensorDType.Int16),
    (np.int32, pn.TensorDType.Int32),
    (np.float32, pn.TensorDType.Float32),
    (np.float64, pn.TensorDType.Float64),
])
def test_tensor_from_numpy_keeps_supported_dtype(dtype, expected):
  source = _extremes(dtype)
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=pn.TensorMemory.CPU)
  assert tensor.dtype == expected
  assert f"Tensor{{dtype={expected.name} device=" in tensor.debug_string()
  out = tensor.to_numpy(copy=True)
  assert out.dtype == dtype
  np.testing.assert_array_equal(out, source)


@pytest.mark.parametrize("dtype", [np.int64, np.uint32, np.uint64, np.float16])
def test_tensor_from_numpy_refuses_unmapped_dtype(dtype):
  message = "unsupported DLPack dtype"
  with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
    pn.Tensor.from_numpy(np.zeros(4, dtype=dtype), copy=True, memory=pn.TensorMemory.CPU)
