"""Tensor.from_numpy reads a memory placement string regardless of case, outer spaces and dashes.

" CPU " and "Cpu" place the copy on the CPU, "DSP" on the DSP and "sima-mla" in MLA memory, with
no deprecation warning. An unknown string such as
"gpu" raises ValueError "unsupported tensor memory placement: 'gpu'". The default placement is
the DSP. A CPU or MLA string that was ignored would therefore fail.

Needs no model package; the DSP and MLA copies use the board's device memory.
"""
import re
import warnings

import numpy as np
import pytest

import pyneat as pn


@pytest.mark.parametrize("memory,device", [
    (" CPU ", pn.DeviceType.CPU),
    ("Cpu", pn.DeviceType.CPU),
    ("DSP", pn.DeviceType.DSP),
    ("sima-mla", pn.DeviceType.MLA),
])
def test_tensor_memory_string_spellings(memory, device):
  data = np.arange(8, dtype=np.int32).reshape(2, 4)
  with warnings.catch_warnings():
    warnings.simplefilter("error", DeprecationWarning)
    tensor = pn.Tensor.from_numpy(data, copy=True, memory=memory)
  assert tensor.device.type == device
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), data)


def test_tensor_memory_string_unknown_is_refused():
  data = np.arange(8, dtype=np.int32).reshape(2, 4)
  message = "unsupported tensor memory placement: 'gpu'"
  with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
    pn.Tensor.from_numpy(data, copy=True, memory="gpu")
