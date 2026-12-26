"""Tensor.cpu() returns a host tensor unchanged and copies a device tensor into host memory.

The pipeline guide says `Tensor::cpu()` "copies a device tensor into host memory and returns a
tensor that is already in host memory ... without copying". A host tensor that wraps a NumPy
array keeps that storage, and a write to the array shows through. A DSP or MLA tensor comes back
on the CPU in new storage with the same values, and the source stays on its device.

Needs no model package; the DSP and MLA tensors use the board's device memory.
"""
import numpy as np
import pytest

import pyneat as pn


def test_cpu_returns_a_host_tensor_without_copying():
  source = np.arange(12, dtype=np.float32).reshape(3, 4)
  tensor = pn.Tensor.from_numpy(source, copy=False, memory=pn.TensorMemory.CPU)
  host = tensor.cpu()
  assert host.device.type == pn.DeviceType.CPU
  assert host.storage is tensor.storage
  source[0, 0] = 123.0
  assert float(host.to_numpy(copy=False)[0, 0]) == 123.0


@pytest.mark.parametrize("memory,device", [
    (pn.TensorMemory.DSP, pn.DeviceType.DSP),
    (pn.TensorMemory.MLA, pn.DeviceType.MLA),
], ids=["dsp", "mla"])
def test_cpu_copies_a_device_tensor_into_host_memory(memory, device):
  source = np.arange(24, dtype=np.uint8).reshape(4, 6)
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  assert tensor.device.type == device
  host = tensor.cpu()
  assert host.device.type == pn.DeviceType.CPU
  assert host.storage is not tensor.storage
  np.testing.assert_array_equal(host.to_numpy(copy=True), source)
  assert tensor.device.type == device
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), source)
