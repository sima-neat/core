"""TensorConstraint.matches checks each field that is set and refuses a tensor that breaks one.

A HW uint8 GRAY8 tensor of shape (4, 6) in CPU memory is matched against constraints with one
field set at a time: rank, shape with -1 as a wildcard, dtypes, device, allowed_devices,
image_format and allow_composite. A device of the tensor's own type with another id does not
match device or allowed_devices. A tensor with one plane record is composite and does not
match allow_composite=False. A tensor without an image format does not match an image_format
constraint. Every shape here has the tensor's own rank.

Needs no model package; the tensors stay in CPU memory.
"""
import numpy as np

import pyneat as pn


def _device(device_type, device_id):
  device = pn.Device()
  device.type = device_type
  device.id = device_id
  return device


def _constraint(**fields):
  constraint = pn.TensorConstraint()
  for name, value in fields.items():
    setattr(constraint, name, value)
  return constraint


def _gray_tensor(image_format=None):
  return pn.Tensor.from_numpy(np.arange(24, dtype=np.uint8).reshape(4, 6), copy=True,
                              image_format=image_format, memory=pn.TensorMemory.CPU)


def test_tensor_constraint_checks_each_field():
  gray = _gray_tensor(pn.PixelFormat.GRAY8)
  assert gray.device.type == pn.DeviceType.CPU and not gray.is_composite()
  cpu = _device(pn.DeviceType.CPU, gray.device.id)
  dsp = _device(pn.DeviceType.DSP, gray.device.id)
  other_cpu = _device(pn.DeviceType.CPU, gray.device.id + 1)
  cases = [
      ({}, True),
      ({"rank": 2}, True),
      ({"rank": 3}, False),
      ({"shape": [4, 6]}, True),
      ({"shape": [-1, 6]}, True),
      ({"shape": [-1, -1]}, True),
      ({"shape": [5, -1]}, False),
      ({"shape": [-1, 7]}, False),
      ({"dtypes": [pn.TensorDType.UInt8]}, True),
      ({"dtypes": [pn.TensorDType.Float32, pn.TensorDType.UInt8]}, True),
      ({"dtypes": [pn.TensorDType.Float32, pn.TensorDType.Int8]}, False),
      ({"device": cpu}, True),
      ({"device": dsp}, False),
      ({"device": other_cpu}, False),
      ({"allowed_devices": [dsp, cpu]}, True),
      ({"allowed_devices": [dsp]}, False),
      ({"allowed_devices": [other_cpu]}, False),
      ({"image_format": pn.PixelFormat.GRAY8}, True),
      ({"image_format": pn.PixelFormat.RGB}, False),
      ({"allow_composite": False}, True),
  ]
  for fields, expected in cases:
    assert _constraint(**fields).matches(gray) is expected, fields

  composite = _gray_tensor(pn.PixelFormat.GRAY8)
  composite.planes = [pn.Plane()]
  assert composite.is_composite()
  assert _constraint().matches(composite)
  assert not _constraint(allow_composite=False).matches(composite)


def test_tensor_constraint_image_format_needs_an_image_tensor():
  plain = _gray_tensor()
  assert plain.semantic.image is None
  assert _constraint().matches(plain)
  assert not _constraint(image_format=pn.PixelFormat.GRAY8).matches(plain)
