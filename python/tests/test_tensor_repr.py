"""Tensor repr wraps debug_string, and debug_string names each enum member as pyneat does.

repr() and str() of a Tensor give "Tensor(<debug_string()>)". Every TensorDType, TensorLayout
and DeviceType member, set on a Tensor, appears in debug_string() under its pyneat enum name.

Needs no fixtures; the tensors hold no data.
"""
import re

import pytest

import pyneat as pn


def _name(tensor, key):
  return re.search(rf"\b{key}=(\w+)", tensor.debug_string()).group(1)


def test_repr_wraps_debug_string():
  tensor = pn.Tensor()
  assert repr(tensor) == f"Tensor({tensor.debug_string()})"
  assert str(tensor) == repr(tensor)


# Every member, as a member missing from the C++ name table prints "Unknown" and fails here.
@pytest.mark.parametrize("dtype", list(pn.TensorDType), ids=lambda member: member.name)
def test_dtype_is_named_as_the_enum_member(dtype):
  tensor = pn.Tensor()
  tensor.dtype = dtype
  assert _name(tensor, "dtype") == dtype.name


@pytest.mark.parametrize("layout", list(pn.TensorLayout), ids=lambda member: member.name)
def test_layout_is_named_as_the_enum_member(layout):
  tensor = pn.Tensor()
  tensor.layout = layout
  assert _name(tensor, "layout") == layout.name


@pytest.mark.parametrize("device_type", list(pn.DeviceType), ids=lambda member: member.name)
def test_device_type_is_named_as_the_enum_member(device_type):
  device = pn.Device()
  device.type = device_type
  tensor = pn.Tensor()
  tensor.device = device
  assert re.search(r"\bdevice=(\w+):", tensor.debug_string()).group(1) == device_type.name
