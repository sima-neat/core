"""Phase 1 ergonomics slice (S10): Pythonic Sample sequence protocol + Tensor.from_list."""

from __future__ import annotations

import numpy as np
import pytest

import pyneat


def test_sample_sequence_protocol():
  bundle = pyneat.Sample()
  # Empty sample: falsy and zero-length.
  assert len(bundle) == 0
  assert not bundle

  first = pyneat.Sample()
  first.payload_tag = "boxes"
  second = pyneat.Sample()
  second.payload_tag = "scores"
  bundle.append(first)
  bundle.append(second)

  assert len(bundle) == 2
  assert bool(bundle)
  assert bundle[0].payload_tag == "boxes"
  assert bundle[1].payload_tag == "scores"
  assert bundle[-1].payload_tag == "scores"  # negative indexing
  assert [child.payload_tag for child in bundle] == ["boxes", "scores"]  # __iter__

  single = pyneat.make_text_sample("metadata", "{}")
  assert len(single) == 1
  assert [item.port_name for item in single] == ["metadata"]
  assert single[0].port_name == "metadata"


def test_sample_getitem_is_bounds_checked():
  bundle = pyneat.Sample()
  bundle.append(pyneat.Sample())
  # Raw C++ operator[] returns *this for any index; the binding must raise instead.
  with pytest.raises(IndexError):
    _ = bundle[5]
  with pytest.raises(IndexError):
    _ = bundle[-5]


def test_sample_front_back_not_exposed():
  # Dropped in favor of s[0] / s[-1] (S10).
  assert not hasattr(pyneat.Sample, "front")
  assert not hasattr(pyneat.Sample, "back")
  assert not hasattr(pyneat.Sample, "reserve")


def _cpu_tensor(values):
  return pyneat.Tensor.from_list(values, memory=pyneat.TensorMemory.CPU)


def test_sample_tensor_read_is_independent_of_the_sample():
  sample = pyneat.Sample()
  sample.tensor = _cpu_tensor([1, 2, 3, 4, 5, 6])
  kept = sample.tensor

  sample.tensor = _cpu_tensor([7, 8, 9])
  assert kept.to_numpy().tolist() == [1, 2, 3, 4, 5, 6]

  kept.route.name = "boxes"
  assert sample.tensor.route.name == ""
  sample.tensor = kept  # assigning the field is what changes the sample
  assert sample.tensor.route.name == "boxes"

  sample.tensor = None
  assert sample.tensor is None
  assert kept.to_numpy().tolist() == [1, 2, 3, 4, 5, 6]
  assert kept.route.name == "boxes"


def test_sample_tensors_read_is_independent_of_the_sample():
  sample = pyneat.Sample()
  sample.tensors = [_cpu_tensor([1, 2, 3, 4, 5, 6])]
  kept = sample.tensors[0]

  # Checked first: a handle that aliased the stored tensor would dangle after the
  # reassignment below, and reading it could crash the interpreter.
  kept.route.name = "boxes"
  assert sample.tensors[0].route.name == ""

  sample.tensors = [_cpu_tensor([7, 8, 9])] * 32
  assert kept.route.name == "boxes"
  assert kept.to_numpy().tolist() == [1, 2, 3, 4, 5, 6]
  assert len(sample.tensors) == 32


def test_tensor_from_list_with_shape_and_dtype():
  tensor = pyneat.Tensor.from_list([1.0, 2.0, 3.0, 4.0], shape=(2, 2), dtype="float32")
  out = tensor.to_numpy()
  assert out.shape == (2, 2)
  assert out.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_tensor_from_list_infers_shape():
  out = pyneat.Tensor.from_list([1, 2, 3]).to_numpy()
  assert out.tolist() == [1, 2, 3]


def test_tensor_from_list_is_isolated_from_source():
  data = [1.0, 2.0, 3.0]
  tensor = pyneat.Tensor.from_list(data)
  data[0] = 99.0  # mutating the source list must not affect the tensor
  assert tensor.to_numpy().tolist() == [1.0, 2.0, 3.0]


def test_tensor_from_list_keeps_the_int32_limits():
  limits = [-(2**31), 2**31 - 1]
  tensor = pyneat.Tensor.from_list(limits, memory="cpu")
  assert tensor.dtype == pyneat.TensorDType.Int32
  assert tensor.to_numpy().tolist() == limits


@pytest.mark.parametrize(
    "data, refused",
    [
        ([2**31], "data[0] = 2147483648"),
        ([-(2**31) - 1], "data[0] = -2147483649"),
        ([1, 2**31, 3_000_000_000, -(2**40), 1733700000123456789], "data[1] = 2147483648"),
        ([2**63 - 1], "data[0] = 9223372036854775807"),
        ([-(2**63)], "data[0] = -9223372036854775808"),
        ([[1, 2], [3, 2**40]], "data[1][1] = 1099511627776"),
        ([True, 2**40], "data[1] = 1099511627776"),
        ([np.int64(2**40), 1], "data[0] = 1099511627776"),
        ([np.uint32(3_000_000_000), -1], "data[0] = 3000000000"),
        ([np.uint64(2**53 + 1), 1], "data[0] = 9007199254740993"),
        ([np.uint64(1), np.int64(2**32 + 1)], "data[1] = 4294967297"),
        ([np.uint64(1), -(2**31) - 1], "data[1] = -2147483649"),
        ([np.uint64(2**31), 0], "data[0] = 2147483648"),
        ([42, 2**64 - 59], "data[1] = 18446744073709551557"),  # NumPy infers float64
        ([[-1], [2**63 + 1]], "data[1][0] = 9223372036854775809"),
    ],
)
def test_tensor_from_list_refuses_integers_outside_int32(data, refused):
  with pytest.raises(ValueError) as error:
    pyneat.Tensor.from_list(data, memory="cpu")
  message = str(error.value)
  assert f"{refused} does not fit Int32 (-2147483648 to 2147483647)" in message
  assert 'pass dtype="float64" if every value is within +/-2**53' in message


def test_tensor_from_list_keeps_large_floats():
  tensor = pyneat.Tensor.from_list([1, 2.0**63], memory="cpu")
  assert tensor.dtype == pyneat.TensorDType.Float64
  assert tensor.to_numpy().tolist() == [1.0, 2.0**63]


def test_tensor_from_list_keeps_explicit_float64_for_mixed_integers():
  tensor = pyneat.Tensor.from_list([np.uint64(2**31), 1], dtype="float64", memory="cpu")
  assert tensor.dtype == pyneat.TensorDType.Float64
  assert tensor.to_numpy().tolist() == [2.0**31, 1.0]


def test_tensor_from_list_keeps_promoted_dtype_at_int32_minimum():
  data = [np.uint64(1), np.int64(-(2**31))]
  tensor = pyneat.Tensor.from_list(data, memory="cpu")
  assert tensor.dtype == pyneat.TensorDType.Float64
  assert tensor.to_numpy().tolist() == [1.0, -(2.0**31)]
