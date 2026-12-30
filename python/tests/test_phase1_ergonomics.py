"""Phase 1 ergonomics slice (S10): Pythonic Sample sequence protocol + Tensor.from_list."""

from __future__ import annotations

import gc
import subprocess
import sys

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


def _bundle(count=2):
  bundle = pyneat.Sample()
  for index in range(count):
    field = pyneat.make_text_sample(f"in{index}", "{}")
    field.frame_id = index
    bundle.append(field)
  return bundle


_FIELD_READS = {
    "index": lambda bundle: bundle[0],
    "fields": lambda bundle: bundle.fields[0],
    "iteration": lambda bundle: next(iter(bundle)),
}


@pytest.mark.parametrize("read", _FIELD_READS.values(), ids=_FIELD_READS.keys())
def test_bundle_field_read_is_independent_of_the_bundle(read):
  bundle = _bundle()
  kept = read(bundle)

  # Checked first: a handle that aliased the stored field would dangle after the
  # appends below, and using it could crash the interpreter.
  kept.frame_id = 42
  assert bundle[0].frame_id == 0

  for index in range(64):
    bundle.append(pyneat.make_text_sample(f"more{index}", "{}"))
  assert (kept.frame_id, kept.port_name) == (42, "in0")
  kept.port_name = "x" * 5000
  assert bundle[1].port_name == "in1"

  bundle.fields = []
  assert (kept.frame_id, len(kept.port_name)) == (42, 5000)


def test_bundle_changes_only_when_a_field_is_assigned():
  bundle = pyneat.Sample()
  bundle.append(_bundle())
  bundle.append(pyneat.make_text_sample("meta", "{}"))
  child = pyneat.make_text_sample("child", "{}")

  bundle[1].frame_id = 7
  bundle.fields[1].port_name = "renamed"
  bundle[1].attributes["key"] = "value"
  bundle[1].tensors = []
  bundle[0].append(child)
  bundle[0][0].frame_id = 7
  assert (bundle[1].frame_id, bundle[1].port_name) == (-1, "meta")
  assert "key" not in bundle[1].attributes
  assert len(bundle[1].tensors) == 1
  assert len(bundle[0]) == 2
  assert bundle[0][0].frame_id == 0

  fields = bundle.fields
  fields[1].frame_id = 7
  fields[1].attributes["key"] = "value"
  fields[0].append(child)
  bundle.fields = fields
  assert bundle[1].frame_id == 7
  assert bundle[1].attributes["key"] == "value"
  assert [field.port_name for field in bundle[0]] == ["in0", "in1", "child"]


@pytest.mark.parametrize("read", _FIELD_READS.values(), ids=_FIELD_READS.keys())
def test_bundle_field_read_shares_tensor_storage(read):
  array = np.arange(12, dtype=np.float32)
  tensor = pyneat.Tensor.from_numpy(array, copy=False, memory=pyneat.TensorMemory.CPU)
  bundle = pyneat.Sample()
  bundle.append(pyneat.make_tensor_sample("in0", tensor))

  kept = read(bundle)
  assert kept.tensors[0].storage is tensor.storage
  array[0] = 123.0
  expected = array.copy()

  del array, tensor, bundle
  gc.collect()
  assert kept.tensors[0].to_numpy(copy=False).tolist() == expected.tolist()


def test_non_bundle_index_is_the_sample_itself():
  single = pyneat.make_text_sample("metadata", "{}")
  assert single[0] is single
  assert single[-1] is single
  single[0].frame_id = 5
  assert single.frame_id == 5

  copies = list(single)
  assert len(copies) == 1 and copies[0] is not single
  assert list(pyneat.Sample()) == []


def test_bundle_loop_runs_over_the_fields_it_started_with():
  bundle = _bundle(3)
  seen = []
  for field in bundle:
    seen.append(field.port_name)
    assert len(seen) <= 3
    bundle.append(field)
  assert seen == ["in0", "in1", "in2"]
  assert len(bundle) == 6

  loop = iter(_bundle(2))
  gc.collect()
  assert [field.port_name for field in loop] == ["in0", "in1"]
  assert next(loop, None) is None


_SHRINKING_BUNDLE_LOOP = """
import pyneat

bundle = pyneat.Sample()
for name in ("in0", "in1", "in2"):
  bundle.append(pyneat.make_text_sample(name, "{}"))
loop = iter(bundle)
seen = [next(loop).port_name]
bundle.fields = []
seen += [field.port_name for field in loop]
print(seen)
"""


def test_bundle_loop_is_not_changed_by_assigning_fields():
  # Child interpreter: a binding that reads the Bundle at each step reads freed memory here.
  result = subprocess.run([sys.executable, "-c", _SHRINKING_BUNDLE_LOOP], check=False,
                          capture_output=True, text=True, timeout=60)
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip() == "['in0', 'in1', 'in2']"


def test_bundle_item_assignment_replaces_one_field():
  bundle = _bundle()
  field = bundle[0]
  field.frame_id = 7
  field.port_name = "edited"
  bundle[0] = field
  assert (bundle[0].frame_id, bundle[0].port_name, len(bundle)) == (7, "edited", 2)

  field.frame_id = 8
  assert bundle[0].frame_id == 7
  bundle[-1] = pyneat.make_text_sample("last", "{}")
  assert bundle[1].port_name == "last"

  nested = pyneat.Sample()
  nested.append(_bundle())
  inner = nested[0]
  inner.append(pyneat.make_text_sample("child", "{}"))
  nested[0] = inner
  assert len(nested[0]) == 3

  for index in (2, -3):
    with pytest.raises(IndexError, match="^Sample index out of range$"):
      _ = bundle[index]
    with pytest.raises(IndexError, match="^Sample index out of range$"):
      bundle[index] = field
  with pytest.raises(TypeError, match="Bundle"):
    pyneat.make_text_sample("metadata", "{}")[0] = field
  with pytest.raises(TypeError):
    bundle[0] = None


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
