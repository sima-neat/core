"""Text tensors and text samples give back their string and name each payload they refuse.

Tensor.from_text gives a CPU UInt8 tensor of shape [num_bytes], strides [1], layout Unknown and
utf-8 encoding, and to_text returns the same string, also for "" and multi-byte UTF-8. A tensor
that is not text, or a text tensor with one wrong field (dtype, encoding, planes, shape or layout),
raises RuntimeError "Tensor::to_text: ..." naming that field. Sample.to_text reads a Tensor
sample, a TensorSet of one tensor, and a Bundle field with port or stream label "text", else the
first field. It names a Tensor sample with no tensor, a TensorSet of two tensors, and a sample
with nothing to read.

Needs no fixtures; every tensor is in CPU memory.
"""
import re

import pytest

import pyneat as pn


def _exactly(message):
  return f"^{re.escape(message)}$"


def _semantic(encoding=None):
  semantic = pn.Semantic()
  if encoding is not None:
    spec = pn.TextSpec()
    spec.encoding = encoding
    semantic.text = spec
  return semantic


@pytest.mark.parametrize("text", ["", "neat", "na\u00efve \u65e5\u672c\u8a9e"],
                         ids=["empty", "ascii", "utf8"])
def test_text_tensor_round_trip(text):
  tensor = pn.Tensor.from_text(text)
  assert tensor.dtype == pn.TensorDType.UInt8
  assert tensor.layout == pn.TensorLayout.Unknown
  assert list(tensor.shape) == [len(text.encode("utf-8"))]
  assert list(tensor.strides_bytes) == [1]
  assert tensor.device.type == pn.DeviceType.CPU
  assert tensor.semantic.text.encoding == "utf-8"
  assert tensor.read_only is False
  assert tensor.to_text() == text


@pytest.mark.parametrize("field,value,reason", [
    ("semantic", _semantic(), "tensor is not marked as text"),
    ("dtype", pn.TensorDType.Int8, "text tensor must use UInt8 dtype"),
    ("semantic", _semantic("latin-1"), "text tensor encoding must be utf-8"),
    ("planes", [pn.Plane()], "text tensor must be dense"),
    ("shape", [1, 3], "text tensor must have shape [num_bytes]"),
    ("layout", pn.TensorLayout.HWC, "text tensor layout must be Unknown"),
], ids=["not-text", "dtype", "encoding", "planes", "shape", "layout"])
def test_to_text_names_the_wrong_field(field, value, reason):
  tensor = pn.Tensor.from_text("abc")
  setattr(tensor, field, value)
  with pytest.raises(RuntimeError, match=_exactly(f"Tensor::to_text: {reason}")):
    tensor.to_text()


def test_sample_to_text_reads_each_sample_kind():
  single = pn.Sample()
  single.kind = pn.SampleKind.Tensor
  single.tensor = pn.Tensor.from_text("one")
  assert single.to_text() == "one"
  assert pn.make_text_sample("p", "set").to_text() == "set"

  first = pn.make_text_sample("a", "A")
  by_port = pn.make_text_sample("text", "T")
  by_port.stream_label = "t"
  labelled = pn.make_text_sample("b", "B")
  labelled.stream_label = "text"
  bundle = pn.Sample()
  bundle.kind = pn.SampleKind.Bundle
  bundle.fields = [first, by_port]
  assert bundle.to_text() == "T"
  bundle.fields = [first, labelled]
  assert bundle.to_text() == "B"
  bundle.fields = [first, pn.make_text_sample("b", "B")]
  assert bundle.to_text() == "A"


def test_sample_to_text_names_what_it_cannot_read():
  no_tensor = pn.Sample()
  no_tensor.kind = pn.SampleKind.Tensor
  two_tensors = pn.Sample()
  two_tensors.kind = pn.SampleKind.TensorSet
  two_tensors.tensors = [pn.Tensor.from_text("a"), pn.Tensor.from_text("b")]
  empty_bundle = pn.Sample()
  empty_bundle.kind = pn.SampleKind.Bundle
  cases = [
      (no_tensor, "Tensor sample has no tensor payload"),
      (two_tensors, "TensorSet sample must contain exactly one tensor"),
      (empty_bundle, "sample is not a text tensor"),
      (pn.Sample(), "sample is not a text tensor"),
  ]
  for sample, reason in cases:
    with pytest.raises(RuntimeError, match=_exactly(f"Sample.to_text: {reason}")):
      sample.to_text()
