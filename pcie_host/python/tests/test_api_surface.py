import os
import pathlib
import types

import numpy as np
import pytest

import pyneatpcie as pcie


def test_genai_surface_without_hardware():
  from pyneatpcie import genai

  assert genai is pcie.genai
  assert genai.GenAIModel is not None
  request = genai.GenerationRequest()
  request.prompt = "Hello"
  assert request.prompt == "Hello"


@pytest.mark.parametrize("owner,field,value,other", [
    (pcie.genai.ChatMessage, "tool_call_id", "call-1", "call-2"),
    (pcie.genai.ChatMessage, "name", "lookup", "search"),
    (pcie.genai.GenerationRequest, "prompt", "Hello", "Goodbye"),
    (pcie.genai.GenerationRequest, "system_prompt", "Be brief", "Be precise"),
    (pcie.genai.GenerationRequest, "audio_file", pathlib.Path("a.wav"), pathlib.Path("b.wav")),
    (pcie.genai.GenerationRequest, "tool_choice", "auto", {"type": "function"}),
])
def test_genai_optional_fields_can_be_cleared(owner, field, value, other):
  options = owner()
  for assigned in (value, None, other):
    setattr(options, field, assigned)
    assert getattr(options, field) == assigned


# Its getter returns a reference into the optional, so clearing would destroy an object
# Python may still hold. It keeps refusing None until the getter returns a copy.
RETURNED_BY_REFERENCE = {(pcie.TensorInfo, "quant")}


def _bound_classes():
  bindings = pcie._pyneatpcie_core
  pending = [bindings]
  seen = set()
  while pending:
    scope = pending.pop()
    if scope in seen:
      continue
    seen.add(scope)
    for member in vars(scope).values():
      if isinstance(member, types.ModuleType):
        bound = member.__name__.startswith(bindings.__name__ + ".")
      else:
        bound = isinstance(member, type) and member.__module__.startswith(bindings.__name__)
      if bound:
        pending.append(member)
  return [scope for scope in seen if isinstance(scope, type)]


def test_writable_properties_accept_their_unset_value():
  accepted = set()
  refused = set()
  for cls in _bound_classes():
    names = [name for name, member in vars(cls).items()
             if isinstance(member, property) and member.fset is not None]
    if not names:
      continue
    try:
      instance = cls()
    except TypeError:  # needs constructor arguments
      continue
    for name in names:
      field = (cls, name)
      if getattr(instance, name) is not None:
        continue
      try:
        setattr(instance, name, None)
      except TypeError:
        refused.add(field)
        continue
      assert getattr(instance, name) is None, f"{cls.__qualname__}.{name}"
      accepted.add(field)

  assert refused == RETURNED_BY_REFERENCE
  assert {(pcie.genai.GenerationRequest, "tool_choice"),
          (pcie.genai.GenerationRequest, "audio")} <= accepted


def test_options_surface():
  conn = pcie.ConnectionOptions(card_host="10.0.0.2", card_id=0, user="sima", queue=0)
  assert conn.card_host == "10.0.0.2"
  assert conn.card_id == 0
  assert conn.user == "sima"
  assert conn.queue == 0

  opt = pcie.ModelOptions()
  opt.preprocess.kind = pcie.InputKind.Image
  opt.preprocess.color_convert.input_format = pcie.ColorFormat.BGR
  opt.preprocess.resize.enable = pcie.AutoFlag.On
  opt.decode_type = pcie.BoxDecodeType.YoloV8
  opt.mla_only = True

  assert opt.preprocess.kind == pcie.InputKind.Image
  assert opt.preprocess.color_convert.input_format == pcie.ColorFormat.BGR
  assert opt.decode_type == pcie.BoxDecodeType.YoloV8
  assert opt.mla_only is True
  assert pcie.TensorInfo().quant is None
  assert not hasattr(pcie, "SimaPCIeHost")
  assert not hasattr(pcie.Model, "try_push")
  assert not hasattr(pcie.Model, "pull_result")
  assert not hasattr(pcie, "InferenceResult")


def test_runtime_surface_without_hardware():
  config = pcie.ModelConfig()
  config.path = "model.tar.gz"
  assert config.path == "model.tar.gz"

  completion = pcie.Completion()
  completion.model_id = 3
  completion.request_id = 17
  assert completion.model_id == 3
  assert completion.request_id == 17

  runtime = pcie.Runtime()
  assert runtime.retrieve(0) is None
  runtime.close()
  runtime.close()


def test_tensor_numpy_round_trip():
  image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape((4, 5, 3))
  tensor = pcie.Tensor.from_numpy(
      image,
      image_format=pcie.PixelFormat.BGR,
      route_name="input_image",
  )

  assert tensor.dtype == pcie.TensorDType.UInt8
  assert tensor.layout == pcie.TensorLayout.HWC
  assert tensor.shape == [4, 5, 3]
  assert tensor.strides_bytes == [15, 3, 1]
  assert tensor.image_format == pcie.PixelFormat.BGR
  assert tensor.route.name == "input_image"
  assert tensor.size_bytes == image.nbytes
  np.testing.assert_array_equal(tensor.to_numpy(), image)


def test_tensor_from_numpy_default_is_zero_copy():
  image = np.arange(2 * 3, dtype=np.float32).reshape((2, 3))
  tensor = pcie.Tensor.from_numpy(image, route_name="view")
  image[0, 0] = 42.0

  assert tensor.dtype == pcie.TensorDType.Float32
  assert tensor.route.name == "view"
  assert tensor.shape == [2, 3]
  assert tensor.strides_bytes == [12, 4]
  assert tensor.size_bytes == image.nbytes
  np.testing.assert_array_equal(tensor.to_numpy(), image)


def test_tensor_from_numpy_copy_true_copies():
  image = np.arange(2 * 3, dtype=np.float32).reshape((2, 3))
  tensor = pcie.Tensor.from_numpy(image, copy=True, route_name="copy")
  image[:] = -1

  assert tensor.dtype == pcie.TensorDType.Float32
  assert tensor.route.name == "copy"
  np.testing.assert_array_equal(
      tensor.to_numpy(),
      np.arange(2 * 3, dtype=np.float32).reshape((2, 3)),
  )


def test_tensor_from_numpy_default_rejects_noncontiguous():
  image = np.arange(2 * 3, dtype=np.float32).reshape((2, 3))
  noncontiguous = image[:, ::2]
  try:
    pcie.Tensor.from_numpy(noncontiguous)
    assert False, "from_numpy(copy=False) should reject non-contiguous arrays"
  except RuntimeError:
    pass

  tensor = pcie.Tensor.from_numpy(noncontiguous, copy=True)
  np.testing.assert_array_equal(tensor.to_numpy(), np.ascontiguousarray(noncontiguous))


def test_tensor_from_bytes():
  tensor = pcie.Tensor.from_bytes(
      b"\x00\x01\x02\x03",
      pcie.TensorDType.UInt8,
      [2, 2],
      route_name="bytes",
  )

  assert tensor.shape == [2, 2]
  assert tensor.route.name == "bytes"
  np.testing.assert_array_equal(tensor.to_numpy(), np.array([[0, 1], [2, 3]], dtype=np.uint8))


def test_tensor_from_bytes_preserves_strides():
  tensor = pcie.Tensor.from_bytes(
      b"\x00\x01\xff\x02\x03",
      pcie.TensorDType.UInt8,
      [2, 2],
      strides_bytes=[3, 1],
  )

  np.testing.assert_array_equal(tensor.to_numpy(), np.array([[0, 1], [2, 3]], dtype=np.uint8))


def test_model_requires_build_before_io():
  # A full model archive is needed by the constructor. The metadata-path test covers that
  # when SIMAPCIE_YOLOV8_MODEL is available.
  model_path = os.environ.get("SIMAPCIE_YOLOV8_MODEL", "")
  if not model_path:
    pytest.skip("SIMAPCIE_YOLOV8_MODEL is not set")

  model = pcie.Model(model_path)
  with pytest.raises(RuntimeError, match="PCIe model is not built; call model.build"):
    model.push(pcie.Tensor())
  with pytest.raises(RuntimeError, match="PCIe model is not built; call model.build"):
    model.pull(1)

  with pcie.Model(model_path) as scoped:
    assert not scoped.running()
