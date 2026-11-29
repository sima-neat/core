"""Kernel Node bindings: built-in and runtime-loaded kernels-library operations.

The graph cases run one Kernel Node on the A65 and need a DevKit. Provider
libraries come from pyneat.kernel_provider_directory() (see conftest.py), so
they always match the kernels build of this process.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
import pyneat

ARGMAX_PROVIDER = "libsima_kernel_argmax_loaded.so"
RESIZE_LINEAR_PROVIDER = "libsima_kernel_resize_linear.so"

# The kernels repo's tests/provider_resize_linear.cpp reference: a seeded random
# 1600 x 900 BGR frame resized to 960 x 540. Its std::uniform_int_distribution
# <int>(0, 255) over std::mt19937(20261128) is, in libstdc++, the top byte of
# each raw draw; NumPy's legacy MT19937 seeds the same way. Written out so the
# bytes do not depend on a library's distribution algorithm. The digests are
# those of that test's image and of the directly linked operation's output.
RESIZE_INPUT_SHAPE = (900, 1600, 3)
RESIZE_OUTPUT_SHAPE = [540, 960, 3]
RESIZE_INPUT_SHA256 = "24aaaccc8be3f6c7bfdbcb13849c8317c435d78f1b95c8ce8a587fdf1cb81c5b"
RESIZE_OUTPUT_SHA256 = "fc4a2df15af45efcf7affa148d974853c16f9da47bf02933fc403bcedd2a9769"

ARGMAX_PARAMETERS = {"axis": -1, "keepdims": False}


def _argmax_input() -> np.ndarray:
  # Distinct scores (37 is coprime to 128), so the first-maximum tie rule never decides.
  return ((np.arange(128) * 37) % 128).astype(np.float32).reshape(1, 4, 4, 8)


def _resize_input() -> np.ndarray:
  draws = np.random.RandomState(20261128).randint(
      0, 2**32, size=int(np.prod(RESIZE_INPUT_SHAPE)), dtype=np.uint32)
  image = (draws >> 24).astype(np.uint8).reshape(RESIZE_INPUT_SHAPE)
  assert hashlib.sha256(image.tobytes()).hexdigest() == RESIZE_INPUT_SHA256
  return image


def _options(operation: str, **fields) -> pyneat.KernelOptions:
  options = pyneat.KernelOptions()
  options.operation = operation
  for name, value in fields.items():
    setattr(options, name, value)
  return options


def _tensor_set_input() -> pyneat.InputOptions:
  # One sample holds every input tensor of the node, in order: tensor-set
  # ingress, as the C++ Kernel Node suite's input. Plain graph ingress takes
  # exactly one tensor per sample.
  options = pyneat.InputOptions()
  options.payload_type = pyneat.PayloadType.Tensor
  options.memory_policy = pyneat.InputMemoryPolicy.Ev74
  options.pool_min_buffers = options.pool_max_buffers = 4
  options.caps_override = ("application/vnd.simaai.tensor, representation=(string)tensor-set, "
                           "storage=(string)tensorbuffer")
  return options


def _graph(options: pyneat.KernelOptions, inputs: int = 1) -> pyneat.Graph:
  graph = pyneat.Graph()
  graph.add(pyneat.nodes.input("in") if inputs == 1 else pyneat.nodes.input(_tensor_set_input()))
  graph.add(pyneat.nodes.kernel(options))
  graph.add(pyneat.nodes.output("out"))
  return graph


def _tensor(values: np.ndarray) -> pyneat.Tensor:
  return pyneat.Tensor.from_numpy(values, copy=True, memory=pyneat.TensorMemory.EV74)


def _run(options: pyneat.KernelOptions, *values: np.ndarray) -> list[np.ndarray]:
  tensors = [_tensor(value) for value in values]
  run = _graph(options, len(tensors)).build(tensors)
  try:
    assert run.push(tensors)
    outputs = run.pull_tensors(30000)
  finally:
    run.close()
  return [output.to_numpy(copy=True) for output in outputs]


def _expect_rejected(options: pyneat.KernelOptions, values: np.ndarray, needle: str) -> None:
  with pytest.raises(pyneat.NeatError, match=re.escape(needle)):
    _graph(options).build([_tensor(values)])


def test_kernel_options_round_trip():
  options = pyneat.KernelOptions()
  assert options.operation == ""
  assert options.target == pyneat.SimaKernelTarget.A65
  assert options.parameters == {}
  assert options.outputs is None
  assert options.library is None
  parameters = {"flag": True, "count": -3, "scale": 0.5, "mode": "nearest",
                "sizes": [1, 2], "weights": [0.25, 1.0], "empty": []}
  options.parameters = parameters
  assert options.parameters == parameters
  assert type(options.parameters["flag"]) is bool
  assert type(options.parameters["count"]) is int
  options.outputs = [([1, 4, 4], "int32"), ([2], "bfloat16")]
  assert options.outputs == [([1, 4, 4], "int32"), ([2], "bfloat16")]
  options.outputs = None
  assert options.outputs is None
  options.library = "/opt/providers/libexample.so"
  assert options.library == "/opt/providers/libexample.so"
  options.library = None
  assert options.library is None
  options.target = pyneat.SimaKernelTarget.EV74
  assert options.target == pyneat.SimaKernelTarget.EV74
  with pytest.raises(TypeError, match="list\\[int\\], list\\[pyneat.KernelUnsigned\\], list\\[float\\]"):
    options.parameters = {"mixed": [1, 2.5]}
  with pytest.raises(TypeError):
    options.parameters = {"none": None}
  # Unsigned values are spelled explicitly; a plain int is signed 64-bit.
  unsigned = {"count": pyneat.KernelUnsigned(2**64 - 1),
              "sizes": [pyneat.KernelUnsigned(8), pyneat.KernelUnsigned(0)],
              "heads": [{"boxes_input": pyneat.KernelUnsigned(0), "scale": 0.25,
                         "zero_point": -1, "on": True, "name": "head"}],
              "none": []}
  options.parameters = unsigned
  assert options.parameters == unsigned
  assert type(options.parameters["heads"][0]["boxes_input"]) is pyneat.KernelUnsigned
  assert options.parameters["count"].value == 2**64 - 1
  with pytest.raises(TypeError, match="KernelUnsigned"):
    options.parameters = {"big": 2**63}
  with pytest.raises(TypeError, match="KernelUnsigned"):
    options.parameters = {"heads": [{"big": 2**63}]}
  with pytest.raises(TypeError, match=re.escape("['heads'][0]['bad']")):
    options.parameters = {"heads": [{"bad": [1]}]}
  with pytest.raises(TypeError):
    pyneat.KernelUnsigned(-1)
  with pytest.raises(ValueError, match="uint8, int8, int32, float32 or bfloat16"):
    options.outputs = [([4], "float64")]
  with pytest.raises(ValueError, match="operation must name"):
    pyneat.nodes.kernel(pyneat.KernelOptions())
  assert pyneat.nodes.kernel(_options("argmax")).kind() == "Kernel"


def test_kernel_node_builtin_argmax():
  values = _argmax_input()
  options = _options("argmax", parameters=ARGMAX_PARAMETERS, outputs=[([1, 4, 4], "int32")])
  (result,) = _run(options, values)
  assert result.dtype == np.int32
  np.testing.assert_array_equal(result, np.argmax(values, axis=-1).astype(np.int32))


# BoxDecode reads records (heads, quantization) and unsigned values: one yolo26
# cell of an 8 x 8 model input, 2 classes, INT8 at scale 1/4. A class-1 raw score
# of 20 (sigmoid(5)) passes the 0.5 threshold, a raw -40 does not.
def _boxdecode_options() -> pyneat.KernelOptions:
  unsigned = pyneat.KernelUnsigned
  return _options("boxdecode", parameters={
      "profile": "yolo26_v1",
      "heads": [{"boxes_input": unsigned(0), "scores_input": unsigned(1)}],
      "quantization": [{"input": unsigned(0), "dequant_scale": 0.25, "zero_point": 0},
                       {"input": unsigned(1), "dequant_scale": 0.25, "zero_point": 0}],
      "model_input_size": [unsigned(8), unsigned(8)],
      "original_image_size": [8, 8],
      "num_classes": unsigned(2),
      "max_detections": 4,
      "detection_threshold": 0.5,
      "nms_iou_threshold": 0.5,
      "score_activation": "sigmoid",
  }, outputs=[([4, 4], "int32"), ([4], "float32"), ([4], "int32"), ([1], "int32")])


def test_kernel_node_builtin_boxdecode_records():
  boxes = np.array([4, 4, 4, 4], dtype=np.int8).reshape(1, 1, 4)
  found = _run(_boxdecode_options(), boxes, np.array([-40, 20], dtype=np.int8).reshape(1, 1, 2))
  box, confidence, classes, count = found
  assert count.tolist() == [1] and classes[0] == 1
  assert abs(float(confidence[0]) - 1.0 / (1.0 + np.exp(-5.0))) < 1e-3
  x, y, width, height = box[0].tolist()
  assert x >= 0 and y >= 0 and width > 0 and height > 0 and x + width <= 8 and y + height <= 8
  none = _run(_boxdecode_options(), boxes, np.array([-40, -40], dtype=np.int8).reshape(1, 1, 2))
  assert none[3].tolist() == [0]


def test_kernel_provider_directory(kernels_provider):
  assert pyneat.load_kernel_library(kernels_provider(ARGMAX_PROVIDER)) == ["argmax_loaded"]


def test_kernel_node_loaded_argmax(kernels_provider):
  values = _argmax_input()
  options = _options("argmax_loaded", parameters=ARGMAX_PARAMETERS,
                     library=kernels_provider(ARGMAX_PROVIDER))
  (result,) = _run(options, values)
  assert result.dtype == np.int32
  np.testing.assert_array_equal(result, np.argmax(values, axis=-1).astype(np.int32))


def test_kernel_node_loaded_resize_linear(kernels_provider):
  options = _options("resize_linear", outputs=[(RESIZE_OUTPUT_SHAPE, "uint8")],
                     library=kernels_provider(RESIZE_LINEAR_PROVIDER))
  (result,) = _run(options, _resize_input())
  assert result.dtype == np.uint8 and list(result.shape) == RESIZE_OUTPUT_SHAPE
  assert hashlib.sha256(np.ascontiguousarray(result).tobytes()).hexdigest() == RESIZE_OUTPUT_SHA256


def test_kernel_node_missing_outputs():
  _expect_rejected(_options("argmax", parameters=ARGMAX_PARAMETERS), _argmax_input(),
                   "argmax: has no output inference; pass outputs")


def test_kernel_node_inference_mismatch(kernels_provider):
  options = _options("argmax_loaded", parameters=ARGMAX_PARAMETERS,
                     outputs=[([1, 4, 4, 1], "int32")], library=kernels_provider(ARGMAX_PROVIDER))
  _expect_rejected(options, _argmax_input(),
                   "argmax_loaded: stated outputs differ from the provider's inference")


def test_kernel_node_bad_library(kernels_provider):
  # A file that does not exist; nothing is created.
  path = kernels_provider("libsima_kernel_absent.so")
  with pytest.raises(RuntimeError, match=re.escape(path)):
    pyneat.load_kernel_library(path)
  options = _options("argmax", parameters=ARGMAX_PARAMETERS, outputs=[([1, 4, 4], "int32")],
                     library=path)
  _expect_rejected(options, _argmax_input(), path)
