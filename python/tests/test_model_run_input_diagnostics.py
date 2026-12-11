"""Model.run and ModelRunner.run name a wrong input count on real tensor routes, then recover.

Each rejected call names the method and the count it got, and the next valid frame gives the same
output as before the rejection. Wrong shape and wrong dtype are not checked here: on these routes
Model.build and ModelRunner.run pass the tensors on to the graph, and the message then depends on
the route.

Needs SIMA_RESNET50_TAR, SIMA_YOLO_TAR, pcie_host/tutorials/assets/labrador.jpg and
tests/images/people.jpg.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _cpu_quantize_input,
    _decode_rgb_image,
    _image_input_model,
    _resolve_fixture_image,
    _tensor_input_model,
)

TIMEOUT_MS = 30000
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208
RESNET_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _check_resnet(outputs):
  assert len(outputs) == 1 and outputs[0].shape == (1, 1000), [o.shape for o in outputs]
  assert int(outputs[0].argmax()) == LABRADOR_CLASS


def _check_yolov8(outputs):
  assert len(outputs) > 0


def _resnet_route():
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Tensor
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")), opt)
  # The host does the image route's steps, stretch to 224 and ImageNet normalization, and the
  # tensor route gets NHWC float32.
  rgb = cv2.resize(_image("pcie_host/tutorials/assets/labrador.jpg"), (RESNET_SIZE, RESNET_SIZE),
                   interpolation=cv2.INTER_LINEAR)
  data = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)[None]
  return model, pyneat.Tensor.from_numpy(np.ascontiguousarray(data), copy=True), _check_resnet


def _yolov8_route():
  model_tar = model_fixtures.strict_model_tar_path("SIMA_YOLO_TAR")
  # The letterboxed float input of test_tensor_input_model_unseeded_build_accepts_hwc.
  values = _cpu_quantize_input(_image_input_model(model_tar), _image("tests/images/people.jpg"))
  frame = pyneat.Tensor.from_numpy(values[None], copy=True, memory=pyneat.TensorMemory.DSP)
  return _tensor_input_model(model_tar), frame, _check_yolov8


@pytest.fixture(params=["resnet50", "yolov8s"])
def route(request):
  return _resnet_route() if request.param == "resnet50" else _yolov8_route()


def _arrays(tensors):
  return [tensor.to_numpy(copy=True) for tensor in tensors]


def _assert_same(got, want, when):
  assert len(got) == len(want), f"{len(got)} outputs {when}, expected {len(want)}"
  for index, (now, before) in enumerate(zip(got, want)):
    assert now.dtype == before.dtype and now.shape == before.shape, f"output {index} {when}"
    assert np.array_equal(now, before), f"output {index} changed {when}"


def _assert_count_rejected(call, where, count):
  with pytest.raises(pyneat.NeatError) as error:
    call()
  message = str(error.value)
  assert error.value.error_code == "misconfig.input_shape", message
  assert f"{where}: expected exactly 1 ingress tensor inputs" in message, message
  assert f", got {count}" in message, message


def test_model_run_names_a_wrong_input_count_and_recovers(route):
  model, frame, check = route
  with pytest.raises(RuntimeError, match="Model::run: empty input list"):
    model.run([], timeout_ms=TIMEOUT_MS)
  # Model.run builds its runner on the first call, and the build checks the count.
  _assert_count_rejected(lambda: model.run([frame, frame], timeout_ms=TIMEOUT_MS),
                         "Model::build", 2)

  first = _arrays(model.run([frame], timeout_ms=TIMEOUT_MS))
  check(first)
  # Later calls reach the cached runner, and Model.run drops it when it throws.
  _assert_count_rejected(lambda: model.run([frame, frame], timeout_ms=TIMEOUT_MS),
                         "Model::Runner::run", 2)
  _assert_same(_arrays(model.run([frame], timeout_ms=TIMEOUT_MS)), first,
               "after a rejected Model.run")


def test_model_runner_run_names_a_wrong_input_count_and_recovers(route):
  model, frame, check = route
  runner = model.build([frame])
  try:
    first = _arrays(runner.run([frame], timeout_ms=TIMEOUT_MS))
    check(first)
    _assert_count_rejected(lambda: runner.run([], timeout_ms=TIMEOUT_MS), "Model::Runner::run", 0)
    _assert_count_rejected(lambda: runner.run([frame, frame], timeout_ms=TIMEOUT_MS),
                           "Model::Runner::run", 2)
    _assert_same(_arrays(runner.run([frame], timeout_ms=TIMEOUT_MS)), first,
                 "after rejected ModelRunner.run calls")
  finally:
    runner.close()
