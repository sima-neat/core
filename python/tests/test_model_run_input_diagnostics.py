"""ResNet-50 tensor route: Model.run and ModelRunner.run name a wrong input count, then recover.

Each rejected call names the method, and a wrong count names the count it got. The next valid
frame gives the same output as a run that follows no rejection. Wrong shape and wrong dtype are
not checked here: on this route Model.build and ModelRunner.run pass the tensors on to the graph,
and the message then depends on the route.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_detr_real_fixtures import IMAGENET_MEAN, IMAGENET_STD
from test_real_model_fixtures import (
    _decode_rgb_image,
    _resolve_fixture_image,
)

TIMEOUT_MS = 30000
# labrador.jpg is class 208 on the image route (tutorial 026); the same steps on the host keep it.
LABRADOR_CLASS = 208
RESNET_SIZE = 224


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _check_resnet(outputs):
  assert len(outputs) == 1 and outputs[0].shape == (1, 1000), [o.shape for o in outputs]
  assert int(outputs[0].argmax()) == LABRADOR_CLASS


def _resnet_route():
  opt = pyneat.ModelOptions()
  opt.preprocess.kind = pyneat.InputKind.Tensor
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")), opt)
  # The host does the image route's steps, stretch to 224 and ImageNet normalization, and the
  # tensor route gets NHWC float32.
  rgb = cv2.resize(_image("pcie_host/tutorials/assets/labrador.jpg"), (RESNET_SIZE, RESNET_SIZE),
                   interpolation=cv2.INTER_LINEAR)
  data = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD)[None]
  return model, pyneat.Tensor.from_numpy(np.ascontiguousarray(data), copy=True)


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
  assert re.search(rf", got {count}\b", message), message


def test_model_run_names_a_wrong_input_count_and_recovers():
  model, frame = _resnet_route()
  # Model::run throws a plain runtime_error here; the count errors below are NeatError.
  with pytest.raises((RuntimeError, pyneat.NeatError), match="Model::run: empty input list"):
    model.run([], timeout_ms=TIMEOUT_MS)
  # Model.run builds its runner on the first call, and the build checks the count.
  _assert_count_rejected(lambda: model.run([frame, frame], timeout_ms=TIMEOUT_MS),
                         "Model::build", 2)

  first = _arrays(model.run([frame], timeout_ms=TIMEOUT_MS))
  # The baseline is a run that does not directly follow a rejection.
  clean = _arrays(model.run([frame], timeout_ms=TIMEOUT_MS))
  _check_resnet(clean)
  _assert_same(first, clean, "after a rejected first Model.run")
  # Later calls reach the cached runner, and Model.run drops it when it throws.
  _assert_count_rejected(lambda: model.run([frame, frame], timeout_ms=TIMEOUT_MS),
                         "Model::Runner::run", 2)
  _assert_same(_arrays(model.run([frame], timeout_ms=TIMEOUT_MS)), clean,
               "after a rejected Model.run")


def test_model_runner_run_names_a_wrong_input_count_and_recovers():
  model, frame = _resnet_route()
  runner = model.build([frame])
  try:
    first = _arrays(runner.run([frame], timeout_ms=TIMEOUT_MS))
    _check_resnet(first)
    _assert_count_rejected(lambda: runner.run([], timeout_ms=TIMEOUT_MS), "Model::Runner::run", 0)
    _assert_same(_arrays(runner.run([frame], timeout_ms=TIMEOUT_MS)), first,
                 "after ModelRunner.run with no tensors")
    _assert_count_rejected(lambda: runner.run([frame, frame], timeout_ms=TIMEOUT_MS),
                           "Model::Runner::run", 2)
    _assert_same(_arrays(runner.run([frame], timeout_ms=TIMEOUT_MS)), first,
                 "after ModelRunner.run with two tensors")
  finally:
    runner.close()
