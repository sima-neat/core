"""ResNet-50 image route: a wrong image count is a NeatError, and the Model recovers.

The image route takes one image per call. Two images in the first or a cached Model.run, in
Model.build and in Model.execution_plan, and a wrong tensor count in ModelRunner.run, push,
push_tensors and try_push_tensors, raise pyneat.NeatError with error_code
"misconfig.input_shape". The next call with one image gives class 208 for labrador.jpg.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
import json
import re
import time
from pathlib import Path

import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _model_and_image():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))
  return model, labrador


def _assert_count_refused(call, where, count):
  with pytest.raises(pyneat.NeatError) as error:
    call()
  message = str(error.value)
  assert error.value.error_code == "misconfig.input_shape", message
  assert json.loads(error.value.report_json), message
  assert f"{where}: expected exactly 1 ingress tensor inputs" in message, message
  assert re.search(rf", got {count}\b", message), message


def _check_labrador(tensors):
  outputs = [tensor.to_numpy(copy=True) for tensor in tensors]
  assert len(outputs) == 1 and outputs[0].shape == (1, 1000), [a.shape for a in outputs]
  assert int(outputs[0].argmax()) == LABRADOR_CLASS


def test_image_route_refuses_two_images_and_recovers():
  model, labrador = _model_and_image()
  two = [_rgb_tensor(labrador), _rgb_tensor(labrador)]

  # The first Model.run builds its runner, and the build counts the images.
  _assert_count_refused(lambda: model.run(two, timeout_ms=TIMEOUT_MS), "Model::build", 2)
  _assert_count_refused(lambda: model.build(two), "Model::build", 2)
  _assert_count_refused(lambda: model.execution_plan(two), "Model::build", 2)

  _check_labrador(model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))


def test_cached_image_route_rejects_two_images_and_recovers():
  model, labrador = _model_and_image()
  _check_labrador(model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))
  # Later calls reach the cached runner, and Model.run drops it when it throws.
  _assert_count_refused(
      lambda: model.run([_rgb_tensor(labrador), _rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS),
      "Model::Runner::run", 2)
  _check_labrador(model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))


@pytest.mark.parametrize("count", [0, 2])
@pytest.mark.parametrize("method, where", [
    ("run", "Model::Runner::run"),
    ("push", "Model::Runner::push"),
    ("push_tensors", "Model::Runner::push"),
    ("try_push_tensors", "Model::Runner::try_push"),
])
def test_image_runner_rejects_wrong_tensor_counts(method, where, count):
  model, labrador = _model_and_image()
  runner = model.build([_rgb_tensor(labrador)])
  try:
    inputs = [_rgb_tensor(labrador) for _ in range(count)]
    if method == "run":
      _assert_count_refused(lambda: runner.run(inputs, timeout_ms=TIMEOUT_MS), where, count)
      _check_labrador(runner.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))
      return
    # The refusal is an exception before anything is queued, also for try_push_tensors.
    _assert_count_refused(lambda: getattr(runner, method)(inputs), where, count)
    valid = [_rgb_tensor(labrador)]
    if method == "try_push_tensors":
      # try_push_tensors returns False while the input queue is full, so retry until accepted.
      deadline = time.monotonic() + TIMEOUT_MS / 1000
      while runner.try_push_tensors(valid) is not True:
        assert time.monotonic() < deadline, "try_push_tensors never accepted one image"
        time.sleep(0.01)
    else:
      assert getattr(runner, method)(valid) is True
    sample = runner.pull(TIMEOUT_MS)
    assert sample is not None
    tensor = sample.tensor
    _check_labrador([tensor] if tensor is not None else sample.tensors)
  finally:
    runner.close()
