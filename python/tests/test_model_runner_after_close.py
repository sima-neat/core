"""ResNet-50 image route: a closed ModelRunner refuses work, and its Model keeps working.

After ModelRunner.close() the runner is false, pull returns None, push and run are refused
with the same "stream is closed" reason, and a second close() does nothing. The Model still builds a
new runner and still serves Model.run, and both give class 208 for labrador.jpg.

Needs SIMA_RESNET50_TAR and pcie_host/tutorials/assets/labrador.jpg.
"""
from pathlib import Path

import pytest

import model_fixture_helpers as model_fixtures
import pyneat
from test_real_model_fixtures import (
    _decode_rgb_image,
    _image_input_model,
    _release_accelerator_outputs,
    _resolve_fixture_image,
    _rgb_tensor,
)

TIMEOUT_MS = 30000
# Same image and class as tutorial 026 and test_real_model_fixtures.py.
LABRADOR_CLASS = 208
# The reason is the claim. #1783 changes the method name and #1701 the code and type.
CLOSED = r"Run::\w+: stream is closed"


def _image(rel_path):
  # A missing fixture must fail, not skip, or the check silently stops running.
  path = _resolve_fixture_image(Path(rel_path))
  assert path is not None, f"{rel_path} is not installed"
  return _decode_rgb_image(path)


def _top1(tensors):
  arrays = [tensor.to_numpy(copy=True) for tensor in tensors]
  assert len(arrays) == 1 and arrays[0].shape == (1, 1000), [a.shape for a in arrays]
  return int(arrays[0].argmax())


def _assert_closed_refusal(call):
  with pytest.raises((RuntimeError, pyneat.NeatError), match=CLOSED):
    call()


def test_closed_model_runner_refuses_work_and_the_model_keeps_working():
  labrador = _image("pcie_host/tutorials/assets/labrador.jpg")
  model = _image_input_model(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR"))

  runner = model.build([_rgb_tensor(labrador)])
  try:
    assert bool(runner)
    assert _top1(runner.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)) == LABRADOR_CLASS
  finally:
    runner.close()

  assert not bool(runner)
  assert runner.pull(0) is None
  _assert_closed_refusal(lambda: runner.push([_rgb_tensor(labrador)]))
  _assert_closed_refusal(lambda: runner.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS))
  runner.close()
  assert not bool(runner)
  _release_accelerator_outputs()

  rebuilt = model.build([_rgb_tensor(labrador)])
  try:
    assert bool(rebuilt)
    assert _top1(rebuilt.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)) == LABRADOR_CLASS
  finally:
    rebuilt.close()
  _release_accelerator_outputs()

  # Model.run builds its own cached runner, separate from both closed ones.
  assert _top1(model.run([_rgb_tensor(labrador)], timeout_ms=TIMEOUT_MS)) == LABRADOR_CLASS
